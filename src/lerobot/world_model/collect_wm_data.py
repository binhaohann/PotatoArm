"""Collect interactive rollout data (with images + privileged 3D states) for Plan A+ world model & ACT fine-tuning.

Runs the base ACT policy (with smooth exploration noise) plus randomized probing episodes in
headless MuJoCo (`PotatoArm_Seed`). Saves each episode as an `.npz` file containing:
- q:          (T, 5) float32 joint positions
- action:     (T, 5) float32 commanded actions
- ee_pos:     (T, 3) float32 exact MuJoCo ee_center world positions
- cube_pos:   (T, 3) float32 red cylinder world positions
- target_pos: (3,)   float32 green cup world position
- wrist_rgb:  (T, H, W, 3) uint8 wrist camera images
- front_rgb:  (T, H, W, 3) uint8 front camera images
- success:    bool   whether cube landed inside target cup

Usage:
    python -m lerobot.world_model.collect_wm_data \
        --policy_path outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model \
        --output_dir outputs/world_model/rollout_data \
        --num_episodes 60
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.processor import load_pretrained_policy_processors
from lerobot.robots.PotatoArm_Seed import PotatoArmSeed, PotatoArmSeedConfig
from lerobot.robots.PotatoArm_Seed.PotatoArm_Seed import (
    GRIPPER_MAX,
    GRIPPER_MIN,
    POTATO_ARM_SEED_JOINTS,
)
from lerobot.world_model.dynamics_model import FLOOR_Z


def check_cube_in_cup(cube_pos: np.ndarray, target_pos: np.ndarray) -> bool:
    """Return True if the red cylinder is settled inside the green target cup."""
    xy_dist = float(np.linalg.norm(cube_pos[:2] - target_pos[:2]))
    z_rel = float(cube_pos[2] - target_pos[2])
    # Inner cup radius 10.5mm, cylinder radius 8.0mm -> settled center xy_dist <= ~4mm (allow 7mm for tilt)
    # Cup bottom top surface + half height = 0.002 + 0.00734 = 0.00934 m
    return xy_dist < 0.0075 and 0.005 < z_rel < 0.0145


def obs_to_policy_batch(obs: dict) -> dict[str, torch.Tensor]:
    """Convert raw PotatoArmSeed observation dict to LeRobot policy input dict (before preprocessor)."""
    state = np.array([obs[f"{j}.pos"] for j in POTATO_ARM_SEED_JOINTS], dtype=np.float32)
    wrist = np.ascontiguousarray(obs["wrist"]).astype(np.float32) / 255.0
    front = np.ascontiguousarray(obs["front"]).astype(np.float32) / 255.0
    return {
        "observation.state": torch.from_numpy(state),
        "observation.images.wrist": torch.from_numpy(wrist).permute(2, 0, 1),
        "observation.images.front": torch.from_numpy(front).permute(2, 0, 1),
    }


def load_act_and_processors(policy_path: str | Path, device: str):
    policy_path = Path(policy_path)
    policy = ACTPolicy.from_pretrained(str(policy_path))
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = load_pretrained_policy_processors(
        str(policy_path),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, preprocessor, postprocessor


def _collect_episode_chunk(
    ep_indices: list[int],
    policy_path: str,
    output_dir: str,
    num_episodes: int,
    max_steps: int,
    noise_arm_std: float,
    noise_grip_std: float,
    clean_ratio: float,
    probe_ratio: float,
    xml_path: str,
    device: str,
    seed: int,
    n_action_steps_override: int | None,
) -> tuple[int, int, int]:
    if device == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out_path = Path(output_dir)
    policy, preprocessor, postprocessor = load_act_and_processors(policy_path, device)
    if n_action_steps_override is not None:
        policy.config.n_action_steps = n_action_steps_override

    robot_cfg = PotatoArmSeedConfig(
        xml_path=xml_path,
        show_viewer=False,
        show_hud=False,
        use_camera=True,
        camera_width=160,
        camera_height=120,
        randomize_cube=True,
        randomize_target=True,
    )
    robot = PotatoArmSeed(robot_cfg)
    robot.connect()

    lo = np.array([robot.model.actuator_ctrlrange[aid][0] for aid in robot._arm_act_ids] + [GRIPPER_MIN])
    hi = np.array([robot.model.actuator_ctrlrange[aid][1] for aid in robot._arm_act_ids] + [GRIPPER_MAX])

    n_clean = int(round(num_episodes * clean_ratio))
    n_probe = int(round(num_episodes * probe_ratio))
    use_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    total_frames = 0
    n_success = 0
    n_grasped = 0
    t0 = time.perf_counter()

    try:
        for local_i, ep in enumerate(ep_indices):
            ep_seed = seed + ep
            rng = np.random.default_rng(ep_seed)
            np.random.seed(ep_seed)
            torch.manual_seed(ep_seed)

            robot.reset_env()
            policy.reset()

            if ep < n_clean:
                mode = "clean_act"
                ep_noise_scale = 0.0
            elif ep < num_episodes - n_probe:
                mode = "noisy_act"
                ep_noise_scale = float(rng.uniform(0.4, 1.4))
            else:
                mode = "probe_act"
                ep_noise_scale = float(rng.uniform(1.5, 2.8))

            ou_noise = np.zeros(5, dtype=np.float32)
            noise_std = np.array(
                [noise_arm_std, noise_arm_std, noise_arm_std, noise_arm_std, noise_grip_std],
                dtype=np.float32,
            ) * ep_noise_scale

            target_pos = robot.data.mocap_pos[robot._target_mocap_id].copy().astype(np.float32)

            qs, actions, ees, cubes, cube_quats, smoothed_ctrls, mj_qposs, mj_qvels, wrists, fronts = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            settle_count = 0
            grasped = False
            success = False

            for step in range(max_steps):
                obs = robot.get_observation()
                q_now = np.array([obs[f"{j}.pos"] for j in POTATO_ARM_SEED_JOINTS], dtype=np.float32)
                ee_now = robot.data.site_xpos[robot._ee_site_id].copy().astype(np.float32)
                cube_now = robot.data.qpos[robot._cube_qpos_adr : robot._cube_qpos_adr + 3].copy().astype(np.float32)
                cube_quat_now = (
                    robot.data.qpos[robot._cube_qpos_adr + 3 : robot._cube_qpos_adr + 7].copy().astype(np.float32)
                )
                smoothed_ctrl_now = robot._smoothed_ctrl.copy().astype(np.float32)
                mj_qpos_now = robot.data.qpos.copy().astype(np.float32)
                mj_qvel_now = robot.data.qvel.copy().astype(np.float32)

                if cube_now[2] > FLOOR_Z + 0.022:
                    grasped = True

                batch = preprocessor(obs_to_policy_batch(obs))
                with torch.inference_mode():
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            act_norm = policy.select_action(batch)
                        act_norm = act_norm.float()
                    else:
                        act_norm = policy.select_action(batch)
                act_tensor = postprocessor(act_norm)
                act_np = act_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)

                # Time-correlated OU exploration noise for rich, smooth dynamics coverage
                if ep_noise_scale > 0.0:
                    ou_noise = 0.75 * ou_noise + 0.25 * rng.normal(0.0, 1.0, size=5).astype(np.float32) * noise_std
                    if mode == "probe_act" and rng.random() < 0.05:
                        ou_noise[4] = float(rng.choice([-0.004, 0.004]))
                    act_cmd = np.clip(act_np + ou_noise, lo, hi).astype(np.float32)
                else:
                    act_cmd = np.clip(act_np, lo, hi).astype(np.float32)

                qs.append(q_now)
                actions.append(act_cmd)
                ees.append(ee_now)
                cubes.append(cube_now)
                cube_quats.append(cube_quat_now)
                smoothed_ctrls.append(smoothed_ctrl_now)
                mj_qposs.append(mj_qpos_now)
                mj_qvels.append(mj_qvel_now)
                wrists.append(obs["wrist"].astype(np.uint8))
                fronts.append(obs["front"].astype(np.uint8))

                act_dict = {f"{j}.pos": float(act_cmd[i]) for i, j in enumerate(POTATO_ARM_SEED_JOINTS)}
                robot.send_action(act_dict)

                cube_after = robot.data.qpos[robot._cube_qpos_adr : robot._cube_qpos_adr + 3]
                if check_cube_in_cup(cube_after, target_pos):
                    settle_count += 1
                    if settle_count >= 15:
                        success = True
                        break
                else:
                    settle_count = 0

            # Append final terminal state so transitions (t -> t+1) are complete
            obs_end = robot.get_observation()
            qs.append(np.array([obs_end[f"{j}.pos"] for j in POTATO_ARM_SEED_JOINTS], dtype=np.float32))
            ees.append(robot.data.site_xpos[robot._ee_site_id].copy().astype(np.float32))
            cubes.append(robot.data.qpos[robot._cube_qpos_adr : robot._cube_qpos_adr + 3].copy().astype(np.float32))
            cube_quats.append(
                robot.data.qpos[robot._cube_qpos_adr + 3 : robot._cube_qpos_adr + 7].copy().astype(np.float32)
            )
            smoothed_ctrls.append(robot._smoothed_ctrl.copy().astype(np.float32))
            mj_qposs.append(robot.data.qpos.copy().astype(np.float32))
            mj_qvels.append(robot.data.qvel.copy().astype(np.float32))

            ep_path = out_path / f"ep_{ep:04d}.npz"
            np.savez_compressed(
                ep_path,
                q=np.stack(qs, axis=0),  # (T+1, 5)
                action=np.stack(actions, axis=0),  # (T, 5)
                ee_pos=np.stack(ees, axis=0),  # (T+1, 3)
                cube_pos=np.stack(cubes, axis=0),  # (T+1, 3)
                cube_quat=np.stack(cube_quats, axis=0),  # (T+1, 4) wxyz
                smoothed_ctrl=np.stack(smoothed_ctrls, axis=0),  # (T+1, 5)
                mj_qpos=np.stack(mj_qposs, axis=0),  # (T+1, nq)
                mj_qvel=np.stack(mj_qvels, axis=0),  # (T+1, nv)
                target_pos=target_pos,  # (3,)
                wrist_rgb=np.stack(wrists, axis=0),  # (T, H, W, 3)
                front_rgb=np.stack(fronts, axis=0),  # (T, H, W, 3)
                success=np.bool_(success),
                grasped=np.bool_(grasped),
                mode=np.array(mode),
            )

            total_frames += len(actions)
            n_success += int(success)
            n_grasped += int(grasped)
            if (local_i + 1) % 5 == 0 or local_i == len(ep_indices) - 1:
                elapsed = time.perf_counter() - t0
                print(
                    f"[Collect WM] ep {ep + 1:3d}/{num_episodes} | mode={mode:<9s} | "
                    f"steps={len(actions):3d} | grasped={grasped} | success={success} | "
                    f"{elapsed:.1f}s",
                    flush=True,
                )
    finally:
        robot.disconnect()

    return total_frames, n_grasped, n_success


def collect_episodes(
    policy_path: str | Path,
    output_dir: str | Path,
    num_episodes: int = 60,
    max_steps: int = 1000,
    noise_arm_std: float = 0.015,
    noise_grip_std: float = 0.0008,
    clean_ratio: float = 0.45,
    probe_ratio: float = 0.10,
    xml_path: str = "assets/PotatoArm_Seed/scene.xml",
    device: str = "cuda",
    seed: int = 42,
    n_action_steps_override: int | None = 20,
    num_workers: int = 4,
) -> dict:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Cap workers sensibly based on CPU count & episode count
    eff_workers = min(max(1, num_workers), num_episodes, max(1, (os.cpu_count() or 1) // 2))
    t0 = time.perf_counter()

    if eff_workers <= 1:
        total_frames, n_grasped, n_success = _collect_episode_chunk(
            list(range(num_episodes)),
            str(policy_path),
            str(output_dir),
            num_episodes,
            max_steps,
            noise_arm_std,
            noise_grip_std,
            clean_ratio,
            probe_ratio,
            xml_path,
            device,
            seed,
            n_action_steps_override,
        )
    else:
        print(f"[Collect WM] Launching {eff_workers} parallel workers for {num_episodes} episodes on {device}...", flush=True)
        chunks = [list(range(i, num_episodes, eff_workers)) for i in range(eff_workers)]
        worker_args = [
            (
                chunk,
                str(policy_path),
                str(output_dir),
                num_episodes,
                max_steps,
                noise_arm_std,
                noise_grip_std,
                clean_ratio,
                probe_ratio,
                xml_path,
                device,
                seed,
                n_action_steps_override,
            )
            for chunk in chunks
            if chunk
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(worker_args)) as pool:
            results = pool.starmap(_collect_episode_chunk, worker_args)
        total_frames = sum(r[0] for r in results)
        n_grasped = sum(r[1] for r in results)
        n_success = sum(r[2] for r in results)

    summary = {
        "policy_path": str(policy_path),
        "num_episodes": num_episodes,
        "total_frames": total_frames,
        "grasped_episodes": n_grasped,
        "success_episodes": n_success,
        "seed": seed,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Collect WM] Done in {time.perf_counter() - t0:.1f}s! "
        f"Saved {num_episodes} episodes ({total_frames} frames, grasped={n_grasped}, success={n_success}) to {output_dir}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect rollout data for Plan A+ Residual World Model")
    parser.add_argument(
        "--policy_path",
        type=str,
        default="outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/world_model/rollout_data")
    parser.add_argument("--num_episodes", type=int, default=60)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--noise_arm_std", type=float, default=0.015)
    parser.add_argument("--noise_grip_std", type=float, default=0.0008)
    parser.add_argument("--clean_ratio", type=float, default=0.45)
    parser.add_argument("--probe_ratio", type=float, default=0.10)
    parser.add_argument("--xml_path", type=str, default="assets/PotatoArm_Seed/scene.xml")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_action_steps", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    collect_episodes(
        policy_path=args.policy_path,
        output_dir=args.output_dir,
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        noise_arm_std=args.noise_arm_std,
        noise_grip_std=args.noise_grip_std,
        clean_ratio=args.clean_ratio,
        probe_ratio=args.probe_ratio,
        xml_path=args.xml_path,
        device=args.device,
        seed=args.seed,
        n_action_steps_override=args.n_action_steps,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
