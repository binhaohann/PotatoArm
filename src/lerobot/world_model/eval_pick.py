"""Headless / visual batch evaluator for comparing Base ACT vs ACT + Plan A+ on PotatoArm_Seed.

Evaluates one or more pretrained policies over identical randomized (cube, target_cup) seeds and
reports:
- Grasp Rate (% episodes lifting red cylinder off table)
- Cup Success Rate (% episodes landing cylinder inside the 10.5mm-radius green cup)
- Mean Min Cube-to-Cup XY Error (mm)
- Mean Table-Hit Steps (ee_center z < floor + 5mm)

Usage:
    python -m lerobot.world_model.eval_pick \
        --policy_paths \
            outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model \
            outputs/train/act_PotatoArm_Seed_pick_wm_ft/pretrained_model \
        --num_episodes 20
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from lerobot.robots.PotatoArm_Seed import PotatoArmSeed, PotatoArmSeedConfig
from lerobot.robots.PotatoArm_Seed.PotatoArm_Seed import POTATO_ARM_SEED_JOINTS

from .collect_wm_data import check_cube_in_cup, load_act_and_processors, obs_to_policy_batch
from .dynamics_model import FLOOR_Z


def _eval_episode_chunk(
    ep_indices: list[int],
    policy_path: str,
    max_steps: int,
    xml_path: str,
    show_viewer: bool,
    device: str,
    seed: int,
    n_action_steps_override: int | None,
) -> tuple[list[bool], list[bool], list[float], list[float], list[int], list[int]]:
    if device == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    policy, preprocessor, postprocessor = load_act_and_processors(policy_path, device)
    if n_action_steps_override is not None:
        policy.config.n_action_steps = n_action_steps_override

    robot_cfg = PotatoArmSeedConfig(
        xml_path=xml_path,
        show_viewer=show_viewer,
        show_hud=False,
        use_camera=True,
        camera_width=160,
        camera_height=120,
        randomize_cube=True,
        randomize_target=True,
    )
    robot = PotatoArmSeed(robot_cfg)
    robot.connect()

    use_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    grasped_list: list[bool] = []
    success_list: list[bool] = []
    min_xy_err_mm_list: list[float] = []
    final_xy_err_mm_list: list[float] = []
    table_hit_list: list[int] = []
    steps_list: list[int] = []

    try:
        for ep in ep_indices:
            # Identical per-episode seed guarantees paired comparison across policies
            np.random.seed(seed + ep)
            robot.reset_env()
            policy.reset()

            target_pos = robot.data.mocap_pos[robot._target_mocap_id].copy()
            grasped = False
            success = False
            settle = 0
            min_xy_err = float("inf")
            table_hits = 0

            for step in range(max_steps):
                obs = robot.get_observation()
                batch = preprocessor(obs_to_policy_batch(obs))
                with torch.inference_mode():
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            act_norm = policy.select_action(batch)
                        act_norm = act_norm.float()
                    else:
                        act_norm = policy.select_action(batch)
                act_raw = postprocessor(act_norm).squeeze(0).detach().cpu().numpy()

                act_dict = {f"{j}.pos": float(act_raw[i]) for i, j in enumerate(POTATO_ARM_SEED_JOINTS)}
                robot.send_action(act_dict)

                cube_pos = robot.data.qpos[robot._cube_qpos_adr : robot._cube_qpos_adr + 3]
                ee_pos = robot.data.site_xpos[robot._ee_site_id]
                xy_err = float(np.linalg.norm(cube_pos[:2] - target_pos[:2]))
                min_xy_err = min(min_xy_err, xy_err)

                if cube_pos[2] > FLOOR_Z + 0.022:
                    grasped = True
                if ee_pos[2] < FLOOR_Z + 0.005:
                    table_hits += 1

                if check_cube_in_cup(cube_pos, target_pos):
                    settle += 1
                    if settle >= 15:
                        success = True
                        break
                else:
                    settle = 0

            final_cube = robot.data.qpos[robot._cube_qpos_adr : robot._cube_qpos_adr + 3]
            final_xy_err = float(np.linalg.norm(final_cube[:2] - target_pos[:2]))

            grasped_list.append(grasped)
            success_list.append(success)
            min_xy_err_mm_list.append(min_xy_err * 1000.0)
            final_xy_err_mm_list.append(final_xy_err * 1000.0)
            table_hit_list.append(table_hits)
            steps_list.append(step + 1)
    finally:
        robot.disconnect()

    return grasped_list, success_list, min_xy_err_mm_list, final_xy_err_mm_list, table_hit_list, steps_list


def evaluate_policy(
    policy_path: str | Path,
    num_episodes: int = 20,
    max_steps: int = 360,
    xml_path: str = "assets/PotatoArm_Seed/scene.xml",
    show_viewer: bool = False,
    device: str = "cuda",
    seed: int = 1000,
    n_action_steps_override: int | None = None,
    num_workers: int = 4,
) -> dict:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    eff_workers = (
        1
        if show_viewer
        else min(max(1, num_workers), num_episodes, max(1, (os.cpu_count() or 1) // 2))
    )
    t0 = time.perf_counter()

    if eff_workers <= 1:
        grasped_list, success_list, min_xy_err_mm_list, final_xy_err_mm_list, table_hit_list, steps_list = (
            _eval_episode_chunk(
                list(range(num_episodes)),
                str(policy_path),
                max_steps,
                xml_path,
                show_viewer,
                device,
                seed,
                n_action_steps_override,
            )
        )
    else:
        chunks = [list(range(i, num_episodes, eff_workers)) for i in range(eff_workers)]
        worker_args = [
            (
                chunk,
                str(policy_path),
                max_steps,
                xml_path,
                False,
                device,
                seed,
                n_action_steps_override,
            )
            for chunk in chunks
            if chunk
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(worker_args)) as pool:
            parts = pool.starmap(_eval_episode_chunk, worker_args)
        grasped_list = [x for p in parts for x in p[0]]
        success_list = [x for p in parts for x in p[1]]
        min_xy_err_mm_list = [x for p in parts for x in p[2]]
        final_xy_err_mm_list = [x for p in parts for x in p[3]]
        table_hit_list = [x for p in parts for x in p[4]]
        steps_list = [x for p in parts for x in p[5]]

    elapsed = time.perf_counter() - t0
    return {
        "policy_path": str(policy_path),
        "num_episodes": num_episodes,
        "grasp_rate": float(np.mean(grasped_list)) * 100.0,
        "success_rate": float(np.mean(success_list)) * 100.0,
        "mean_min_xy_mm": float(np.mean(min_xy_err_mm_list)),
        "mean_final_xy_mm": float(np.mean(final_xy_err_mm_list)),
        "mean_table_hits": float(np.mean(table_hit_list)),
        "mean_steps": float(np.mean(steps_list)),
        "elapsed_s": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ACT checkpoints on PotatoArm_Seed pick-in-cup")
    parser.add_argument(
        "--policy_paths",
        nargs="+",
        default=["outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model"],
    )
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=360)
    parser.add_argument("--xml_path", type=str, default="assets/PotatoArm_Seed/scene.xml")
    parser.add_argument("--show_viewer", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--n_action_steps", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    results = []
    for p in args.policy_paths:
        print(f"\n[Eval] Running {args.num_episodes} episodes for: {p}")
        res = evaluate_policy(
            policy_path=p,
            num_episodes=args.num_episodes,
            max_steps=args.max_steps,
            xml_path=args.xml_path,
            show_viewer=args.show_viewer,
            device=args.device,
            seed=args.seed,
            n_action_steps_override=args.n_action_steps,
            num_workers=args.num_workers,
        )
        results.append(res)

    print("\n" + "=" * 96)
    print(f"{'Policy':<48s} | {'Grasp%':>6s} | {'Cup%':>6s} | {'FinalXY':>8s} | {'HitTbl':>6s}")
    print("-" * 96)
    for r in results:
        label = str(Path(r["policy_path"]).parent.name + "/" + Path(r["policy_path"]).name)
        if len(label) > 48:
            label = "..." + label[-45:]
        print(
            f"{label:<48s} | {r['grasp_rate']:5.1f}% | {r['success_rate']:5.1f}% | "
            f"{r['mean_final_xy_mm']:6.1f}mm | {r['mean_table_hits']:6.1f}"
        )
    print("=" * 96)


if __name__ == "__main__":
    main()
