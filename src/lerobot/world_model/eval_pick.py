"""Headless / visual batch evaluator for comparing Base ACT vs ACT + Plan A+ on PotatoArm_Seed.

Evaluates one or more pretrained policies over identical randomized (cube, target_cup) seeds and
reports:
- Grasp Rate (% episodes lifting red cylinder off table) with 95% Wilson CI
- Cup Success Rate (% episodes landing cylinder inside the 10.5mm-radius green cup) with 95% Wilson CI
- Cup Wall / Rim Contact Steps (finger-wall & lifted-cylinder-rim collisions via MuJoCo contacts)
- Arm Action Jerk (mean ||Δ²a_arm|| in rad/step², directly quantifying jitter)
- Align-No-Close Steps (steps aligned on cylinder while gripper stays open)
- Mean Table-Hit Steps (ee_center z < floor + 5mm)
- Paired Win/Loss vs baseline policy on identical seeds

Usage:
    python -m lerobot.world_model.eval_pick \
        --policy_paths \
            outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model \
            outputs/train/act_PotatoArm_Seed_pick_wm_ft/pretrained_model \
        --num_episodes 100 --max_steps 1000 --n_action_steps 20
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from lerobot.robots.PotatoArm_Seed import PotatoArmSeed, PotatoArmSeedConfig
from lerobot.robots.PotatoArm_Seed.PotatoArm_Seed import POTATO_ARM_SEED_JOINTS

from .collect_wm_data import check_cube_in_cup, load_act_and_processors, obs_to_policy_batch
from .dynamics_model import FLOOR_Z


def wilson_ci95(successes: int, n: int) -> tuple[float, float, float]:
    """Return (rate_pct, lo_pct, hi_pct) using 95% Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return p * 100.0, max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def _collect_contact_geom_sets(model: mujoco.MjModel) -> tuple[set[int], set[int], int]:
    """Identify MuJoCo geom IDs for cup walls, gripper/wrist bodies, and the red cylinder."""
    cup_wall_geoms: set[int] = set()
    finger_geoms: set[int] = set()
    cube_geom = -1

    finger_bodies = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in ("gripper_left", "gripper_right", "wrist_right")
    }
    finger_bodies.discard(-1)

    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname.startswith("target_cup_wall_"):
            cup_wall_geoms.add(gid)
        elif gname == "push_cube_geom":
            cube_geom = gid
        if int(model.geom_bodyid[gid]) in finger_bodies:
            finger_geoms.add(gid)

    return cup_wall_geoms, finger_geoms, cube_geom


def _eval_episode_chunk(
    ep_indices: list[int],
    policy_path: str,
    max_steps: int,
    xml_path: str,
    show_viewer: bool,
    device: str,
    seed: int,
    n_action_steps_override: int | None,
) -> tuple[list[dict], int]:
    if device == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    policy, preprocessor, postprocessor = load_act_and_processors(policy_path, device)
    if n_action_steps_override is not None:
        policy.config.n_action_steps = n_action_steps_override
    effective_n_action_steps = int(policy.config.n_action_steps)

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

    cup_wall_geoms, finger_geoms, cube_geom = _collect_contact_geom_sets(robot.model)
    use_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    records: list[dict] = []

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
            cup_hits = 0
            finger_cup_hits = 0
            align_no_close_steps = 0
            ep_actions: list[np.ndarray] = []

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
                act_raw = postprocessor(act_norm).squeeze(0).detach().cpu().numpy().astype(np.float32)
                ep_actions.append(act_raw)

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

                # Detect grasp hesitation: aligned on unlifted cylinder, but gripper still commanded open
                if cube_pos[2] < FLOOR_Z + 0.015:
                    ee_cube_xy = float(np.linalg.norm(ee_pos[:2] - cube_pos[:2]))
                    ee_cube_z = abs(float(ee_pos[2] - (cube_pos[2] + 0.002)))
                    if ee_cube_xy < 0.010 and ee_cube_z < 0.010 and act_raw[4] > 0.003:
                        align_no_close_steps += 1

                # Inspect MuJoCo contacts for cup-wall / rim collisions
                hit_finger_wall = False
                hit_cube_rim = False
                cube_above_rim = float(cube_pos[2] - target_pos[2]) > 0.011
                for c_idx in range(robot.data.ncon):
                    con = robot.data.contact[c_idx]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 in cup_wall_geoms and g2 in finger_geoms) or (
                        g2 in cup_wall_geoms and g1 in finger_geoms
                    ):
                        hit_finger_wall = True
                    elif cube_above_rim and (
                        (g1 in cup_wall_geoms and g2 == cube_geom)
                        or (g2 in cup_wall_geoms and g1 == cube_geom)
                    ):
                        hit_cube_rim = True
                if hit_finger_wall:
                    finger_cup_hits += 1
                if hit_finger_wall or hit_cube_rim:
                    cup_hits += 1

                if check_cube_in_cup(cube_pos, target_pos):
                    settle += 1
                    if settle >= 15:
                        success = True
                        break
                else:
                    settle = 0

            final_cube = robot.data.qpos[robot._cube_qpos_adr : robot._cube_qpos_adr + 3]
            final_xy_err = float(np.linalg.norm(final_cube[:2] - target_pos[:2]))

            act_arr = np.stack(ep_actions, axis=0)
            if len(act_arr) >= 3:
                d2 = np.diff(act_arr[:, :4], n=2, axis=0)
                arm_jerk = float(np.linalg.norm(d2, axis=-1).mean())
            else:
                arm_jerk = 0.0
            if len(act_arr) >= 2:
                grip_open = act_arr[:, 4] > 0.006
                grip_flips = int(np.sum(grip_open[1:] != grip_open[:-1]))
            else:
                grip_flips = 0

            records.append(
                {
                    "ep": ep,
                    "grasped": grasped,
                    "success": success,
                    "min_xy_mm": min_xy_err * 1000.0,
                    "final_xy_mm": final_xy_err * 1000.0,
                    "table_hits": table_hits,
                    "cup_hits": cup_hits,
                    "finger_cup_hits": finger_cup_hits,
                    "arm_jerk": arm_jerk,
                    "grip_flips": grip_flips,
                    "align_no_close": align_no_close_steps,
                    "steps": step + 1,
                }
            )
    finally:
        robot.disconnect()

    return records, effective_n_action_steps


def evaluate_policy(
    policy_path: str | Path,
    num_episodes: int = 100,
    max_steps: int = 1000,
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
        records, eff_n_action = _eval_episode_chunk(
            list(range(num_episodes)),
            str(policy_path),
            max_steps,
            xml_path,
            show_viewer,
            device,
            seed,
            n_action_steps_override,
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
        records = [rec for recs, _ in parts for rec in recs]
        eff_n_action = parts[0][1]

    # Sort deterministically by episode index so paired cross-policy comparisons align 1-to-1
    records.sort(key=lambda r: r["ep"])

    grasped_per_ep = [r["grasped"] for r in records]
    success_per_ep = [r["success"] for r in records]
    grasp_rate, grasp_lo, grasp_hi = wilson_ci95(sum(grasped_per_ep), len(grasped_per_ep))
    succ_rate, succ_lo, succ_hi = wilson_ci95(sum(success_per_ep), len(success_per_ep))

    elapsed = time.perf_counter() - t0
    return {
        "policy_path": str(policy_path),
        "num_episodes": num_episodes,
        "max_steps": max_steps,
        "seed": seed,
        "n_action_steps": eff_n_action,
        "grasp_rate": grasp_rate,
        "grasp_ci95": (grasp_lo, grasp_hi),
        "success_rate": succ_rate,
        "success_ci95": (succ_lo, succ_hi),
        "mean_min_xy_mm": float(np.mean([r["min_xy_mm"] for r in records])),
        "mean_final_xy_mm": float(np.mean([r["final_xy_mm"] for r in records])),
        "mean_table_hits": float(np.mean([r["table_hits"] for r in records])),
        "mean_cup_hits": float(np.mean([r["cup_hits"] for r in records])),
        "mean_finger_cup_hits": float(np.mean([r["finger_cup_hits"] for r in records])),
        "cup_hit_ep_rate": float(np.mean([r["cup_hits"] > 0 for r in records])) * 100.0,
        "mean_arm_jerk": float(np.mean([r["arm_jerk"] for r in records])),
        "mean_grip_flips": float(np.mean([r["grip_flips"] for r in records])),
        "mean_align_no_close": float(np.mean([r["align_no_close"] for r in records])),
        "mean_steps": float(np.mean([r["steps"] for r in records])),
        "grasped_per_ep": grasped_per_ep,
        "success_per_ep": success_per_ep,
        "elapsed_s": elapsed,
    }


def print_eval_table(results: list[dict]) -> None:
    """Pretty-print paired comparison table with 95% Wilson CIs and diagnostic metrics."""
    if not results:
        return
    n_steps_set = {r.get("n_action_steps") for r in results}
    if len(n_steps_set) > 1:
        print(
            f"[Eval WARNING] Compared policies used different n_action_steps: {sorted(n_steps_set)}! "
            f"Pass --n_action_steps 20 for a fair comparison."
        )

    base_succ = results[0].get("success_per_ep", [])
    width = 132
    print("\n" + "=" * width)
    print(
        f"{'Policy':<36s} | {'Act':>3s} | {'Grasp% (95%CI)':>17s} | {'Cup% (95%CI)':>17s} | "
        f"{'CupHit':>6s} | {'Jerk':>6s} | {'Hesit':>5s} | {'Tbl':>5s} | {'Steps':>5s} | {'W/L':>7s}"
    )
    print("-" * width)
    for idx, r in enumerate(results):
        p = Path(r["policy_path"])
        label = f"{p.parent.name}/{p.name}"
        if len(label) > 36:
            label = "..." + label[-33:]
        glo, ghi = r.get("grasp_ci95", (r["grasp_rate"], r["grasp_rate"]))
        slo, shi = r.get("success_ci95", (r["success_rate"], r["success_rate"]))
        g_str = f"{r['grasp_rate']:4.1f}[{glo:4.1f},{ghi:4.1f}]"
        s_str = f"{r['success_rate']:4.1f}[{slo:4.1f},{shi:4.1f}]"

        if idx == 0 or len(r.get("success_per_ep", [])) != len(base_succ):
            wl_str = "  base "
        else:
            cur_succ = r["success_per_ep"]
            wins = sum(c and (not b) for c, b in zip(cur_succ, base_succ, strict=True))
            losses = sum((not c) and b for c, b in zip(cur_succ, base_succ, strict=True))
            wl_str = f"+{wins:2d}/-{losses:<2d}"

        print(
            f"{label:<36s} | {int(r.get('n_action_steps', 0)):3d} | {g_str:>17s} | {s_str:>17s} | "
            f"{r.get('mean_cup_hits', 0.0):6.1f} | {r.get('mean_arm_jerk', 0.0):6.4f} | "
            f"{r.get('mean_align_no_close', 0.0):5.1f} | {r.get('mean_table_hits', 0.0):5.1f} | "
            f"{r.get('mean_steps', 0.0):5.0f} | {wl_str:>7s}"
        )
    print("=" * width)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ACT checkpoints on PotatoArm_Seed pick-in-cup")
    parser.add_argument(
        "--policy_paths",
        nargs="+",
        default=["outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model"],
    )
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--xml_path", type=str, default="assets/PotatoArm_Seed/scene.xml")
    parser.add_argument("--show_viewer", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--n_action_steps", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    results = []
    for p in args.policy_paths:
        print(f"\n[Eval] Running {args.num_episodes} episodes (max_steps={args.max_steps}) for: {p}")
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

    print_eval_table(results)


if __name__ == "__main__":
    main()
