"""Offline per-phase world-model error diagnostics & MuJoCo finite-difference gradient check.

Addresses P1 #15 (verify WM contact gradients against MuJoCo central finite differences) and
#28 (break down multi-step WM rollout accuracy by phase & horizon step).

Usage:
    python -m lerobot.world_model.check_wm_grad \
        --wm_path outputs/world_model/plan_a_plus/round_1_wm_ensemble.pt \
        --data_dir outputs/world_model/plan_a_plus/round_1_rollouts \
        --num_grad_windows 30 --grad_horizon 5
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np
import torch

from lerobot.robots.PotatoArm_Seed import PotatoArmSeed, PotatoArmSeedConfig
from lerobot.robots.PotatoArm_Seed.PotatoArm_Seed import POTATO_ARM_SEED_JOINTS

from .diff_fk import DEFAULT_XML_PATH
from .dynamics_model import (
    CUBE_HALF_HEIGHT,
    FLOOR_Z,
    ResidualWorldModelEnsemble,
    collect_episode_files,
    quat_wxyz_to_z_axis_np,
    reconstruct_smoothed_ctrl_np,
)


def _load_episode_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        q = d["q"].astype(np.float32)
        action = d["action"].astype(np.float32)
        ee_pos = d["ee_pos"].astype(np.float32)
        cube_pos = d["cube_pos"].astype(np.float32)
        target_pos = d["target_pos"].astype(np.float32)
        if "cube_quat" in d:
            cube_quat = d["cube_quat"].astype(np.float32)
            cube_axis = quat_wxyz_to_z_axis_np(cube_quat)
        else:
            cube_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(q), 1))
            cube_axis = np.zeros_like(cube_pos, dtype=np.float32)
            cube_axis[..., 2] = 1.0
        if "smoothed_ctrl" in d:
            smoothed_ctrl = d["smoothed_ctrl"].astype(np.float32)
        else:
            smoothed_ctrl = reconstruct_smoothed_ctrl_np(q[0], action)
        ep = {
            "q": q,
            "action": action,
            "ee_pos": ee_pos,
            "cube_pos": cube_pos,
            "cube_quat": cube_quat,
            "cube_axis": cube_axis,
            "smoothed_ctrl": smoothed_ctrl,
            "target_pos": target_pos,
        }
        if "mj_qpos" in d and "mj_qvel" in d:
            ep["mj_qpos"] = d["mj_qpos"].astype(np.float32)
            ep["mj_qvel"] = d["mj_qvel"].astype(np.float32)
    return ep


def _classify_window_phase(ep: dict[str, np.ndarray], t: int, H: int) -> str:
    cube0 = ep["cube_pos"][t]
    ee0 = ep["ee_pos"][t]
    q0 = ep["q"][t]
    acts = ep["action"][t : t + H]
    cube_disp = float(np.linalg.norm(ep["cube_pos"][t + H] - cube0))
    ee_cube_dist = float(np.linalg.norm(ee0 - cube0))
    lifted = float(cube0[2]) > FLOOR_Z + CUBE_HALF_HEIGHT + 0.006
    if lifted:
        if float(acts[:, 4].max()) > 0.0095 and float(q0[4]) < 0.0095:
            return "release"
        return "transport"
    if ee_cube_dist < 0.025 or cube_disp > 0.002:
        return "contact_grasp"
    return "approach"


def evaluate_wm_offline(
    wm: ResidualWorldModelEnsemble,
    episodes: list[dict[str, np.ndarray]],
    horizon: int,
    device: torch.device,
    stride: int = 4,
    max_windows: int = 2000,
    batch_size: int = 512,
) -> dict:
    """Break down multi-step WM accuracy by phase and horizon step."""
    windows: list[tuple[int, int, str]] = []
    for ep_i, ep in enumerate(episodes):
        T = len(ep["action"])
        if T <= horizon + 1:
            continue
        for t in range(1, T - horizon, max(1, stride)):
            windows.append((ep_i, t, _classify_window_phase(ep, t, horizon)))

    if not windows:
        return {"num_windows": 0, "by_phase": {}, "by_step": {}}

    if len(windows) > max_windows:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(windows), size=max_windows, replace=False)
        windows = [windows[i] for i in sorted(sel)]

    phases = [w[2] for w in windows]
    ee_errs, cube_errs, grip_errs, axis_errs, cube_stds = [], [], [], [], []

    wm.eval()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            chunk = windows[start : start + batch_size]
            q0 = torch.from_numpy(np.stack([episodes[e]["q"][t] for e, t, _ in chunk])).to(device)
            pq0 = torch.from_numpy(np.stack([episodes[e]["q"][t - 1] for e, t, _ in chunk])).to(device)
            c0 = torch.from_numpy(np.stack([episodes[e]["cube_pos"][t] for e, t, _ in chunk])).to(device)
            pc0 = torch.from_numpy(np.stack([episodes[e]["cube_pos"][t - 1] for e, t, _ in chunk])).to(device)
            ax0 = torch.from_numpy(np.stack([episodes[e]["cube_axis"][t] for e, t, _ in chunk])).to(device)
            pax0 = torch.from_numpy(np.stack([episodes[e]["cube_axis"][t - 1] for e, t, _ in chunk])).to(device)
            sc0 = torch.from_numpy(np.stack([episodes[e]["smoothed_ctrl"][t] for e, t, _ in chunk])).to(device)
            tgt = torch.from_numpy(np.stack([episodes[e]["target_pos"] for e, _, _ in chunk])).to(device)
            acts = torch.from_numpy(np.stack([episodes[e]["action"][t : t + horizon] for e, t, _ in chunk])).to(device)

            q_gt = torch.from_numpy(np.stack([episodes[e]["q"][t + 1 : t + horizon + 1] for e, t, _ in chunk])).to(device)
            ee_gt = torch.from_numpy(np.stack([episodes[e]["ee_pos"][t + 1 : t + horizon + 1] for e, t, _ in chunk])).to(device)
            c_gt = torch.from_numpy(np.stack([episodes[e]["cube_pos"][t + 1 : t + horizon + 1] for e, t, _ in chunk])).to(device)
            ax_gt = torch.from_numpy(np.stack([episodes[e]["cube_axis"][t + 1 : t + horizon + 1] for e, t, _ in chunk])).to(device)

            pred = wm.rollout(
                q0,
                pq0,
                c0,
                pc0,
                tgt,
                acts,
                cube_axis0=ax0,
                prev_cube_axis0=pax0,
                smoothed_ctrl0=sc0,
            )

            ee_e = torch.linalg.norm(pred["ee_pos"] - ee_gt, dim=-1) * 1000.0  # (B, H)
            c_e = torch.linalg.norm(pred["cube_pos"] - c_gt, dim=-1) * 1000.0
            g_e = (pred["q"][..., 4] - q_gt[..., 4]).abs() * 1000.0
            cos_a = (pred["cube_axis"] * ax_gt).sum(dim=-1).clamp(-1.0, 1.0)
            ax_e = torch.rad2deg(torch.acos(cos_a))
            c_std = torch.sqrt(pred["cube_var"].sum(dim=-1).clamp_min(1e-12)) * 1000.0

            ee_errs.append(ee_e.cpu().numpy())
            cube_errs.append(c_e.cpu().numpy())
            grip_errs.append(g_e.cpu().numpy())
            axis_errs.append(ax_e.cpu().numpy())
            cube_stds.append(c_std.cpu().numpy())

    ee_arr = np.concatenate(ee_errs, axis=0)  # (N, H)
    cube_arr = np.concatenate(cube_errs, axis=0)
    grip_arr = np.concatenate(grip_errs, axis=0)
    axis_arr = np.concatenate(axis_errs, axis=0)
    std_arr = np.concatenate(cube_stds, axis=0)

    by_phase: dict[str, dict[str, float]] = {}
    phase_arr = np.array(phases)
    for ph in ("approach", "contact_grasp", "transport", "release"):
        mask = phase_arr == ph
        if not np.any(mask):
            continue
        by_phase[ph] = {
            "n": int(mask.sum()),
            "ee_mm": float(ee_arr[mask].mean()),
            "cube_mm": float(cube_arr[mask].mean()),
            "grip_mm": float(grip_arr[mask].mean()),
            "axis_deg": float(axis_arr[mask].mean()),
            "cube_std_mm": float(std_arr[mask].mean()),
        }

    step_ticks = sorted({1, min(5, horizon), min(10, horizon), horizon})
    by_step: dict[int, dict[str, float]] = {}
    for st in step_ticks:
        i = st - 1
        by_step[st] = {
            "ee_mm": float(ee_arr[:, i].mean()),
            "cube_mm": float(cube_arr[:, i].mean()),
            "grip_mm": float(grip_arr[:, i].mean()),
            "axis_deg": float(axis_arr[:, i].mean()),
            "cube_std_mm": float(std_arr[:, i].mean()),
        }

    return {"num_windows": len(windows), "by_phase": by_phase, "by_step": by_step}


def _mujoco_rollout_window(
    robot: PotatoArmSeed,
    ep: dict[str, np.ndarray],
    t: int,
    actions_seq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Restore MuJoCo state at step `t` and step `actions_seq`, returning `(ee_end, cube_end, grip_end)`."""
    assert robot.model is not None and robot.data is not None
    robot.data.mocap_pos[robot._target_mocap_id] = ep["target_pos"]
    robot.data.mocap_quat[robot._target_mocap_id] = [1.0, 0.0, 0.0, 0.0]

    if "mj_qpos" in ep and "mj_qvel" in ep:
        robot.data.qpos[:] = ep["mj_qpos"][t]
        robot.data.qvel[:] = ep["mj_qvel"][t]
    else:
        robot._apply_qpos_and_ctrl(ep["q"][t].astype(np.float64))
        robot.data.qpos[robot._cube_qpos_adr : robot._cube_qpos_adr + 3] = ep["cube_pos"][t]
        robot.data.qpos[robot._cube_qpos_adr + 3 : robot._cube_qpos_adr + 7] = ep["cube_quat"][t]
        robot.data.qvel[:] = 0.0

    robot._smoothed_ctrl = ep["smoothed_ctrl"][t].astype(np.float64).copy()
    robot._target_ctrl = ep["smoothed_ctrl"][t].astype(np.float64).copy()
    mujoco.mj_forward(robot.model, robot.data)

    for k in range(len(actions_seq)):
        act = actions_seq[k]
        act_dict = {f"{j}.pos": float(act[i]) for i, j in enumerate(POTATO_ARM_SEED_JOINTS)}
        robot.send_action(act_dict)

    ee_end = robot.data.site_xpos[robot._ee_site_id].copy().astype(np.float64)
    cube_end = robot.data.qpos[robot._cube_qpos_adr : robot._cube_qpos_adr + 3].copy().astype(np.float64)
    grip_end = float(robot._current_q5()[4])
    return ee_end, cube_end, grip_end


def _cosine_and_ratio(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0, 0.0
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb)), float(na / nb)


def check_wm_gradients(
    wm: ResidualWorldModelEnsemble,
    episodes: list[dict[str, np.ndarray]],
    xml_path: str = DEFAULT_XML_PATH,
    grad_horizon: int = 5,
    num_windows: int = 30,
    eps_arm: float = 1e-3,
    eps_grip: float = 2e-4,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> dict:
    """Compare WM autograd Jacobians against MuJoCo central finite differences on contact windows."""
    dev = torch.device(device)
    wm.eval()

    # Prioritize contact-rich & transport windows where cylinder/gripper physics actually interact
    contact_cands: list[tuple[int, int]] = []
    other_cands: list[tuple[int, int]] = []
    for ep_i, ep in enumerate(episodes):
        T = len(ep["action"])
        if T <= grad_horizon + 2:
            continue
        for t in range(1, T - grad_horizon, 3):
            ph = _classify_window_phase(ep, t, grad_horizon)
            if ph in ("contact_grasp", "transport", "release"):
                contact_cands.append((ep_i, t))
            else:
                other_cands.append((ep_i, t))

    rng = np.random.default_rng(seed)
    chosen: list[tuple[int, int]] = []
    if contact_cands:
        n_c = min(num_windows, len(contact_cands))
        idx = rng.choice(len(contact_cands), size=n_c, replace=False)
        chosen.extend([contact_cands[i] for i in idx])
    if len(chosen) < num_windows and other_cands:
        n_o = min(num_windows - len(chosen), len(other_cands))
        idx = rng.choice(len(other_cands), size=n_o, replace=False)
        chosen.extend([other_cands[i] for i in idx])

    if not chosen:
        return {"num_windows": 0}

    robot = PotatoArmSeed(
        PotatoArmSeedConfig(
            xml_path=xml_path,
            show_viewer=False,
            show_hud=False,
            use_camera=False,
            randomize_cube=False,
            randomize_target=False,
        )
    )
    robot.connect()

    eps_vec = np.array([eps_arm, eps_arm, eps_arm, eps_arm, eps_grip], dtype=np.float64)
    lo = np.array(
        [robot.model.actuator_ctrlrange[aid][0] for aid in robot._arm_act_ids] + [0.0],
        dtype=np.float64,
    )
    hi = np.array(
        [robot.model.actuator_ctrlrange[aid][1] for aid in robot._arm_act_ids] + [0.0127],
        dtype=np.float64,
    )

    ee_cos_list, ee_ratio_list = [], []
    grip_cos_list, grip_ratio_list = [], []
    cube_cos_list, cube_ratio_list = [], []
    has_exact_mj_state = any("mj_qpos" in ep for ep in episodes)

    try:
        for ep_i, t in chosen:
            ep = episodes[ep_i]
            # Nudge actions slightly inside [lo + eps, hi - eps] so central differences stay in bounds
            base_acts = np.clip(
                ep["action"][t : t + grad_horizon].astype(np.float64),
                lo + eps_vec,
                hi - eps_vec,
            )

            # 1. MuJoCo central finite-difference Jacobians w.r.t. base_acts (H, 5)
            j_mj_ee = np.zeros((3, grad_horizon, 5), dtype=np.float64)
            j_mj_cube = np.zeros((3, grad_horizon, 5), dtype=np.float64)
            j_mj_grip = np.zeros((grad_horizon, 5), dtype=np.float64)

            for k in range(grad_horizon):
                for j in range(5):
                    a_p = base_acts.copy()
                    a_m = base_acts.copy()
                    a_p[k, j] += eps_vec[j]
                    a_m[k, j] -= eps_vec[j]
                    ee_p, c_p, g_p = _mujoco_rollout_window(robot, ep, t, a_p)
                    ee_m, c_m, g_m = _mujoco_rollout_window(robot, ep, t, a_m)
                    denom = 2.0 * eps_vec[j]
                    j_mj_ee[:, k, j] = (ee_p - ee_m) / denom
                    j_mj_cube[:, k, j] = (c_p - c_m) / denom
                    j_mj_grip[k, j] = (g_p - g_m) / denom

            # 2. World Model autograd Jacobians w.r.t. base_acts
            q0 = torch.from_numpy(ep["q"][t]).unsqueeze(0).to(dev)
            pq0 = torch.from_numpy(ep["q"][t - 1]).unsqueeze(0).to(dev)
            c0 = torch.from_numpy(ep["cube_pos"][t]).unsqueeze(0).to(dev)
            pc0 = torch.from_numpy(ep["cube_pos"][t - 1]).unsqueeze(0).to(dev)
            ax0 = torch.from_numpy(ep["cube_axis"][t]).unsqueeze(0).to(dev)
            pax0 = torch.from_numpy(ep["cube_axis"][t - 1]).unsqueeze(0).to(dev)
            sc0 = torch.from_numpy(ep["smoothed_ctrl"][t]).unsqueeze(0).to(dev)
            tgt = torch.from_numpy(ep["target_pos"]).unsqueeze(0).to(dev)
            acts_t = torch.tensor(base_acts, dtype=torch.float32, device=dev).unsqueeze(0).requires_grad_(True)

            pred = wm.rollout(
                q0,
                pq0,
                c0,
                pc0,
                tgt,
                acts_t,
                cube_axis0=ax0,
                prev_cube_axis0=pax0,
                smoothed_ctrl0=sc0,
            )
            ee_end = pred["ee_pos"][0, -1]  # (3,)
            cube_end = pred["cube_pos"][0, -1]  # (3,)
            grip_end = pred["q"][0, -1, 4]  # ()

            j_wm_ee = np.zeros((3, grad_horizon, 5), dtype=np.float64)
            j_wm_cube = np.zeros((3, grad_horizon, 5), dtype=np.float64)
            for d_idx in range(3):
                g_ee = torch.autograd.grad(ee_end[d_idx], acts_t, retain_graph=True)[0][0]
                g_c = torch.autograd.grad(cube_end[d_idx], acts_t, retain_graph=True)[0][0]
                j_wm_ee[d_idx] = g_ee.detach().cpu().numpy()
                j_wm_cube[d_idx] = g_c.detach().cpu().numpy()
            j_wm_grip = torch.autograd.grad(grip_end, acts_t, retain_graph=False)[0][0].detach().cpu().numpy()

            # Compare arm->ee, grip->grip, and active contact a->cube Jacobians
            if np.linalg.norm(j_mj_ee[:, :, :4]) > 1e-5:
                c_val, r_val = _cosine_and_ratio(j_wm_ee[:, :, :4], j_mj_ee[:, :, :4])
                ee_cos_list.append(c_val)
                ee_ratio_list.append(r_val)

            if np.linalg.norm(j_mj_grip[:, 4]) > 1e-3:
                c_val, r_val = _cosine_and_ratio(j_wm_grip[:, 4], j_mj_grip[:, 4])
                grip_cos_list.append(c_val)
                grip_ratio_list.append(r_val)

            # Scale grip column to match arm action units when comparing full 5D cube Jacobian
            col_scale = np.array([1.0, 1.0, 1.0, 1.0, 0.01], dtype=np.float64)[None, None, :]
            mj_c_s = j_mj_cube * col_scale
            wm_c_s = j_wm_cube * col_scale
            if np.linalg.norm(mj_c_s) > 1e-4:
                c_val, r_val = _cosine_and_ratio(wm_c_s, mj_c_s)
                cube_cos_list.append(c_val)
                cube_ratio_list.append(r_val)
    finally:
        robot.disconnect()

    return {
        "num_windows": len(chosen),
        "grad_horizon": grad_horizon,
        "exact_mj_state": has_exact_mj_state,
        "ee_arm_n": len(ee_cos_list),
        "ee_arm_cos": float(np.mean(ee_cos_list)) if ee_cos_list else float("nan"),
        "ee_arm_ratio": float(np.mean(ee_ratio_list)) if ee_ratio_list else float("nan"),
        "grip_n": len(grip_cos_list),
        "grip_cos": float(np.mean(grip_cos_list)) if grip_cos_list else float("nan"),
        "grip_ratio": float(np.mean(grip_ratio_list)) if grip_ratio_list else float("nan"),
        "cube_contact_n": len(cube_cos_list),
        "cube_contact_cos": float(np.mean(cube_cos_list)) if cube_cos_list else float("nan"),
        "cube_contact_ratio": float(np.mean(cube_ratio_list)) if cube_ratio_list else float("nan"),
    }


def diagnose_world_model(
    wm_path: str | Path,
    data_dir: str | Path | Sequence[str | Path],
    xml_path: str = DEFAULT_XML_PATH,
    horizon: int | None = None,
    grad_horizon: int = 5,
    num_grad_windows: int = 30,
    device: str = "cuda",
    seed: int = 42,
) -> dict:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)

    wm = ResidualWorldModelEnsemble.load(wm_path, device=dev)
    ep_files = collect_episode_files(data_dir)
    if not ep_files:
        raise FileNotFoundError(f"No ep_*.npz found in {data_dir}")

    episodes = [_load_episode_dict(p) for p in ep_files]
    eval_h = horizon if horizon is not None else int(getattr(wm.config, "trained_horizon", 20))

    offline = evaluate_wm_offline(wm, episodes, horizon=eval_h, device=dev)
    grad_res = check_wm_gradients(
        wm,
        episodes,
        xml_path=xml_path,
        grad_horizon=grad_horizon,
        num_windows=num_grad_windows,
        device=dev,
        seed=seed,
    )

    print("\n================ World Model Offline Diagnostics ================")
    print(f"WM: {wm_path} | episodes={len(episodes)} | eval_horizon={eval_h} | windows={offline['num_windows']}")
    if offline["by_phase"]:
        print(f"{'Phase':<15s} | {'N':>5s} | {'EE(mm)':>7s} | {'Cube(mm)':>8s} | {'Grip(mm)':>8s} | {'Axis(deg)':>9s} | {'Std(mm)':>7s}")
        print("-" * 74)
        for ph, m in offline["by_phase"].items():
            print(
                f"{ph:<15s} | {m['n']:5d} | {m['ee_mm']:7.2f} | {m['cube_mm']:8.2f} | "
                f"{m['grip_mm']:8.2f} | {m['axis_deg']:9.2f} | {m['cube_std_mm']:7.2f}"
            )
    if offline["by_step"]:
        print("-" * 74)
        for st, m in offline["by_step"].items():
            print(
                f"step t={st:<2d}       |       | {m['ee_mm']:7.2f} | {m['cube_mm']:8.2f} | "
                f"{m['grip_mm']:8.2f} | {m['axis_deg']:9.2f} | {m['cube_std_mm']:7.2f}"
            )

    print("\n---------------- MuJoCo Finite-Difference Gradient Check ----------------")
    print(
        f"windows={grad_res.get('num_windows', 0)} | grad_H={grad_horizon} | "
        f"exact_mj_state={grad_res.get('exact_mj_state', False)}"
    )
    print(
        f"  d(ee)/d(a_arm)      : cos={grad_res.get('ee_arm_cos', float('nan')):+.3f} | "
        f"norm_ratio={grad_res.get('ee_arm_ratio', float('nan')):.2f} (n={grad_res.get('ee_arm_n', 0)})"
    )
    print(
        f"  d(grip)/d(a_grip)   : cos={grad_res.get('grip_cos', float('nan')):+.3f} | "
        f"norm_ratio={grad_res.get('grip_ratio', float('nan')):.2f} (n={grad_res.get('grip_n', 0)})"
    )
    print(
        f"  d(cube)/d(a)[active]: cos={grad_res.get('cube_contact_cos', float('nan')):+.3f} | "
        f"norm_ratio={grad_res.get('cube_contact_ratio', float('nan')):.2f} (n={grad_res.get('cube_contact_n', 0)})"
    )
    print("=========================================================================\n")

    return {"offline": offline, "gradients": grad_res}


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose Plan A+ v2 world model accuracy & MuJoCo gradient fidelity")
    parser.add_argument("--wm_path", type=str, required=True)
    parser.add_argument("--data_dir", nargs="+", required=True)
    parser.add_argument("--xml_path", type=str, default=DEFAULT_XML_PATH)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--grad_horizon", type=int, default=5)
    parser.add_argument("--num_grad_windows", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    diagnose_world_model(
        wm_path=args.wm_path,
        data_dir=args.data_dir,
        xml_path=args.xml_path,
        horizon=args.horizon,
        grad_horizon=args.grad_horizon,
        num_grad_windows=args.num_grad_windows,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
