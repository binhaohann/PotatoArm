"""Train the Plan A+ v2 Differentiable Residual World Model Ensemble on collected MuJoCo rollouts.

Key improvements (P0 + P1):
- Multi-directory data accumulation across Dyna rounds (`--data_dir dir1 dir2 ...`).
- Mode-stratified random train/val split so clean, noisy, and probe episodes appear in BOTH train
  and val (fixes the bug where slicing the last 15% dropped all probe episodes from training).
- Aligned default horizon H=20 matching ACT fine-tuning horizon (`trained_horizon` stored in config).
- Supervises contact-aware gripper kinematics (`grip_mm`), exact FK end-effector (`ee_mm`),
  3D cylinder position + velocity (`cube_mm`), and cylinder Z-axis orientation (`axis_deg`), with
  exact `_smoothed_ctrl` hidden state.
- Episode-level bootstrap resampling per ensemble member for genuine epistemic diversity.

Usage:
    python -m lerobot.world_model.train_wm \
        --data_dir outputs/world_model/round_1_rollouts outputs/world_model/round_2_rollouts \
        --output_path outputs/world_model/wm_ensemble.pt \
        --horizon 20 --epochs 60
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .diff_fk import DEFAULT_XML_PATH
from .dynamics_model import (
    ResidualWorldModelEnsemble,
    WorldModelConfig,
    collect_episode_files,
    quat_wxyz_to_z_axis_np,
    reconstruct_smoothed_ctrl_np,
)


def stratified_train_val_split(
    ep_files: list[Path],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[Path], list[Path], dict[str, tuple[int, int]]]:
    """Stratified random split by episode `mode` so every mode is represented in train and val."""
    if len(ep_files) < 2:
        raise ValueError(f"Need at least 2 episodes to split train/val, got {len(ep_files)}")

    by_mode: dict[str, list[Path]] = defaultdict(list)
    for path in ep_files:
        mode = "unknown"
        with np.load(path) as d:
            if "mode" in d:
                mode = str(d["mode"].item())
        by_mode[mode].append(path)

    rng = np.random.default_rng(seed)
    train_files: list[Path] = []
    val_files: list[Path] = []
    summary: dict[str, tuple[int, int]] = {}

    for mode in sorted(by_mode.keys()):
        group = list(by_mode[mode])
        perm = rng.permutation(len(group))
        shuffled = [group[i] for i in perm]
        if len(shuffled) >= 2:
            n_val = max(1, int(round(len(shuffled) * val_ratio)))
            n_val = min(n_val, len(shuffled) - 1)
            v = shuffled[:n_val]
            t = shuffled[n_val:]
        else:
            t = shuffled
            v = []
        train_files.extend(t)
        val_files.extend(v)
        summary[mode] = (len(t), len(v))

    # Fallback when every mode had only 1 episode: move 1 shuffled file into val
    if not val_files:
        idx = int(rng.integers(0, len(train_files)))
        val_files.append(train_files.pop(idx))

    return train_files, val_files, summary


class TrajectorySequenceDataset(Dataset):
    """Slices episode `.npz` files into fixed-horizon (H) multi-step transition windows."""

    def __init__(self, ep_files: list[Path], horizon: int = 20, contact_oversample: int = 3):
        self.horizon = horizon
        self.episodes: list[dict[str, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []
        self.ep_window_ranges: list[tuple[int, int]] = []

        for path in ep_files:
            with np.load(path) as d:
                q = d["q"].astype(np.float32)  # (T+1, 5)
                action = d["action"].astype(np.float32)  # (T, 5)
                ee_pos = d["ee_pos"].astype(np.float32)  # (T+1, 3)
                cube_pos = d["cube_pos"].astype(np.float32)  # (T+1, 3)
                target_pos = d["target_pos"].astype(np.float32)  # (3,)
                if "cube_quat" in d:
                    cube_axis = quat_wxyz_to_z_axis_np(d["cube_quat"])
                else:
                    cube_axis = np.zeros_like(cube_pos, dtype=np.float32)
                    cube_axis[..., 2] = 1.0
                if "smoothed_ctrl" in d:
                    smoothed_ctrl = d["smoothed_ctrl"].astype(np.float32)
                else:
                    smoothed_ctrl = reconstruct_smoothed_ctrl_np(q[0], action)

            T = len(action)
            if T <= horizon + 1:
                continue

            self.episodes.append(
                {
                    "q": q,
                    "action": action,
                    "ee_pos": ee_pos,
                    "cube_pos": cube_pos,
                    "cube_axis": cube_axis,
                    "smoothed_ctrl": smoothed_ctrl,
                    "target_pos": target_pos,
                }
            )
            cur_ep = len(self.episodes) - 1
            start_idx = len(self.index)
            for t in range(1, T - horizon):
                self.index.append((cur_ep, t))
                # Oversample windows where the cylinder moves, gripper actuates, or EE is near cylinder
                cube_disp = float(np.linalg.norm(cube_pos[t + horizon] - cube_pos[t]))
                ee_cube_dist = float(np.linalg.norm(ee_pos[t] - cube_pos[t]))
                grip_disp = float(np.max(np.abs(q[t + 1 : t + horizon + 1, 4] - q[t, 4])))
                if cube_disp > 0.002 or ee_cube_dist < 0.030 or grip_disp > 0.0015:
                    for _ in range(contact_oversample):
                        self.index.append((cur_ep, t))
            end_idx = len(self.index)
            if end_idx > start_idx:
                self.ep_window_ranges.append((start_idx, end_idx))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, t = self.index[idx]
        ep = self.episodes[ep_idx]
        H = self.horizon
        return {
            "q0": torch.from_numpy(ep["q"][t]),
            "prev_q0": torch.from_numpy(ep["q"][t - 1]),
            "cube_pos0": torch.from_numpy(ep["cube_pos"][t]),
            "prev_cube_pos0": torch.from_numpy(ep["cube_pos"][t - 1]),
            "cube_axis0": torch.from_numpy(ep["cube_axis"][t]),
            "prev_cube_axis0": torch.from_numpy(ep["cube_axis"][t - 1]),
            "smoothed_ctrl0": torch.from_numpy(ep["smoothed_ctrl"][t]),
            "target_pos": torch.from_numpy(ep["target_pos"]),
            "actions": torch.from_numpy(ep["action"][t : t + H]),
            "q_gt": torch.from_numpy(ep["q"][t + 1 : t + H + 1]),
            "ee_gt": torch.from_numpy(ep["ee_pos"][t + 1 : t + H + 1]),
            "cube_gt": torch.from_numpy(ep["cube_pos"][t + 1 : t + H + 1]),
            "cube_axis_gt": torch.from_numpy(ep["cube_axis"][t + 1 : t + H + 1]),
        }


def compute_wm_loss(
    pred: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    # Scale joint errors so gripper (0..0.0127 m) has comparable gradient magnitude to revolute joints (~rad)
    q_scale = torch.tensor([1.0, 1.0, 1.0, 1.0, 50.0], device=pred["q"].device, dtype=pred["q"].dtype)
    q_loss = F.smooth_l1_loss(pred["q"] * q_scale, batch["q_gt"] * q_scale, beta=0.02)

    # Explicit millimeter supervision on gripper state (critical for distinguishing cylinder grasp vs empty close)
    grip_mm_err = (pred["q"][..., 4] - batch["q_gt"][..., 4]) * 1000.0
    grip_loss = F.smooth_l1_loss(grip_mm_err, torch.zeros_like(grip_mm_err), beta=0.5)

    # End-effector error in millimeters (gradient flows through exact DiffFK into joint residual net!)
    ee_mm_err = (pred["ee_pos"] - batch["ee_gt"]) * 1000.0
    ee_loss = F.smooth_l1_loss(ee_mm_err, torch.zeros_like(ee_mm_err), beta=1.0)

    # Cube position error in millimeters + velocity consistency
    cube_mm_err = (pred["cube_pos"] - batch["cube_gt"]) * 1000.0
    cube_loss = F.smooth_l1_loss(cube_mm_err, torch.zeros_like(cube_mm_err), beta=1.0)

    pred_cube_vel = (pred["cube_pos"][:, 1:] - pred["cube_pos"][:, :-1]) * 1000.0
    gt_cube_vel = (batch["cube_gt"][:, 1:] - batch["cube_gt"][:, :-1]) * 1000.0
    vel_loss = F.smooth_l1_loss(pred_cube_vel, gt_cube_vel, beta=0.5)

    # Cylinder Z-axis orientation loss
    axis_diff = (pred["cube_axis"] - batch["cube_axis_gt"]) * 10.0
    axis_loss = F.smooth_l1_loss(axis_diff, torch.zeros_like(axis_diff), beta=0.5)

    loss = (
        1.0 * q_loss
        + 0.4 * grip_loss
        + 0.15 * ee_loss
        + 1.5 * cube_loss
        + 0.5 * vel_loss
        + 0.3 * axis_loss
    )

    with torch.no_grad():
        cos_sim = (pred["cube_axis"] * batch["cube_axis_gt"]).sum(dim=-1).clamp(-1.0, 1.0)
        axis_deg = float(torch.rad2deg(torch.acos(cos_sim)).mean().item())
        grip_mm = float(grip_mm_err.abs().mean().item())

    metrics = {
        "loss": float(loss.item()),
        "q_mae": float((pred["q"] - batch["q_gt"]).abs().mean().item()),
        "grip_mm": grip_mm,
        "ee_mm": float(torch.linalg.norm(pred["ee_pos"] - batch["ee_gt"], dim=-1).mean().item() * 1000.0),
        "cube_mm": float(torch.linalg.norm(pred["cube_pos"] - batch["cube_gt"], dim=-1).mean().item() * 1000.0),
        "axis_deg": axis_deg,
    }
    return loss, metrics


def _build_member_bootstrap_indices(
    ep_window_ranges: list[tuple[int, int]],
    n_total_windows: int,
    seed: int,
    bootstrap: bool,
    device: str | torch.device,
) -> torch.Tensor:
    """Episode-level bootstrap index tensor for one ensemble member (window-level fallback if <4 eps)."""
    if not bootstrap:
        return torch.arange(n_total_windows, dtype=torch.long, device=device)

    rng = np.random.default_rng(seed)
    n_eps = len(ep_window_ranges)
    if n_eps >= 4:
        sampled_eps = rng.integers(0, n_eps, size=n_eps)
        chunks = [np.arange(ep_window_ranges[e][0], ep_window_ranges[e][1], dtype=np.int64) for e in sampled_eps]
        idx_np = np.concatenate(chunks, axis=0)
    else:
        idx_np = rng.integers(0, n_total_windows, size=n_total_windows, dtype=np.int64)
    return torch.from_numpy(idx_np).to(device)


def train_world_model(
    data_dir: str | Path | Sequence[str | Path],
    output_path: str | Path,
    xml_path: str = DEFAULT_XML_PATH,
    horizon: int = 20,
    ensemble_size: int = 4,
    epochs: int = 60,
    batch_size: int = 2048,
    lr: float = 2e-3,
    val_ratio: float = 0.15,
    bootstrap: bool = True,
    device: str = "cuda",
    seed: int = 42,
) -> ResidualWorldModelEnsemble:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(seed)
    np.random.seed(seed)

    ep_files = collect_episode_files(data_dir)
    if len(ep_files) < 2:
        raise FileNotFoundError(f"Need at least 2 episode files in {data_dir}, found {len(ep_files)}")

    train_files, val_files, split_summary = stratified_train_val_split(
        ep_files, val_ratio=val_ratio, seed=seed
    )

    train_ds = TrajectorySequenceDataset(train_files, horizon=horizon, contact_oversample=3)
    val_ds = TrajectorySequenceDataset(val_files, horizon=horizon, contact_oversample=0)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Empty dataset after slicing with horizon={horizon} "
            f"(train={len(train_ds)} windows, val={len(val_ds)} windows)."
        )

    split_str = ", ".join(f"{m}:{t}tr/{v}va" for m, (t, v) in split_summary.items())
    print(
        f"[Train WM] {len(train_files)} train eps ({len(train_ds)} windows), "
        f"{len(val_files)} val eps ({len(val_ds)} windows) [{split_str}] | "
        f"H={horizon}, E={ensemble_size}, bootstrap={bootstrap}, bs={batch_size}"
    )

    cfg = WorldModelConfig(
        xml_path=xml_path,
        ensemble_size=ensemble_size,
        trained_horizon=horizon,
    )
    ensemble = ResidualWorldModelEnsemble(cfg).to(device)

    keys = (
        "q0",
        "prev_q0",
        "cube_pos0",
        "prev_cube_pos0",
        "cube_axis0",
        "prev_cube_axis0",
        "smoothed_ctrl0",
        "target_pos",
        "actions",
        "q_gt",
        "ee_gt",
        "cube_gt",
        "cube_axis_gt",
    )

    def _materialize_to_device(ds: TrajectorySequenceDataset) -> dict[str, torch.Tensor]:
        bufs: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
        for i in range(len(ds)):
            item = ds[i]
            for k in keys:
                bufs[k].append(item[k])
        return {k: torch.stack(bufs[k], dim=0).to(device) for k in keys}

    train_gpu = _materialize_to_device(train_ds)
    val_gpu = _materialize_to_device(val_ds)
    n_train = len(train_ds)
    n_val_w = len(val_ds)

    t0 = time.perf_counter()
    for m_idx, member in enumerate(ensemble.members):
        member_pool = _build_member_bootstrap_indices(
            train_ds.ep_window_ranges,
            n_train,
            seed=seed + m_idx * 997 + 17,
            bootstrap=bootstrap,
            device=device,
        )
        n_member = int(member_pool.numel())
        gen = torch.Generator(device=device).manual_seed(seed + m_idx * 101)
        optimizer = torch.optim.AdamW(member.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

        best_val = float("inf")
        best_state = None

        for epoch in range(1, epochs + 1):
            member.train()
            perm = torch.randperm(n_member, generator=gen, device=device)
            shuffled_idx = member_pool[perm]
            for start in range(0, n_member, batch_size):
                idx = shuffled_idx[start : start + batch_size]
                batch = {k: v[idx] for k, v in train_gpu.items()}
                pred = member.rollout(
                    batch["q0"],
                    batch["prev_q0"],
                    batch["cube_pos0"],
                    batch["prev_cube_pos0"],
                    batch["target_pos"],
                    batch["actions"],
                    cube_axis0=batch["cube_axis0"],
                    prev_cube_axis0=batch["prev_cube_axis0"],
                    smoothed_ctrl0=batch["smoothed_ctrl0"],
                )
                loss, _ = compute_wm_loss(pred, batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(member.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            if epoch % 10 == 0 or epoch == epochs:
                member.eval()
                val_losses, ee_mms, cube_mms, grip_mms, axis_degs = [], [], [], [], []
                with torch.no_grad():
                    for start in range(0, n_val_w, batch_size):
                        batch = {k: v[start : start + batch_size] for k, v in val_gpu.items()}
                        pred = member.rollout(
                            batch["q0"],
                            batch["prev_q0"],
                            batch["cube_pos0"],
                            batch["prev_cube_pos0"],
                            batch["target_pos"],
                            batch["actions"],
                            cube_axis0=batch["cube_axis0"],
                            prev_cube_axis0=batch["prev_cube_axis0"],
                            smoothed_ctrl0=batch["smoothed_ctrl0"],
                        )
                        vloss, metrics = compute_wm_loss(pred, batch)
                        val_losses.append(vloss.item())
                        ee_mms.append(metrics["ee_mm"])
                        cube_mms.append(metrics["cube_mm"])
                        grip_mms.append(metrics["grip_mm"])
                        axis_degs.append(metrics["axis_deg"])
                mean_val = float(np.mean(val_losses))
                if mean_val < best_val:
                    best_val = mean_val
                    best_state = {k: v.detach().cpu().clone() for k, v in member.state_dict().items()}
                print(
                    f"[Train WM] member {m_idx + 1}/{ensemble_size} | ep {epoch:3d}/{epochs} | "
                    f"val_loss={mean_val:.4f} | ee={np.mean(ee_mms):.2f}mm | "
                    f"cube={np.mean(cube_mms):.2f}mm | grip={np.mean(grip_mms):.2f}mm | "
                    f"axis={np.mean(axis_degs):.1f}deg | {time.perf_counter() - t0:.1f}s"
                )

        if best_state is not None:
            member.load_state_dict(best_state)

    ensemble.save(output_path)
    print(f"[Train WM] Saved Plan A+ v2 ensemble world model to {output_path}")
    return ensemble


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Plan A+ v2 Residual World Model Ensemble")
    parser.add_argument(
        "--data_dir",
        nargs="+",
        default=["outputs/world_model/rollout_data"],
        help="One or more rollout directories containing ep_*.npz files",
    )
    parser.add_argument("--output_path", type=str, default="outputs/world_model/wm_ensemble.pt")
    parser.add_argument("--xml_path", type=str, default=DEFAULT_XML_PATH)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--ensemble_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--no_bootstrap", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_world_model(
        data_dir=args.data_dir,
        output_path=args.output_path,
        xml_path=args.xml_path,
        horizon=args.horizon,
        ensemble_size=args.ensemble_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_ratio=args.val_ratio,
        bootstrap=not args.no_bootstrap,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
