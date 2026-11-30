"""Train the Plan A+ Differentiable Residual World Model Ensemble on collected MuJoCo rollouts.

Uses multi-step autoregressive rollout loss (default H=12 steps) so the model learns accurate
multi-step joint tracking + contact dynamics for BPTT fine-tuning of ACT.

Usage:
    python -m lerobot.world_model.train_wm \
        --data_dir outputs/world_model/rollout_data \
        --output_path outputs/world_model/wm_ensemble.pt \
        --epochs 60
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .diff_fk import DEFAULT_XML_PATH
from .dynamics_model import ResidualWorldModelEnsemble, WorldModelConfig


class TrajectorySequenceDataset(Dataset):
    """Slices episode `.npz` files into fixed-horizon (H) multi-step transition windows."""

    def __init__(self, ep_files: list[Path], horizon: int = 12, contact_oversample: int = 3):
        self.horizon = horizon
        self.episodes: list[dict[str, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []

        for ep_idx, path in enumerate(ep_files):
            d = np.load(path)
            q = d["q"].astype(np.float32)  # (T+1, 5)
            action = d["action"].astype(np.float32)  # (T, 5)
            ee_pos = d["ee_pos"].astype(np.float32)  # (T+1, 3)
            cube_pos = d["cube_pos"].astype(np.float32)  # (T+1, 3)
            target_pos = d["target_pos"].astype(np.float32)  # (3,)

            T = len(action)
            if T <= horizon + 1:
                continue

            self.episodes.append(
                {
                    "q": q,
                    "action": action,
                    "ee_pos": ee_pos,
                    "cube_pos": cube_pos,
                    "target_pos": target_pos,
                }
            )
            cur_ep = len(self.episodes) - 1
            for t in range(1, T - horizon):
                self.index.append((cur_ep, t))
                # Oversample windows where the cube moves or gripper is near the cube
                cube_disp = float(np.linalg.norm(cube_pos[t + horizon] - cube_pos[t]))
                ee_cube_dist = float(np.linalg.norm(ee_pos[t] - cube_pos[t]))
                if cube_disp > 0.002 or ee_cube_dist < 0.030:
                    for _ in range(contact_oversample):
                        self.index.append((cur_ep, t))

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
            "target_pos": torch.from_numpy(ep["target_pos"]),
            "actions": torch.from_numpy(ep["action"][t : t + H]),
            "q_gt": torch.from_numpy(ep["q"][t + 1 : t + H + 1]),
            "ee_gt": torch.from_numpy(ep["ee_pos"][t + 1 : t + H + 1]),
            "cube_gt": torch.from_numpy(ep["cube_pos"][t + 1 : t + H + 1]),
        }


def compute_wm_loss(pred: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    # Scale joint errors so gripper (0..0.0127 m) has comparable gradient magnitude to revolute joints (~rad)
    q_scale = torch.tensor([1.0, 1.0, 1.0, 1.0, 50.0], device=pred["q"].device, dtype=pred["q"].dtype)
    q_loss = F.smooth_l1_loss(pred["q"] * q_scale, batch["q_gt"] * q_scale, beta=0.02)

    # End-effector error in millimeters (gradient flows through exact DiffFK into joint residual net!)
    ee_mm_err = (pred["ee_pos"] - batch["ee_gt"]) * 1000.0
    ee_loss = F.smooth_l1_loss(ee_mm_err, torch.zeros_like(ee_mm_err), beta=1.0)

    # Cube position error in millimeters + velocity consistency
    cube_mm_err = (pred["cube_pos"] - batch["cube_gt"]) * 1000.0
    cube_loss = F.smooth_l1_loss(cube_mm_err, torch.zeros_like(cube_mm_err), beta=1.0)

    pred_cube_vel = (pred["cube_pos"][:, 1:] - pred["cube_pos"][:, :-1]) * 1000.0
    gt_cube_vel = (batch["cube_gt"][:, 1:] - batch["cube_gt"][:, :-1]) * 1000.0
    vel_loss = F.smooth_l1_loss(pred_cube_vel, gt_cube_vel, beta=0.5)

    loss = 1.0 * q_loss + 0.15 * ee_loss + 1.5 * cube_loss + 0.5 * vel_loss
    metrics = {
        "loss": float(loss.item()),
        "q_mae": float((pred["q"] - batch["q_gt"]).abs().mean().item()),
        "ee_mm": float(torch.linalg.norm(pred["ee_pos"] - batch["ee_gt"], dim=-1).mean().item() * 1000.0),
        "cube_mm": float(torch.linalg.norm(pred["cube_pos"] - batch["cube_gt"], dim=-1).mean().item() * 1000.0),
    }
    return loss, metrics


def train_world_model(
    data_dir: str | Path,
    output_path: str | Path,
    xml_path: str = DEFAULT_XML_PATH,
    horizon: int = 12,
    ensemble_size: int = 4,
    epochs: int = 60,
    batch_size: int = 2048,
    lr: float = 2e-3,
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

    ep_files = sorted(Path(data_dir).glob("ep_*.npz"))
    if len(ep_files) < 2:
        raise FileNotFoundError(f"Need at least 2 episode files in {data_dir}, found {len(ep_files)}")

    n_val = max(1, int(round(len(ep_files) * 0.15)))
    train_files = ep_files[:-n_val]
    val_files = ep_files[-n_val:]

    train_ds = TrajectorySequenceDataset(train_files, horizon=horizon, contact_oversample=3)
    val_ds = TrajectorySequenceDataset(val_files, horizon=horizon, contact_oversample=0)
    print(
        f"[Train WM] {len(train_files)} train eps ({len(train_ds)} windows), "
        f"{len(val_files)} val eps ({len(val_ds)} windows), H={horizon}, E={ensemble_size}, bs={batch_size}"
    )

    cfg = WorldModelConfig(xml_path=xml_path, ensemble_size=ensemble_size)
    ensemble = ResidualWorldModelEnsemble(cfg).to(device)

    def _materialize_to_device(ds: TrajectorySequenceDataset) -> dict[str, torch.Tensor]:
        n = len(ds)
        keys = ("q0", "prev_q0", "cube_pos0", "prev_cube_pos0", "target_pos", "actions", "q_gt", "ee_gt", "cube_gt")
        bufs: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
        for i in range(n):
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
        gen = torch.Generator(device=device).manual_seed(seed + m_idx * 101)
        optimizer = torch.optim.AdamW(member.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

        best_val = float("inf")
        best_state = None

        for epoch in range(1, epochs + 1):
            member.train()
            perm = torch.randperm(n_train, generator=gen, device=device)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                batch = {k: v[idx] for k, v in train_gpu.items()}
                pred = member.rollout(
                    batch["q0"],
                    batch["prev_q0"],
                    batch["cube_pos0"],
                    batch["prev_cube_pos0"],
                    batch["target_pos"],
                    batch["actions"],
                )
                loss, _ = compute_wm_loss(pred, batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(member.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            if epoch % 10 == 0 or epoch == epochs:
                member.eval()
                val_losses, ee_mms, cube_mms = [], [], []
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
                        )
                        vloss, metrics = compute_wm_loss(pred, batch)
                        val_losses.append(vloss.item())
                        ee_mms.append(metrics["ee_mm"])
                        cube_mms.append(metrics["cube_mm"])
                mean_val = float(np.mean(val_losses))
                if mean_val < best_val:
                    best_val = mean_val
                    best_state = {k: v.detach().cpu().clone() for k, v in member.state_dict().items()}
                print(
                    f"[Train WM] member {m_idx + 1}/{ensemble_size} | ep {epoch:3d}/{epochs} | "
                    f"val_loss={mean_val:.4f} | ee_err={np.mean(ee_mms):.2f}mm | "
                    f"cube_err={np.mean(cube_mms):.2f}mm | {time.perf_counter() - t0:.1f}s"
                )

        if best_state is not None:
            member.load_state_dict(best_state)

    ensemble.save(output_path)
    print(f"[Train WM] Saved Plan A+ ensemble world model to {output_path}")
    return ensemble


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Plan A+ Residual World Model Ensemble")
    parser.add_argument("--data_dir", type=str, default="outputs/world_model/rollout_data")
    parser.add_argument("--output_path", type=str, default="outputs/world_model/wm_ensemble.pt")
    parser.add_argument("--xml_path", type=str, default=DEFAULT_XML_PATH)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--ensemble_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2e-3)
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
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
