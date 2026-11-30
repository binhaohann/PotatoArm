"""Fine-tune a pretrained ACT policy inside the Plan A+ Differentiable Residual World Model.

Core design:
1. Loads the pretrained ACT base checkpoint and its exact MEAN_STD normalizer stats onto GPU
   so normalization/unnormalization stays 100% differentiable.
2. Keeps ACT in deterministic inference mode (`z = 0`, dropout off) with autograd enabled,
   freezing the ResNet visual backbone and VAE encoder while fine-tuning the Transformer
   encoder/decoder & action head (or decoder-only with `--decoder_only`).
3. Rolls out the first `rollout_horizon` steps (default K=16) of ACT's predicted action chunk
   through the frozen Plan A+ ResidualWorldModelEnsemble (PD prior + residual + exact DiffFK
   + relative cube contact MLP).
4. Optimizes a staged, physics-aware pick-and-place-in-cup loss:
   - Phase 1 (Approach & Grasp): high-precision XY/Z alignment of `ee_center` to 8mm-radius
     red cylinder + gripper coordination + lift incentive.
   - Phase 2 (Lift, Clear 12mm Cup Wall & Drop into 10.5mm Cup): cup-center XY precision,
     wall-clearance height margin, and controlled descent + release when aligned.
   - Global safety & regularization: floor collision avoidance, action smoothness (1st/2nd order),
     ensemble epistemic uncertainty penalty (anti-exploitation), and Trust-Region anchoring to
     the frozen base ACT policy (plus optional BC loss on the original expert dataset).
5. Exports a standard LeRobot `pretrained_model` directory (with copied preprocessor/postprocessor
   files) ready for `lerobot-record` or `lerobot.world_model.eval_pick`.

Usage:
    python -m lerobot.world_model.finetune_act_wm \
        --base_policy_path outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model \
        --wm_path outputs/world_model/wm_ensemble.pt \
        --rollout_dir outputs/world_model/rollout_data \
        --output_dir outputs/train/act_PotatoArm_Seed_pick_wm_ft/pretrained_model \
        --steps 800
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import time

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

from .dynamics_model import FLOOR_Z, ResidualWorldModelEnsemble


class DifferentiableNormStats:
    """GPU-native differentiable MEAN_STD normalizer matching LeRobot's safetensors processors."""

    def __init__(self, pretrained_dir: Path, device: torch.device, eps: float = 1e-8):
        pre_files = sorted(pretrained_dir.glob("policy_preprocessor*normalizer*.safetensors"))
        post_files = sorted(pretrained_dir.glob("policy_postprocessor*unnormalizer*.safetensors"))
        if not pre_files or not post_files:
            raise FileNotFoundError(f"Could not find normalizer safetensors in {pretrained_dir}")

        pre = load_file(str(pre_files[0]))
        post = load_file(str(post_files[0]))
        self.eps = eps

        self.state_mean = pre["observation.state.mean"].to(device=device, dtype=torch.float32)
        self.state_std = pre["observation.state.std"].to(device=device, dtype=torch.float32)
        self.wrist_mean = pre["observation.images.wrist.mean"].to(device=device, dtype=torch.float32)
        self.wrist_std = pre["observation.images.wrist.std"].to(device=device, dtype=torch.float32)
        self.front_mean = pre["observation.images.front.mean"].to(device=device, dtype=torch.float32)
        self.front_std = pre["observation.images.front.std"].to(device=device, dtype=torch.float32)
        self.action_mean = post["action.mean"].to(device=device, dtype=torch.float32)
        self.action_std = post["action.std"].to(device=device, dtype=torch.float32)

    def normalize_obs(self, state: Tensor, wrist: Tensor, front: Tensor) -> dict[str, Tensor]:
        state_n = (state - self.state_mean) / (self.state_std + self.eps)
        wrist_n = (wrist - self.wrist_mean) / (self.wrist_std + self.eps)
        front_n = (front - self.front_mean) / (self.front_std + self.eps)
        return {
            OBS_STATE: state_n,
            "observation.images.wrist": wrist_n,
            "observation.images.front": front_n,
            OBS_IMAGES: [wrist_n, front_n],
        }

    def unnormalize_action(self, action_norm: Tensor) -> Tensor:
        return action_norm * self.action_std + self.action_mean

    def normalize_action(self, action_raw: Tensor) -> Tensor:
        return (action_raw - self.action_mean) / (self.action_std + self.eps)


class RolloutStateImageDataset(Dataset):
    """Loads rollout frames `(images, q0, prev_q0, cube0, prev_cube0, target_pos)` for WM fine-tuning."""

    def __init__(self, rollout_dir: str | Path, stride: int = 2, max_episodes: int | None = None):
        ep_files = sorted(Path(rollout_dir).glob("ep_*.npz"))
        if max_episodes is not None:
            ep_files = ep_files[:max_episodes]
        if not ep_files:
            raise FileNotFoundError(f"No ep_*.npz files found in {rollout_dir}")

        self.episodes: list[dict[str, np.ndarray]] = []
        self.samples: list[tuple[int, int]] = []

        for path in ep_files:
            d = np.load(path)
            T = len(d["action"])
            if T < 4:
                continue
            ep = {
                "q": d["q"].astype(np.float32),  # (T+1, 5)
                "cube_pos": d["cube_pos"].astype(np.float32),  # (T+1, 3)
                "target_pos": d["target_pos"].astype(np.float32),  # (3,)
                "wrist_rgb": d["wrist_rgb"],  # (T, H, W, 3) uint8
                "front_rgb": d["front_rgb"],  # (T, H, W, 3) uint8
            }
            ep_idx = len(self.episodes)
            self.episodes.append(ep)
            for t in range(1, T - 1, max(1, stride)):
                self.samples.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        ep_idx, t = self.samples[idx]
        ep = self.episodes[ep_idx]
        wrist = torch.from_numpy(np.ascontiguousarray(ep["wrist_rgb"][t])).permute(2, 0, 1).float() / 255.0
        front = torch.from_numpy(np.ascontiguousarray(ep["front_rgb"][t])).permute(2, 0, 1).float() / 255.0
        return {
            "wrist": wrist,
            "front": front,
            "q0": torch.from_numpy(ep["q"][t]),
            "prev_q0": torch.from_numpy(ep["q"][t - 1]),
            "cube_pos0": torch.from_numpy(ep["cube_pos"][t]),
            "prev_cube_pos0": torch.from_numpy(ep["cube_pos"][t - 1]),
            "target_pos": torch.from_numpy(ep["target_pos"]),
        }


def compute_pick_in_cup_loss(
    pred: dict[str, Tensor],
    actions_raw: Tensor,
    cube_pos0: Tensor,
    target_pos: Tensor,
    w_task: float = 1.0,
    w_safety: float = 1.0,
    w_smooth: float = 0.2,
    w_unc: float = 0.5,
) -> tuple[Tensor, dict[str, float]]:
    """Staged differentiable task + safety + uncertainty loss for PotatoArm_Seed pick-into-cup."""
    ee_seq = pred["ee_pos"]  # (B, K, 3)
    cube_seq = pred["cube_pos"]  # (B, K, 3)
    q_seq = pred["q"]  # (B, K, 5)
    K = ee_seq.shape[1]

    # Temporal weights emphasizing later steps of the K-step rollout (progress toward goal)
    t_weights = torch.linspace(0.5, 1.5, K, device=ee_seq.device, dtype=ee_seq.dtype).view(1, K)

    # Determine initial phase per sample (detached masks so gradients stay clean)
    with torch.no_grad():
        init_cube_cup_xy = torch.linalg.norm(cube_pos0[:, :2] - target_pos[:, :2], dim=-1)
        init_cube_z_rel = cube_pos0[:, 2] - target_pos[:, 2]
        is_done = (init_cube_cup_xy < 0.008) & (init_cube_z_rel < 0.0145)
        is_lifted = (cube_pos0[:, 2] > FLOOR_Z + 0.016) & (~is_done)
        is_approach = (~is_lifted) & (~is_done)

    mask_approach = is_approach.float().unsqueeze(1)  # (B, 1)
    mask_lifted = is_lifted.float().unsqueeze(1)  # (B, 1)

    target_xy = target_pos[:, :2].unsqueeze(1)  # (B, 1, 2)
    target_z = target_pos[:, 2].unsqueeze(1)  # (B, 1)
    cube0_xy = cube_pos0[:, :2].unsqueeze(1)  # (B, 1, 2)
    cube0_z = cube_pos0[:, 2].unsqueeze(1)  # (B, 1)

    # --- Phase 1: Approach & precise grasp alignment to 8mm red cylinder ---
    ee_to_cube_xy = torch.sqrt(((ee_seq[..., :2] - cube_seq[..., :2]) ** 2).sum(dim=-1) + 1e-8)
    ee_to_cube_z = torch.abs(ee_seq[..., 2] - (cube_seq[..., 2] + 0.002))
    # Also anchor against initial cube position so world model can't "cheat" by drifting cube toward ee
    ee_to_cube0_xy = torch.sqrt(((ee_seq[..., :2] - cube0_xy) ** 2).sum(dim=-1) + 1e-8)
    ee_to_cube0_z = torch.abs(ee_seq[..., 2] - (cube0_z + 0.002))

    # Gripper coordination: open when far (>18mm), close gently onto 8mm cylinder (~0.0065m) when aligned (<11mm)
    grip_seq = q_seq[..., 4]
    far_gate = torch.sigmoid((ee_to_cube0_xy.detach() - 0.018) * 180.0)
    near_gate = torch.sigmoid((0.011 - ee_to_cube0_xy.detach()) * 250.0) * torch.sigmoid(
        (0.014 - ee_to_cube0_z.detach()) * 200.0
    )
    grip_open_loss = far_gate * F.relu(0.0095 - grip_seq) * 40.0
    grip_close_loss = near_gate * torch.abs(grip_seq - 0.0065) * 40.0

    # Mild lift reward when cube begins rising
    lift_progress = F.relu((FLOOR_Z + 0.032) - cube_seq[..., 2]) * 10.0

    approach_step_loss = (
        18.0 * ee_to_cube0_xy
        + 10.0 * ee_to_cube0_z
        + 8.0 * ee_to_cube_xy
        + 4.0 * ee_to_cube_z
        + 0.4 * lift_progress
        + 0.3 * (grip_open_loss + grip_close_loss)
    )
    loss_approach = (mask_approach * t_weights * approach_step_loss).sum() / (
        mask_approach.sum() * K + 1e-6
    )

    # --- Phase 2: Transport over 12mm cup wall & 2.5mm-precision drop into green cup ---
    cube_to_cup_xy = torch.sqrt(((cube_seq[..., :2] - target_xy) ** 2).sum(dim=-1) + 1e-8)
    ee_to_cup_xy = torch.sqrt(((ee_seq[..., :2] - target_xy) ** 2).sum(dim=-1) + 1e-8)

    # Cup rim is at target_z + 0.012; cylinder half-height is 0.00734 -> clear wall at z >= target_z + 0.023
    outside_cup_gate = torch.sigmoid((cube_to_cup_xy.detach() - 0.008) * 250.0)
    wall_clear_loss = outside_cup_gate * (F.relu((target_z + 0.023) - cube_seq[..., 2]) * 100.0) ** 2

    # When horizontally aligned within 5mm of cup center, descend into cup and open gripper
    over_cup_gate = torch.sigmoid((0.0055 - cube_to_cup_xy.detach()) * 300.0)
    descend_loss = over_cup_gate * torch.abs(cube_seq[..., 2] - (target_z + 0.010)) * 20.0
    release_loss = over_cup_gate * F.relu(0.0105 - grip_seq) * 35.0

    place_step_loss = (
        28.0 * cube_to_cup_xy
        + 14.0 * ee_to_cup_xy
        + 0.25 * wall_clear_loss
        + 0.5 * descend_loss
        + 0.25 * release_loss
    )
    loss_place = (mask_lifted * t_weights * place_step_loss).sum() / (mask_lifted.sum() * K + 1e-6)

    task_loss = loss_approach + loss_place

    # --- Global safety: prevent slamming ee_center into table floor ---
    floor_pen = (F.relu((FLOOR_Z + 0.006) - ee_seq[..., 2]) * 100.0) ** 2
    safety_loss = floor_pen.mean()

    # --- Smoothness on predicted K-step raw actions ---
    act_scale = torch.tensor([1.0, 1.0, 1.0, 1.0, 40.0], device=actions_raw.device, dtype=actions_raw.dtype)
    a_scaled = actions_raw * act_scale
    da1 = a_scaled[:, 1:] - a_scaled[:, :-1]
    smooth_loss = (da1 * da1).mean()
    if K >= 3:
        da2 = da1[:, 1:] - da1[:, :-1]
        smooth_loss = smooth_loss + 0.5 * (da2 * da2).mean()

    # --- Epistemic uncertainty penalty (prevents gradient exploitation of WM blind spots) ---
    unc_loss = (pred["cube_var"].mean() * 1e4) + (pred["q_var"].mean() * 10.0)

    total = (
        w_task * task_loss
        + w_safety * safety_loss
        + w_smooth * smooth_loss
        + w_unc * unc_loss
    )
    metrics = {
        "task": float(task_loss.item()),
        "approach": float(loss_approach.item()),
        "place": float(loss_place.item()),
        "safety": float(safety_loss.item()),
        "smooth": float(smooth_loss.item()),
        "unc": float(unc_loss.item()),
        "frac_lifted": float(is_lifted.float().mean().item()),
    }
    return total, metrics


def forward_act_deterministic(policy: ACTPolicy, batch_norm: dict[str, Tensor]) -> Tensor:
    """Forward ACT along its deterministic z=0 inference branch WITH gradients enabled."""
    # Ensure eval mode so ACT uses z=0 (no VAE encoder) and disables dropout,
    # while keeping autograd active for trainable parameters.
    policy.eval()
    actions_hat, _ = policy.model(batch_norm)
    return actions_hat  # (B, chunk_size, 5) in normalized space


def save_finetuned_policy(policy: ACTPolicy, base_policy_path: Path, output_dir: Path, meta: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(output_dir))
    # Copy preprocessor & postprocessor configs + normalizer stats so checkpoint is drop-in compatible
    for pattern in ("policy_preprocessor*", "policy_postprocessor*", "train_config.json"):
        for src in base_policy_path.glob(pattern):
            dst = output_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
    (output_dir / "wm_finetune_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def finetune_act_with_wm(
    base_policy_path: str | Path,
    wm_path: str | Path,
    rollout_dir: str | Path,
    output_dir: str | Path,
    steps: int = 800,
    batch_size: int = 128,
    rollout_horizon: int = 16,
    lr: float = 1e-5,
    w_anchor: float = 4.0,
    w_task: float = 0.25,
    w_safety: float = 1.0,
    w_smooth: float = 0.25,
    w_unc: float = 0.5,
    decoder_only: bool = False,
    stride: int = 2,
    device: str = "cuda",
    seed: int = 42,
) -> Path:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(seed)
    np.random.seed(seed)

    base_policy_path = Path(base_policy_path)
    output_dir = Path(output_dir)

    # 1. Load trainable ACT policy + frozen anchor copy
    policy = ACTPolicy.from_pretrained(str(base_policy_path)).to(dev)
    anchor_policy = copy.deepcopy(policy).to(dev)
    anchor_policy.eval()
    for p in anchor_policy.parameters():
        p.requires_grad_(False)

    # Freeze visual backbone & VAE encoder; fine-tune Transformer decoder (+ optionally encoder) & action head
    trainable_params = []
    frozen_count = 0
    trainable_count = 0
    for name, p in policy.named_parameters():
        is_backbone = name.startswith("model.backbone")
        is_vae = name.startswith("model.vae_encoder")
        is_decoder_part = (
            name.startswith("model.decoder")
            or name.startswith("model.action_head")
            or name.startswith("model.decoder_pos_embed")
        )
        if is_backbone or is_vae or (decoder_only and not is_decoder_part):
            p.requires_grad_(False)
            frozen_count += p.numel()
        else:
            p.requires_grad_(True)
            trainable_params.append(p)
            trainable_count += p.numel()

    print(
        f"[FT ACT+WM] Loaded ACT base from {base_policy_path}\n"
        f"            trainable params: {trainable_count:,} | frozen params: {frozen_count:,} | "
        f"decoder_only={decoder_only}"
    )

    # 2. Load frozen Plan A+ Residual World Model Ensemble & normalizer stats
    wm = ResidualWorldModelEnsemble.load(wm_path, device=dev)
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    norm_stats = DifferentiableNormStats(base_policy_path, device=dev)

    # 3. Dataset & DataLoader
    ds = RolloutStateImageDataset(rollout_dir, stride=stride)
    eff_bs = min(batch_size, max(1, len(ds)))
    dl_workers = 4 if dev.type == "cuda" else 0
    loader = DataLoader(
        ds,
        batch_size=eff_bs,
        shuffle=True,
        drop_last=len(ds) >= eff_bs,
        num_workers=dl_workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(dl_workers > 0),
    )
    print(
        f"[FT ACT+WM] Rollout dataset: {len(ds)} frames, bs={eff_bs}, bf16={use_bf16}, "
        f"K={rollout_horizon}, steps={steps}, lr={lr}"
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

    t0 = time.perf_counter()
    step = 0
    data_iter = iter(loader)
    running: dict[str, list[float]] = {
        "total": [],
        "anchor": [],
        "task": [],
        "safety": [],
        "smooth": [],
        "unc": [],
    }

    while step < steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        wrist = batch["wrist"].to(dev, non_blocking=True)
        front = batch["front"].to(dev, non_blocking=True)
        q0 = batch["q0"].to(dev, non_blocking=True)
        prev_q0 = batch["prev_q0"].to(dev, non_blocking=True)
        cube_pos0 = batch["cube_pos0"].to(dev, non_blocking=True)
        prev_cube_pos0 = batch["prev_cube_pos0"].to(dev, non_blocking=True)
        target_pos = batch["target_pos"].to(dev, non_blocking=True)

        batch_norm = norm_stats.normalize_obs(q0, wrist, front)

        # Anchor prediction (frozen original ACT) & trainable ACT forward in bf16 on Ada/Ampere GPUs
        if use_bf16:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a_anchor_norm = forward_act_deterministic(anchor_policy, batch_norm).float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a_pred_norm = forward_act_deterministic(policy, batch_norm).float()
        else:
            with torch.no_grad():
                a_anchor_norm = forward_act_deterministic(anchor_policy, batch_norm)
            a_pred_norm = forward_act_deterministic(policy, batch_norm)

        # Keep physical rollout & loss in float32 for millimeter-level precision
        a_pred_raw = norm_stats.unnormalize_action(a_pred_norm)

        # Short-horizon BPTT rollout through frozen Plan A+ ensemble world model
        K = min(rollout_horizon, a_pred_raw.shape[1])
        pred = wm.rollout(q0, prev_q0, cube_pos0, prev_cube_pos0, target_pos, a_pred_raw[:, :K])

        wm_loss, wm_metrics = compute_pick_in_cup_loss(
            pred=pred,
            actions_raw=a_pred_raw[:, :K],
            cube_pos0=cube_pos0,
            target_pos=target_pos,
            w_task=w_task,
            w_safety=w_safety,
            w_smooth=w_smooth,
            w_unc=w_unc,
        )

        # Trust-Region anchor loss across full chunk (prevents catastrophic forgetting & OOD drift)
        anchor_loss = F.smooth_l1_loss(a_pred_norm, a_anchor_norm, beta=0.1)

        total_loss = w_anchor * anchor_loss + wm_loss

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()

        step += 1
        running["total"].append(float(total_loss.item()))
        running["anchor"].append(float(anchor_loss.item()))
        running["task"].append(wm_metrics["task"])
        running["safety"].append(wm_metrics["safety"])
        running["smooth"].append(wm_metrics["smooth"])
        running["unc"].append(wm_metrics["unc"])

        if step % 50 == 0 or step == steps:
            print(
                f"[FT ACT+WM] step {step:4d}/{steps} | total={np.mean(running['total']):.4f} | "
                f"anchor={np.mean(running['anchor']):.4f} | task={np.mean(running['task']):.4f} | "
                f"safe={np.mean(running['safety']):.4f} | unc={np.mean(running['unc']):.4f} | "
                f"{time.perf_counter() - t0:.1f}s"
            )
            for k in running:
                running[k].clear()

    meta = {
        "base_policy_path": str(base_policy_path),
        "wm_path": str(wm_path),
        "rollout_dir": str(rollout_dir),
        "steps": steps,
        "batch_size": batch_size,
        "rollout_horizon": rollout_horizon,
        "lr": lr,
        "w_anchor": w_anchor,
        "w_task": w_task,
        "w_safety": w_safety,
        "w_smooth": w_smooth,
        "w_unc": w_unc,
        "decoder_only": decoder_only,
    }
    save_finetuned_policy(policy, base_policy_path, output_dir, meta)
    print(f"[FT ACT+WM] Saved fine-tuned ACT+PlanA+ checkpoint to {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ACT in Plan A+ Differentiable Residual World Model")
    parser.add_argument(
        "--base_policy_path",
        type=str,
        default="outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model",
    )
    parser.add_argument("--wm_path", type=str, default="outputs/world_model/wm_ensemble.pt")
    parser.add_argument("--rollout_dir", type=str, default="outputs/world_model/rollout_data")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/train/act_PotatoArm_Seed_pick_wm_ft/pretrained_model",
    )
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--rollout_horizon", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--w_anchor", type=float, default=4.0)
    parser.add_argument("--w_task", type=float, default=0.25)
    parser.add_argument("--w_safety", type=float, default=1.0)
    parser.add_argument("--w_smooth", type=float, default=0.25)
    parser.add_argument("--w_unc", type=float, default=0.5)
    parser.add_argument("--decoder_only", action="store_true")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    finetune_act_with_wm(
        base_policy_path=args.base_policy_path,
        wm_path=args.wm_path,
        rollout_dir=args.rollout_dir,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        rollout_horizon=args.rollout_horizon,
        lr=args.lr,
        w_anchor=args.w_anchor,
        w_task=args.w_task,
        w_safety=args.w_safety,
        w_smooth=args.w_smooth,
        w_unc=args.w_unc,
        decoder_only=args.decoder_only,
        stride=args.stride,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
