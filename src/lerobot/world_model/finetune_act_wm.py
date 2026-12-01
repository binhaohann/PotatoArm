"""Fine-tune a pretrained ACT policy inside the Plan A+ v2 Differentiable Residual World Model.

Core design (with P0 + P1 fixes):
1. Loads the pretrained ACT base checkpoint and its exact MEAN_STD normalizer stats onto GPU
   so normalization/unnormalization stays 100% differentiable.
2. Keeps ACT in deterministic inference mode (`z = 0`, dropout off) with autograd enabled,
   freezing the ResNet visual backbone and VAE encoder while fine-tuning the Transformer
   encoder/decoder & action head (or decoder-only with `--decoder_only`).
3. Accumulates rollout datasets across Dyna rounds (`--rollout_dir dir1 dir2 ...`), filtering out
   high-noise `probe_act` episodes, out-of-workspace cylinder frames, and stagnant timeout tails.
4. Rolls out the first `K` steps (clamped to `wm.config.trained_horizon`, default K=20) through
   the frozen Plan A+ v2 ResidualWorldModelEnsemble (smoothed ctrl + contact-aware joint residual
   + exact DiffFK with wrist rotation + cylinder position & axis contact MLP + inward-grad STE).
5. Optimizes a pessimistic per-member pick-and-place-in-cup loss (`(1-p)*mean + p*max` across
   ensemble members per sample) with bounded phase normalization (no rare-phase gradient spikes),
   non-diluted trust-region anchoring to the ORIGINAL expert ACT on steps `:K`, and mixed expert
   BC loss on the original demonstration dataset.
6. Selects and exports the best checkpoint by real MuJoCo validation evaluation (`--eval_every`)
   so fine-tuning never silently regresses below the base policy.

Usage:
    python -m lerobot.world_model.finetune_act_wm \
        --base_policy_path outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model \
        --wm_path outputs/world_model/wm_ensemble.pt \
        --rollout_dir outputs/world_model/round_1_rollouts \
        --output_dir outputs/train/act_PotatoArm_Seed_pick_wm_ft/pretrained_model \
        --steps 800
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import copy
import json
import os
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
from lerobot.robots.PotatoArm_Seed.PotatoArm_Seed import SHOULDER_XY
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

from .diff_fk import DEFAULT_XML_PATH
from .dynamics_model import (
    CUBE_HALF_HEIGHT,
    FLOOR_Z,
    ResidualWorldModelEnsemble,
    collect_episode_files,
    quat_wxyz_to_z_axis_np,
    reconstruct_smoothed_ctrl_np,
)
from .eval_pick import evaluate_policy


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
    """Loads filtered rollout frames `(images, q0, prev_q0, cube0, prev_cube0, axis0, ctrl0, target_pos)`."""

    def __init__(
        self,
        rollout_dir: str | Path | Sequence[str | Path],
        stride: int = 2,
        max_episodes: int | None = None,
        exclude_modes: tuple[str, ...] = ("probe_act",),
        max_stagnant_tail: int = 40,
    ):
        ep_files = collect_episode_files(rollout_dir)
        if max_episodes is not None:
            ep_files = ep_files[:max_episodes]
        if not ep_files:
            raise FileNotFoundError(f"No ep_*.npz files found in {rollout_dir}")

        self.episodes: list[dict[str, np.ndarray]] = []
        self.samples: list[tuple[int, int]] = []
        self.n_total_files = len(ep_files)
        self.n_skipped_mode = 0
        self.n_trimmed_tail = 0
        self.n_skipped_oob = 0

        self._load_files(
            ep_files,
            stride=stride,
            exclude_modes=exclude_modes,
            max_stagnant_tail=max_stagnant_tail,
        )

        # Safety fallback if strict filtering dropped every frame (e.g., tiny synthetic tests)
        if not self.samples:
            print(
                "[FT ACT+WM] WARNING: rollout filtering left 0 frames; falling back to unfiltered frames."
            )
            self.episodes.clear()
            self.samples.clear()
            self._load_files(ep_files, stride=stride, exclude_modes=(), max_stagnant_tail=None)

    def _load_files(
        self,
        ep_files: list[Path],
        stride: int,
        exclude_modes: tuple[str, ...],
        max_stagnant_tail: int | None,
    ) -> None:
        shoulder_xy = np.asarray(SHOULDER_XY, dtype=np.float32)

        for path in ep_files:
            with np.load(path) as d:
                mode = str(d["mode"].item()) if "mode" in d else "unknown"
                if exclude_modes and mode in exclude_modes:
                    self.n_skipped_mode += 1
                    continue

                T = len(d["action"])
                if T < 4:
                    continue

                q = d["q"].astype(np.float32)  # (T+1, 5)
                action = d["action"].astype(np.float32)  # (T, 5)
                cube_pos = d["cube_pos"].astype(np.float32)  # (T+1, 3)
                target_pos = d["target_pos"].astype(np.float32)  # (3,)
                success = bool(d["success"].item()) if "success" in d else False
                if "cube_quat" in d:
                    cube_axis = quat_wxyz_to_z_axis_np(d["cube_quat"])
                else:
                    cube_axis = np.zeros_like(cube_pos, dtype=np.float32)
                    cube_axis[..., 2] = 1.0
                if "smoothed_ctrl" in d:
                    smoothed_ctrl = d["smoothed_ctrl"].astype(np.float32)
                else:
                    smoothed_ctrl = reconstruct_smoothed_ctrl_np(q[0], action)
                wrist_rgb = d["wrist_rgb"]  # (T, H, W, 3) uint8
                front_rgb = d["front_rgb"]  # (T, H, W, 3) uint8

            # Trim endless stagnant timeout tails on unsuccessful episodes
            t_end = T - 1
            if (not success) and (max_stagnant_tail is not None) and (T > max_stagnant_tail + 4):
                dq = np.linalg.norm(q[1 : T + 1, :4] - q[:T, :4], axis=-1)
                dg = np.abs(q[1 : T + 1, 4] - q[:T, 4])
                dc = np.linalg.norm(cube_pos[1 : T + 1] - cube_pos[:T], axis=-1)
                active = (dq > 1.5e-3) | (dg > 2e-4) | (dc > 5e-4)
                active_idx = np.flatnonzero(active)
                if len(active_idx) > 0:
                    last_active = int(active_idx[-1])
                    trimmed = min(t_end, last_active + max_stagnant_tail)
                    self.n_trimmed_tail += max(0, t_end - trimmed)
                    t_end = max(2, trimmed)

            ep = {
                "q": q,
                "cube_pos": cube_pos,
                "cube_axis": cube_axis,
                "smoothed_ctrl": smoothed_ctrl,
                "target_pos": target_pos,
                "wrist_rgb": wrist_rgb,
                "front_rgb": front_rgb,
            }
            ep_idx = len(self.episodes)
            self.episodes.append(ep)

            for t in range(1, t_end, max(1, stride)):
                # Skip frames where cylinder fell off table or flew far outside reachable workspace
                if exclude_modes:
                    c_xy_r = float(np.linalg.norm(cube_pos[t, :2] - shoulder_xy))
                    if cube_pos[t, 2] < FLOOR_Z - 0.02 or c_xy_r > 0.16:
                        self.n_skipped_oob += 1
                        continue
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
            "cube_axis0": torch.from_numpy(ep["cube_axis"][t]),
            "prev_cube_axis0": torch.from_numpy(ep["cube_axis"][t - 1]),
            "smoothed_ctrl0": torch.from_numpy(ep["smoothed_ctrl"][t]),
            "target_pos": torch.from_numpy(ep["target_pos"]),
        }


# --- Task geometry (meters), measured from assets/PotatoArm_Seed/scene.xml + expert demos ---
GRIP_OPEN_CMD = 0.0127  # expert "open" command
GRIP_HOLD_Q = 0.0069  # finger state when squeezing the 16mm cylinder (expert demos: p5-p95 6.8-7.0mm)
CUP_RIM_H = 0.012  # cup wall height above target_pos z
CUP_TOL_XY = 0.0025  # inner radius 10.5mm - cylinder radius 8mm
FINGER_BELOW_EE = 0.0045  # finger tips reach up to ~4mm below ee_center
FINGER_REACH_XY = 0.024  # fingers extend ~23mm horizontally from ee_center
CUP_OUTER_R = 0.0135
# Expert releases with ee_center 17-31mm (median ~24mm) above the cup base -> never lowers fingers into cup.
EE_RELEASE_Z = 0.024
EE_MIN_Z_NEAR_CUP = CUP_RIM_H + FINGER_BELOW_EE + 0.003  # fingers >= 3mm above rim
CUBE_MIN_Z_NEAR_CUP = CUP_RIM_H + CUBE_HALF_HEIGHT + 0.003  # cylinder bottom >= 3mm above rim


def _per_sample_member_losses(
    ee_seq: Tensor,
    cube_seq: Tensor,
    q_seq: Tensor,
    actions_raw: Tensor,
    cube_pos0: Tensor,
    target_pos: Tensor,
    t_weights: Tensor,
    cube_axis_seq: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute per-sample `(approach_loss, place_loss, safety_loss)` of shape `(B,)` for 1 WM member."""
    K = ee_seq.shape[1]
    grip_cmd = actions_raw[..., 4]  # (B, K)
    target_xy = target_pos[:, :2].unsqueeze(1)
    target_z = target_pos[:, 2].unsqueeze(1)
    cube0_xy = cube_pos0[:, :2].unsqueeze(1)
    cube0_z = cube_pos0[:, 2].unsqueeze(1)

    # ---------------- Phase 1: reach -> close -> lift ----------------
    ee_to_cube0_xy = torch.sqrt(((ee_seq[..., :2] - cube0_xy) ** 2).sum(-1) + 1e-8)
    ee_to_cube_xy = torch.sqrt(((ee_seq[..., :2] - cube_seq[..., :2]) ** 2).sum(-1) + 1e-8)
    grasp_z = cube0_z + 0.002
    ee_to_grasp_z = torch.abs(ee_seq[..., 2] - grasp_z)

    with torch.no_grad():
        near = torch.sigmoid((0.006 - ee_to_cube0_xy) * 800.0) * torch.sigmoid((0.007 - ee_to_grasp_z) * 800.0)
        far = torch.sigmoid((ee_to_cube0_xy - 0.015) * 400.0)
        # Per-step "fingers closed on cylinder" gate inside the rollout
        closed_on_cyl = torch.sigmoid((0.0095 - q_seq[..., 4]) * 2000.0) * torch.sigmoid(
            (0.012 - ee_to_cube_xy) * 600.0
        )
        reach_w = 1.0 - closed_on_cyl

    reach_loss = 18.0 * ee_to_cube0_xy + reach_w * (10.0 * ee_to_grasp_z) + 6.0 * ee_to_cube_xy
    # Command fully closed (0.0) when aligned/holding, fully open while far away.
    close_cmd_loss = torch.maximum(near, closed_on_cyl) * (F.relu(grip_cmd) / GRIP_OPEN_CMD)
    open_cmd_loss = far * F.relu(0.0115 - grip_cmd) / GRIP_OPEN_CMD
    lift_loss = closed_on_cyl * F.relu((target_z + CUBE_MIN_Z_NEAR_CUP + 0.004) - cube_seq[..., 2]) * 40.0
    approach_step = reach_loss + 1.5 * close_cmd_loss + 1.0 * open_cmd_loss + lift_loss
    app_per_sample = (t_weights * approach_step).sum(dim=1) / K

    # ---------------- Phase 2: carry above rim -> align -> release from above ----------------
    cube_to_cup_xy = torch.sqrt(((cube_seq[..., :2] - target_xy) ** 2).sum(-1) + 1e-8)
    ee_to_cup_xy = torch.sqrt(((ee_seq[..., :2] - target_xy) ** 2).sum(-1) + 1e-8)

    with torch.no_grad():
        near_cup = torch.sigmoid(((FINGER_REACH_XY + CUP_OUTER_R + 0.005) - ee_to_cup_xy) * 300.0)
        aligned = torch.sigmoid((CUP_TOL_XY * 0.8 - cube_to_cup_xy) * 2500.0)
        high_enough = torch.sigmoid((cube_seq[..., 2] - (target_z + CUBE_MIN_Z_NEAR_CUP - 0.001)) * 1500.0)
        release_gate = aligned * high_enough

    cube_clear = F.relu((target_z + CUBE_MIN_Z_NEAR_CUP) - cube_seq[..., 2]) * 100.0
    ee_clear = F.relu((target_z + EE_MIN_Z_NEAR_CUP) - ee_seq[..., 2]) * 100.0
    wall_clear_loss = near_cup * (cube_clear**2 + ee_clear**2)
    carry_loss = 20.0 * (
        F.relu((target_z + CUBE_MIN_Z_NEAR_CUP + 0.002) - cube_seq[..., 2])
        + F.relu((target_z + EE_MIN_Z_NEAR_CUP + 0.002) - ee_seq[..., 2])
    )
    height_loss = near_cup * torch.abs(ee_seq[..., 2] - (target_z + EE_RELEASE_Z)) * 15.0
    keep_closed_loss = (1.0 - release_gate) * (F.relu(grip_cmd) / GRIP_OPEN_CMD)
    release_loss = release_gate * F.relu(0.0115 - grip_cmd) / GRIP_OPEN_CMD

    tilt_loss = 0.0
    if cube_axis_seq is not None:
        # Encourage keeping cylinder upright (|z_axis| >= 0.85 -> tilt <= ~32 deg)
        tilt_loss = F.relu(0.85 - cube_axis_seq[..., 2].abs()) * 6.0

    place_step = (
        30.0 * cube_to_cup_xy
        + 10.0 * ee_to_cup_xy
        + 0.5 * wall_clear_loss
        + carry_loss
        + height_loss
        + 1.0 * keep_closed_loss
        + 2.0 * release_loss
        + tilt_loss
    )
    place_per_sample = (t_weights * place_step).sum(dim=1) / K

    # ---------------- Global safety ----------------
    floor_pen = (F.relu((FLOOR_Z + 0.006) - ee_seq[..., 2]) * 100.0) ** 2
    safety_per_sample = floor_pen.mean(dim=1)

    return app_per_sample, place_per_sample, safety_per_sample


def compute_pick_in_cup_loss(
    pred: dict[str, Tensor],
    actions_raw: Tensor,
    q0: Tensor,
    ee_pos0: Tensor,
    cube_pos0: Tensor,
    target_pos: Tensor,
    w_task: float = 1.0,
    w_safety: float = 1.0,
    w_smooth: float = 0.2,
    w_unc: float = 0.5,
    pessimism: float = 0.5,
) -> tuple[Tensor, dict[str, float]]:
    """Pessimistic ensemble task + safety + smoothness + uncertainty loss for PotatoArm_Seed.

    Key design points:
    - Evaluates task & safety loss per ensemble member and aggregates pessimistically per sample
      (`(1 - p) * mean + p * max`) to prevent exploiting optimistic single members.
    - Clamps phase-normalization denominators with a floor (`min_phase_count`) so rare transport
      samples in a batch cannot cause 40x gradient spikes.
    - Gripper objectives act directly on `actions_raw[..., 4]` with `F.relu(grip_cmd)`.
    """
    ee_mean = pred["ee_pos"]  # (B, K, 3)
    B, K = ee_mean.shape[:2]
    dt, dv = ee_mean.dtype, ee_mean.device
    t_weights = torch.linspace(0.5, 1.5, K, device=dv, dtype=dt).view(1, K)

    # ---------------- Episode-level phase (from real initial state, detached) ----------------
    with torch.no_grad():
        cube_cup_xy0 = torch.linalg.norm(cube_pos0[:, :2] - target_pos[:, :2], dim=-1)
        ee_cube_xy0 = torch.linalg.norm(ee_pos0[:, :2] - cube_pos0[:, :2], dim=-1)
        ee_cube_z0 = (ee_pos0[:, 2] - cube_pos0[:, 2]).abs()
        holding0 = (ee_cube_xy0 < 0.012) & (ee_cube_z0 < 0.012) & (q0[:, 4] > 0.0045) & (q0[:, 4] < 0.0095)
        lifted0 = cube_pos0[:, 2] > FLOOR_Z + CUBE_HALF_HEIGHT + 0.006
        is_done = (cube_cup_xy0 < 0.0075) & (~holding0)
        is_transport = (holding0 | (lifted0 & (q0[:, 4] < 0.0095))) & (~is_done)
        is_approach = (~is_transport) & (~is_done)
    m_app = is_approach.to(dt)  # (B,)
    m_tr = is_transport.to(dt)  # (B,)

    # ---------------- Per-member rollout losses + pessimistic aggregation (#16) ----------------
    if "all_ee_pos" in pred:
        all_ee = pred["all_ee_pos"]  # (E, B, K, 3)
        all_cube = pred["all_cube_pos"]
        all_q = pred["all_q"]
        all_axis = pred.get("all_cube_axis", None)
    else:
        all_ee = pred["ee_pos"].unsqueeze(0)
        all_cube = pred["cube_pos"].unsqueeze(0)
        all_q = pred["q"].unsqueeze(0)
        all_axis = pred["cube_axis"].unsqueeze(0) if "cube_axis" in pred else None

    E = all_ee.shape[0]
    app_list, plc_list, saf_list = [], [], []
    for e in range(E):
        a_e, p_e, s_e = _per_sample_member_losses(
            ee_seq=all_ee[e],
            cube_seq=all_cube[e],
            q_seq=all_q[e],
            actions_raw=actions_raw,
            cube_pos0=cube_pos0,
            target_pos=target_pos,
            t_weights=t_weights,
            cube_axis_seq=all_axis[e] if all_axis is not None else None,
        )
        app_list.append(a_e)
        plc_list.append(p_e)
        saf_list.append(s_e)

    app_stack = torch.stack(app_list, dim=0)  # (E, B)
    plc_stack = torch.stack(plc_list, dim=0)
    saf_stack = torch.stack(saf_list, dim=0)

    p_coef = float(np.clip(pessimism, 0.0, 1.0))
    if E > 1 and p_coef > 0.0:
        app_pess = (1.0 - p_coef) * app_stack.mean(dim=0) + p_coef * app_stack.max(dim=0).values
        plc_pess = (1.0 - p_coef) * plc_stack.mean(dim=0) + p_coef * plc_stack.max(dim=0).values
        saf_pess = (1.0 - p_coef) * saf_stack.mean(dim=0) + p_coef * saf_stack.max(dim=0).values
    else:
        app_pess = app_stack.mean(dim=0)
        plc_pess = plc_stack.mean(dim=0)
        saf_pess = saf_stack.mean(dim=0)

    # ---------------- Bounded phase normalization (#21: prevents rare-phase gradient spikes) ----------------
    min_phase_count = max(1.0, min(16.0, 0.15 * B))
    denom_app = torch.clamp(m_app.sum(), min=min_phase_count)
    denom_tr = torch.clamp(m_tr.sum(), min=min_phase_count)
    loss_approach = (m_app * app_pess).sum() / denom_app
    loss_place = (m_tr * plc_pess).sum() / denom_tr
    task_loss = loss_approach + loss_place
    safety_loss = saf_pess.mean()

    # ---------------- Smoothness (1st/2nd order on raw K-step actions) ----------------
    act_scale = torch.tensor([1.0, 1.0, 1.0, 1.0, 40.0], device=dv, dtype=actions_raw.dtype)
    a_scaled = actions_raw * act_scale
    da1 = a_scaled[:, 1:] - a_scaled[:, :-1]
    smooth_loss = (da1 * da1).mean()
    if K >= 3:
        da2 = da1[:, 1:] - da1[:, :-1]
        smooth_loss = smooth_loss + 0.5 * (da2 * da2).mean()

    # ---------------- Epistemic uncertainty penalty ----------------
    unc_loss = (pred["cube_var"].mean() * 1e4) + (pred["q_var"].mean() * 10.0)
    if "cube_axis_var" in pred:
        unc_loss = unc_loss + pred["cube_axis_var"].mean() * 10.0

    total = w_task * task_loss + w_safety * safety_loss + w_smooth * smooth_loss + w_unc * unc_loss
    metrics = {
        "task": float(task_loss.item()),
        "approach": float(loss_approach.item()),
        "place": float(loss_place.item()),
        "safety": float(safety_loss.item()),
        "smooth": float(smooth_loss.item()),
        "unc": float(unc_loss.item()),
        "frac_transport": float(is_transport.float().mean().item()),
        "frac_done": float(is_done.float().mean().item()),
    }
    return total, metrics


def forward_act_deterministic(policy: ACTPolicy, batch_norm: dict[str, Tensor]) -> Tensor:
    """Forward ACT along its deterministic z=0 inference branch WITH gradients enabled."""
    policy.eval()
    actions_hat, _ = policy.model(batch_norm)
    return actions_hat  # (B, chunk_size, 5) in normalized space


def save_finetuned_policy(policy: ACTPolicy, base_policy_path: Path, output_dir: Path, meta: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(str(output_dir))
    for pattern in ("policy_preprocessor*", "policy_postprocessor*", "train_config.json"):
        for src in base_policy_path.glob(pattern):
            dst = output_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
    (output_dir / "wm_finetune_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _selection_score(res: dict) -> float:
    """Composite validation score prioritizing Cup% while penalizing cup-wall hits & jitter."""
    return (
        float(res["success_rate"])
        + 0.15 * float(res["grasp_rate"])
        - 0.10 * float(res.get("mean_cup_hits", 0.0))
        - 5.0 * float(res.get("mean_arm_jerk", 0.0))
        - 0.05 * float(res.get("mean_table_hits", 0.0))
    )


def _compact_eval_summary(res: dict) -> dict:
    return {
        k: v
        for k, v in res.items()
        if k not in ("grasped_per_ep", "success_per_ep")
    }


def _resolve_expert_root(expert_dataset_root: str | Path | None) -> Path | None:
    if not expert_dataset_root:
        return None
    p = Path(expert_dataset_root)
    if p.exists():
        return p
    alt = Path(__file__).resolve().parents[3] / p
    if alt.exists():
        return alt
    return None


def _build_expert_bc_loader(
    expert_root: Path,
    expert_repo_id: str,
    chunk_size: int,
    batch_size: int,
    dev: torch.device,
) -> DataLoader:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id=expert_repo_id, root=str(expert_root))
    fps = float(meta.fps)
    ds = LeRobotDataset(
        repo_id=expert_repo_id,
        root=str(expert_root),
        delta_timestamps={"action": [i / fps for i in range(chunk_size)]},
        video_backend="pyav",
    )
    eff_bs = min(batch_size, max(1, len(ds)))
    bc_workers = 0 if dev.type != "cuda" else (2 if os.name == "nt" else 4)
    return DataLoader(
        ds,
        batch_size=eff_bs,
        shuffle=True,
        drop_last=len(ds) >= eff_bs,
        num_workers=bc_workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(bc_workers > 0),
    )


def finetune_act_with_wm(
    base_policy_path: str | Path,
    wm_path: str | Path,
    rollout_dir: str | Path | Sequence[str | Path],
    output_dir: str | Path,
    steps: int = 800,
    batch_size: int = 128,
    rollout_horizon: int = 20,
    lr: float = 1e-5,
    w_anchor: float = 4.0,
    w_bc: float = 1.0,
    w_task: float = 0.25,
    w_safety: float = 1.0,
    w_smooth: float = 0.25,
    w_unc: float = 0.5,
    pessimism: float = 0.5,
    decoder_only: bool = False,
    stride: int = 2,
    device: str = "cuda",
    seed: int = 42,
    anchor_policy_path: str | Path | None = None,
    n_action_steps: int | None = 20,
    expert_dataset_root: str | Path | None = "datasets/PotatoArm_Seed_pick",
    expert_repo_id: str = "local/PotatoArm_Seed_pick",
    bc_batch_size: int = 32,
    exclude_probe: bool = True,
    max_stagnant_tail: int = 40,
    eval_every: int = 200,
    eval_episodes: int = 24,
    eval_seed: int = 5000,
    eval_max_steps: int = 1000,
    eval_num_workers: int = 2,
    xml_path: str = DEFAULT_XML_PATH,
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

    # 1. Load trainable ACT policy + frozen ORIGINAL expert ACT anchor
    policy = ACTPolicy.from_pretrained(str(base_policy_path)).to(dev)
    anchor_policy_path = Path(anchor_policy_path) if anchor_policy_path else base_policy_path
    if anchor_policy_path == base_policy_path:
        anchor_policy = copy.deepcopy(policy).to(dev)
    else:
        anchor_policy = ACTPolicy.from_pretrained(str(anchor_policy_path)).to(dev)
    print(f"[FT ACT+WM] Trust-region anchor: {anchor_policy_path}")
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

    # 2. Load frozen Plan A+ v2 Residual World Model Ensemble & normalizer stats
    wm = ResidualWorldModelEnsemble.load(wm_path, device=dev)
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    trained_h = getattr(wm.config, "trained_horizon", None)
    if trained_h is not None and rollout_horizon > trained_h:
        print(
            f"[FT ACT+WM] WARNING: rollout_horizon={rollout_horizon} exceeds WM trained_horizon={trained_h}; "
            f"clamping rollout_horizon to {trained_h} to avoid out-of-horizon gradient drift."
        )
        rollout_horizon = int(trained_h)

    exec_steps = n_action_steps if n_action_steps is not None else int(policy.config.n_action_steps)
    if exec_steps > rollout_horizon:
        print(
            f"[FT ACT+WM] WARNING: n_action_steps={exec_steps} > rollout_horizon={rollout_horizon}; "
            f"clamping executed steps to {rollout_horizon}."
        )
        exec_steps = rollout_horizon
    policy.config.n_action_steps = int(exec_steps)

    norm_stats = DifferentiableNormStats(base_policy_path, device=dev)

    # 3. Rollout Dataset & DataLoader (filtering probe_act / stuck tails / OOB frames)
    exclude_modes = ("probe_act",) if exclude_probe else ()
    ds = RolloutStateImageDataset(
        rollout_dir,
        stride=stride,
        exclude_modes=exclude_modes,
        max_stagnant_tail=max_stagnant_tail,
    )
    eff_bs = min(batch_size, max(1, len(ds)))
    # Avoid Windows spawn RAM duplication of in-memory RGB arrays
    dl_workers = 0 if (dev.type != "cuda" or os.name == "nt") else 4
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
        f"[FT ACT+WM] Rollout dataset: {len(ds)} frames from {len(ds.episodes)}/{ds.n_total_files} eps "
        f"(skipped_mode={ds.n_skipped_mode}, trimmed_tail={ds.n_trimmed_tail}, skipped_oob={ds.n_skipped_oob}) | "
        f"bs={eff_bs}, bf16={use_bf16}, K={rollout_horizon}, n_action_steps={exec_steps}, "
        f"pessimism={pessimism}, steps={steps}, lr={lr}"
    )

    # 4. Optional Expert BC DataLoader (#20: prevents catastrophic forgetting on expert distribution)
    bc_loader: DataLoader | None = None
    bc_iter = None
    resolved_expert = _resolve_expert_root(expert_dataset_root) if w_bc > 0.0 else None
    if w_bc > 0.0 and resolved_expert is not None:
        bc_loader = _build_expert_bc_loader(
            expert_root=resolved_expert,
            expert_repo_id=expert_repo_id,
            chunk_size=int(policy.config.chunk_size),
            batch_size=bc_batch_size,
            dev=dev,
        )
        bc_iter = iter(bc_loader)
        print(
            f"[FT ACT+WM] Expert BC regularization enabled: {resolved_expert} "
            f"({len(bc_loader.dataset)} frames, bs={bc_batch_size}, w_bc={w_bc})"
        )
    elif w_bc > 0.0:
        print(
            f"[FT ACT+WM] WARNING: expert_dataset_root={expert_dataset_root} not found; "
            f"proceeding without expert BC loss."
        )

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

    # 5. Real MuJoCo validation checkpoint selection (#22)
    staging_dir = output_dir.parent / "_eval_staging"
    eval_history: list[dict] = []
    best_state: dict[str, Tensor] | None = None
    best_step = 0
    best_score = float("-inf")
    best_eval: dict | None = None
    baseline_eval: dict | None = None

    def _run_val_eval(cur_step: int) -> None:
        nonlocal best_state, best_step, best_score, best_eval, baseline_eval
        save_finetuned_policy(policy, base_policy_path, staging_dir, {"eval_step": cur_step})
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        res = evaluate_policy(
            policy_path=staging_dir,
            num_episodes=eval_episodes,
            max_steps=eval_max_steps,
            xml_path=xml_path,
            show_viewer=False,
            device=device,
            seed=eval_seed,
            n_action_steps_override=exec_steps,
            num_workers=eval_num_workers,
        )
        score = _selection_score(res)
        entry = {"step": cur_step, "score": score, **_compact_eval_summary(res)}
        eval_history.append(entry)
        if cur_step == 0:
            baseline_eval = entry
        improved = score > best_score
        if improved:
            best_score = score
            best_step = cur_step
            best_eval = entry
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        tag = " *NEW BEST*" if improved else ""
        print(
            f"[FT Eval] step {cur_step:4d} | Cup={res['success_rate']:5.1f}% | "
            f"Grasp={res['grasp_rate']:5.1f}% | CupHit={res['mean_cup_hits']:4.1f} | "
            f"Jerk={res['mean_arm_jerk']:.4f} | Hesit={res['mean_align_no_close']:4.1f} | "
            f"score={score:6.2f}{tag}",
            flush=True,
        )

    if eval_every > 0 and eval_episodes > 0:
        _run_val_eval(0)

    t0 = time.perf_counter()
    step = 0
    data_iter = iter(loader)
    running: dict[str, list[float]] = {
        "total": [],
        "anchor": [],
        "bc": [],
        "task": [],
        "safety": [],
        "smooth": [],
        "unc": [],
        "dev_rad": [],
        "dev_grip_mm": [],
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
        cube_axis0 = batch["cube_axis0"].to(dev, non_blocking=True)
        prev_cube_axis0 = batch["prev_cube_axis0"].to(dev, non_blocking=True)
        smoothed_ctrl0 = batch["smoothed_ctrl0"].to(dev, non_blocking=True)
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
        with torch.no_grad():
            a_anchor_raw = norm_stats.unnormalize_action(a_anchor_norm)

        # Short-horizon BPTT rollout through frozen Plan A+ v2 ensemble world model
        K = min(rollout_horizon, a_pred_raw.shape[1])
        pred = wm.rollout(
            q0,
            prev_q0,
            cube_pos0,
            prev_cube_pos0,
            target_pos,
            a_pred_raw[:, :K],
            cube_axis0=cube_axis0,
            prev_cube_axis0=prev_cube_axis0,
            smoothed_ctrl0=smoothed_ctrl0,
        )

        with torch.no_grad():
            ee_pos0 = wm.fk(q0)

        wm_loss, wm_metrics = compute_pick_in_cup_loss(
            pred=pred,
            actions_raw=a_pred_raw[:, :K],
            q0=q0,
            ee_pos0=ee_pos0,
            cube_pos0=cube_pos0,
            target_pos=target_pos,
            w_task=w_task,
            w_safety=w_safety,
            w_smooth=w_smooth,
            w_unc=w_unc,
            pessimism=pessimism,
        )

        # Non-diluted Trust-Region anchor (#19): full weight on executed [:K] steps + tail anchor
        anchor_near = F.smooth_l1_loss(a_pred_norm[:, :K], a_anchor_norm[:, :K], beta=0.1)
        if a_pred_norm.shape[1] > K:
            anchor_tail = F.smooth_l1_loss(a_pred_norm[:, K:], a_anchor_norm[:, K:], beta=0.1)
            anchor_loss = anchor_near + 0.5 * anchor_tail
        else:
            anchor_loss = anchor_near

        # Expert BC loss (#20)
        bc_loss = torch.zeros((), device=dev, dtype=torch.float32)
        if bc_loader is not None and bc_iter is not None:
            try:
                bc_batch = next(bc_iter)
            except StopIteration:
                bc_iter = iter(bc_loader)
                bc_batch = next(bc_iter)

            bc_state = bc_batch["observation.state"].to(dev, dtype=torch.float32, non_blocking=True)
            bc_wrist = bc_batch["observation.images.wrist"].to(dev, dtype=torch.float32, non_blocking=True)
            bc_front = bc_batch["observation.images.front"].to(dev, dtype=torch.float32, non_blocking=True)
            bc_act_raw = bc_batch["action"].to(dev, dtype=torch.float32, non_blocking=True)
            bc_pad = bc_batch["action_is_pad"].to(dev, non_blocking=True)  # (B_bc, chunk)

            bc_obs_norm = norm_stats.normalize_obs(bc_state, bc_wrist, bc_front)
            bc_act_gt_norm = norm_stats.normalize_action(bc_act_raw)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    bc_act_pred_norm = forward_act_deterministic(policy, bc_obs_norm).float()
            else:
                bc_act_pred_norm = forward_act_deterministic(policy, bc_obs_norm)

            valid = (~bc_pad).unsqueeze(-1).to(dtype=torch.float32)
            elem_err = F.l1_loss(bc_act_pred_norm, bc_act_gt_norm, reduction="none") * valid
            bc_loss = elem_err.sum() / (valid.sum() * bc_act_gt_norm.shape[-1] + 1e-6)

        total_loss = w_anchor * anchor_loss + w_bc * bc_loss + wm_loss

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()

        step += 1
        with torch.no_grad():
            diff_raw = (a_pred_raw[:, :K] - a_anchor_raw[:, :K]).abs()
            dev_rad = float(diff_raw[..., :4].mean().item())
            dev_grip_mm = float(diff_raw[..., 4].mean().item() * 1000.0)

        running["total"].append(float(total_loss.item()))
        running["anchor"].append(float(anchor_loss.item()))
        running["bc"].append(float(bc_loss.item()))
        running["task"].append(wm_metrics["task"])
        running["safety"].append(wm_metrics["safety"])
        running["smooth"].append(wm_metrics["smooth"])
        running["unc"].append(wm_metrics["unc"])
        running["dev_rad"].append(dev_rad)
        running["dev_grip_mm"].append(dev_grip_mm)

        if step % 50 == 0 or step == steps:
            print(
                f"[FT ACT+WM] step {step:4d}/{steps} | total={np.mean(running['total']):.4f} | "
                f"anc={np.mean(running['anchor']):.4f} | bc={np.mean(running['bc']):.4f} | "
                f"task={np.mean(running['task']):.4f} | safe={np.mean(running['safety']):.4f} | "
                f"unc={np.mean(running['unc']):.4f} | dev={np.mean(running['dev_rad']):.4f}rad/"
                f"{np.mean(running['dev_grip_mm']):.2f}mm | {time.perf_counter() - t0:.1f}s"
            )
            for k in running:
                running[k].clear()

        if eval_every > 0 and eval_episodes > 0 and (step % eval_every == 0 or step == steps):
            _run_val_eval(step)

    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)

    rollout_dirs_meta = (
        [str(rollout_dir)] if isinstance(rollout_dir, (str, Path)) else [str(d) for d in rollout_dir]
    )
    meta = {
        "base_policy_path": str(base_policy_path),
        "anchor_policy_path": str(anchor_policy_path),
        "wm_path": str(wm_path),
        "rollout_dirs": rollout_dirs_meta,
        "expert_dataset_root": str(resolved_expert) if resolved_expert else None,
        "steps": steps,
        "batch_size": batch_size,
        "rollout_horizon": rollout_horizon,
        "n_action_steps": int(exec_steps),
        "lr": lr,
        "w_anchor": w_anchor,
        "w_bc": w_bc if resolved_expert else 0.0,
        "w_task": w_task,
        "w_safety": w_safety,
        "w_smooth": w_smooth,
        "w_unc": w_unc,
        "pessimism": pessimism,
        "decoder_only": decoder_only,
        "selected_step": best_step if best_state is not None else steps,
        "baseline_eval": baseline_eval,
        "best_eval": best_eval,
        "eval_history": eval_history,
    }

    if best_state is not None and best_step != steps:
        last_dir = output_dir.parent / "last_pretrained_model"
        save_finetuned_policy(policy, base_policy_path, last_dir, {**meta, "is_last_unselected": True})
        policy.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        print(
            f"[FT ACT+WM] Selected best checkpoint from step {best_step} (score={best_score:.2f}); "
            f"saved last-step weights to {last_dir}."
        )

    save_finetuned_policy(policy, base_policy_path, output_dir, meta)
    print(f"[FT ACT+WM] Saved fine-tuned ACT+PlanA+ v2 checkpoint to {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ACT in Plan A+ v2 Differentiable Residual World Model")
    parser.add_argument(
        "--base_policy_path",
        type=str,
        default="outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model",
    )
    parser.add_argument("--wm_path", type=str, default="outputs/world_model/wm_ensemble.pt")
    parser.add_argument(
        "--rollout_dir",
        nargs="+",
        default=["outputs/world_model/rollout_data"],
        help="One or more rollout directories containing ep_*.npz files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/train/act_PotatoArm_Seed_pick_wm_ft/pretrained_model",
    )
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--rollout_horizon", type=int, default=20)
    parser.add_argument(
        "--anchor_policy_path",
        type=str,
        default=None,
        help="Original expert ACT used as trust-region anchor (defaults to base_policy_path)",
    )
    parser.add_argument(
        "--n_action_steps",
        type=int,
        default=20,
        help="Executed steps per chunk stored in the saved config (clamped to rollout_horizon)",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--w_anchor", type=float, default=4.0)
    parser.add_argument("--w_bc", type=float, default=1.0)
    parser.add_argument("--w_task", type=float, default=0.25)
    parser.add_argument("--w_safety", type=float, default=1.0)
    parser.add_argument("--w_smooth", type=float, default=0.25)
    parser.add_argument("--w_unc", type=float, default=0.5)
    parser.add_argument("--pessimism", type=float, default=0.5)
    parser.add_argument("--expert_dataset_root", type=str, default="datasets/PotatoArm_Seed_pick")
    parser.add_argument("--expert_repo_id", type=str, default="local/PotatoArm_Seed_pick")
    parser.add_argument("--bc_batch_size", type=int, default=32)
    parser.add_argument("--include_probe", action="store_true")
    parser.add_argument("--max_stagnant_tail", type=int, default=40)
    parser.add_argument("--eval_every", type=int, default=200, help="Sim eval cadence for checkpoint selection (0=off)")
    parser.add_argument("--eval_episodes", type=int, default=24)
    parser.add_argument("--eval_seed", type=int, default=5000)
    parser.add_argument("--eval_max_steps", type=int, default=1000)
    parser.add_argument("--eval_num_workers", type=int, default=2)
    parser.add_argument("--xml_path", type=str, default=DEFAULT_XML_PATH)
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
        w_bc=args.w_bc,
        w_task=args.w_task,
        w_safety=args.w_safety,
        w_smooth=args.w_smooth,
        w_unc=args.w_unc,
        pessimism=args.pessimism,
        decoder_only=args.decoder_only,
        stride=args.stride,
        device=args.device,
        seed=args.seed,
        anchor_policy_path=args.anchor_policy_path,
        n_action_steps=args.n_action_steps,
        expert_dataset_root=args.expert_dataset_root,
        expert_repo_id=args.expert_repo_id,
        bc_batch_size=args.bc_batch_size,
        exclude_probe=not args.include_probe,
        max_stagnant_tail=args.max_stagnant_tail,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        eval_seed=args.eval_seed,
        eval_max_steps=args.eval_max_steps,
        eval_num_workers=args.eval_num_workers,
        xml_path=args.xml_path,
    )


if __name__ == "__main__":
    main()
