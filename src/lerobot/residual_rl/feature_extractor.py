"""Frozen ACT wrapper with compact Spatial-Softmax visual feature extraction.

Extracts spatially-aware visual descriptors from ACT's frozen ResNet18 backbone without
retraining any CNN layers, while simultaneously serving base ACT actions (`a_act`) via
its standard chunk queue.

Per camera (`wrist`, `front`), the frozen ResNet18 layer4 feature map (B, 512, H, W) is:
1. Grouped along channels (512 -> 64 groups) to keep dimensionality compact.
2. Passed through 2D Spatial Softmax to extract exact expected (x, y) coordinates (64 * 2 = 128D)
   that stay sensitive to millimeter-level shifts of the red cylinder and green cup.
3. Concatenated with grouped global average pooling (64D) -> 192D per camera, 384D total.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.processor import load_pretrained_policy_processors
from lerobot.robots.PotatoArm_Seed.PotatoArm_Seed import POTATO_ARM_SEED_JOINTS


class FrozenACTFeatureExtractor:
    """Wraps a frozen pretrained ACT policy to produce base actions + compact visual features."""

    def __init__(
        self,
        policy_path: str | Path,
        device: str = "cuda",
        n_groups: int = 64,
        n_action_steps_override: int | None = None,
    ):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.policy_path = Path(policy_path)
        self.n_groups = n_groups

        self.policy = ACTPolicy.from_pretrained(str(self.policy_path)).to(self.device)
        self.policy.eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)

        if n_action_steps_override is not None:
            self.policy.config.n_action_steps = n_action_steps_override

        self.preprocessor, self.postprocessor = load_pretrained_policy_processors(
            str(self.policy_path),
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )

        self.chunk_step_counter = 0
        self.n_action_steps = int(self.policy.config.n_action_steps)
        # 2 cameras * (n_groups * 2 spatial coords + n_groups GAP)
        self.visual_feat_dim = 2 * (3 * n_groups)

        # Cached coordinate grids keyed by (H, W)
        self._coord_cache: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}

    def reset(self) -> None:
        self.policy.reset()
        self.chunk_step_counter = 0

    def _get_coord_grid(self, h: int, w: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        key = (h, w)
        if key not in self._coord_cache:
            ys = torch.linspace(-1.0, 1.0, h, device=self.device, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=self.device, dtype=dtype)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            self._coord_cache[key] = (grid_x.reshape(1, 1, h * w), grid_y.reshape(1, 1, h * w))
        return self._coord_cache[key]

    def _spatial_pool_single_cam(self, fmap: Tensor) -> Tensor:
        """Convert (1, C, H, W) ResNet feature map -> (3 * n_groups,) compact spatial descriptor."""
        _, c, h, w = fmap.shape
        g = self.n_groups
        assert c % g == 0, f"Feature channels ({c}) must be divisible by n_groups ({g})"
        grouped = fmap.view(1, g, c // g, h, w).mean(dim=2)  # (1, g, H, W)

        # Global average pooled appearance features
        gap = grouped.mean(dim=(2, 3))  # (1, g)

        # Spatial Softmax 2D expected coordinates (x, y) in [-1, 1]
        flat = grouped.view(1, g, h * w)
        attn = F.softmax(flat, dim=-1)
        grid_x, grid_y = self._get_coord_grid(h, w, fmap.dtype)
        exp_x = (attn * grid_x).sum(dim=-1)  # (1, g)
        exp_y = (attn * grid_y).sum(dim=-1)  # (1, g)

        return torch.cat([exp_x, exp_y, gap], dim=-1).squeeze(0)  # (3 * g,)

    @staticmethod
    def _obs_to_raw_batch(obs: dict[str, Any]) -> dict[str, Tensor]:
        state = np.array([obs[f"{j}.pos"] for j in POTATO_ARM_SEED_JOINTS], dtype=np.float32)
        wrist = np.ascontiguousarray(obs["wrist"]).astype(np.float32) / 255.0
        front = np.ascontiguousarray(obs["front"]).astype(np.float32) / 255.0
        return {
            "observation.state": torch.from_numpy(state),
            "observation.images.wrist": torch.from_numpy(wrist).permute(2, 0, 1),
            "observation.images.front": torch.from_numpy(front).permute(2, 0, 1),
        }

    @torch.no_grad()
    def get_base_action_and_features(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
        """Run frozen ACT and return (base_action_5d, visual_feat_384d, chunk_phase_in_0_1)."""
        batch = self.preprocessor(self._obs_to_raw_batch(obs))

        # 1. Extract real-time compact spatial features from both cameras at every 20Hz step
        wrist_fmap = self.policy.model.backbone(batch["observation.images.wrist"])["feature_map"]
        front_fmap = self.policy.model.backbone(batch["observation.images.front"])["feature_map"]
        vis_feat = torch.cat(
            [self._spatial_pool_single_cam(wrist_fmap), self._spatial_pool_single_cam(front_fmap)],
            dim=0,
        )

        # 2. Query frozen ACT chunk queue for base action
        queue_was_empty = (
            self.policy.config.temporal_ensemble_coeff is None
            and len(self.policy._action_queue) == 0
        )
        if queue_was_empty:
            self.chunk_step_counter = 0

        act_norm = self.policy.select_action(batch)
        act_raw = self.postprocessor(act_norm).squeeze(0).detach().cpu().numpy().astype(np.float32)

        chunk_phase = float(self.chunk_step_counter) / max(1, self.n_action_steps)
        self.chunk_step_counter += 1

        return act_raw, vis_feat.detach().cpu().numpy().astype(np.float32), chunk_phase
