"""Plan A+ Differentiable Residual World Model for PotatoArm_Seed.

Architecture:
1. Joint Dynamics: Learnable per-joint first-order PD tracking prior + small MLP residual
   capturing actuator lag, damping, gravity droop, and contact reaction.
2. Exact Differentiable FK: `PotatoArmSeedDiffFK` maps predicted joints `q_next[:4]` directly
   to exact 3D end-effector position `ee_pos_next` with analytic Jacobian gradients.
3. Object Contact Dynamics: Translation-invariant relative feature MLP predicting 3D cube
   displacement `delta_cube_pos` conditioned on `(ee - cube, ee_vel, cube_vel, cube - target, gripper)`.
4. Ensemble Wrapper: Multiple independently initialized members provide mean rollout trajectories
   plus epistemic uncertainty penalties to prevent gradient exploitation during ACT fine-tuning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .diff_fk import DEFAULT_XML_PATH, PotatoArmSeedDiffFK

FLOOR_Z = -0.07593
CUBE_HALF_HEIGHT = 0.00734
CUBE_MIN_Z = FLOOR_Z + CUBE_HALF_HEIGHT


@dataclass
class WorldModelConfig:
    xml_path: str = DEFAULT_XML_PATH
    ensemble_size: int = 4
    joint_hidden_dim: int = 128
    cube_hidden_dim: int = 192
    n_layers: int = 3
    init_pd_alpha: float = 0.70
    joint_res_scale: float = 0.15
    cube_delta_scale: float = 0.025


def _build_mlp(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 3) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for _ in range(n_layers - 1):
        layers.append(nn.Linear(cur, hidden_dim))
        layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.SiLU())
        cur = hidden_dim
    last = nn.Linear(cur, out_dim)
    # Near-zero init on residual output keeps initial model aligned with physics prior
    nn.init.uniform_(last.weight, -1e-3, 1e-3)
    nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class ResidualWorldModel(nn.Module):
    """Single Plan A+ world model member: PD-prior + joint residual + exact DiffFK + cube contact MLP."""

    def __init__(self, config: WorldModelConfig, fk: PotatoArmSeedDiffFK):
        super().__init__()
        self.config = config
        self.fk = fk

        # Per-joint learnable PD blending coefficient alpha in (0, 1)
        alpha_logit = torch.logit(torch.full((5,), config.init_pd_alpha, dtype=torch.float32))
        self.pd_alpha_logit = nn.Parameter(alpha_logit)

        # Joint residual input: [q(5), q_vel(5), action - q(5)] = 15
        self.joint_res_net = _build_mlp(15, config.joint_hidden_dim, 5, config.n_layers)

        # Cube contact input:
        # [rel_ee(3), rel_ee_next(3), ee_vel(3), cube_vel(3), rel_target(3),
        #  cube_z_above_floor(1), gripper_q(1), gripper_next(1), gripper_act(1), ee_cube_dist(1)] = 20
        self.cube_net = _build_mlp(20, config.cube_hidden_dim, 3, config.n_layers)

        # Feature scaling constants (physical units -> ~O(1))
        self.register_buffer(
            "joint_in_scale",
            torch.tensor(
                [1.0, 1.0, 1.0, 1.0, 0.01] * 3,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "joint_out_scale",
            torch.tensor([1.0, 1.0, 1.0, 1.0, 0.01], dtype=torch.float32) * config.joint_res_scale,
        )
        self.register_buffer(
            "cube_in_scale",
            torch.tensor(
                [0.05, 0.05, 0.05]  # rel_ee
                + [0.05, 0.05, 0.05]  # rel_ee_next
                + [0.01, 0.01, 0.01]  # ee_vel
                + [0.01, 0.01, 0.01]  # cube_vel
                + [0.05, 0.05, 0.05]  # rel_target
                + [0.05]  # cube_z_above_floor
                + [0.01, 0.01, 0.01]  # gripper q, q_next, act
                + [0.05],  # ee_cube_dist
                dtype=torch.float32,
            ),
        )

    def step(
        self,
        q: Tensor,
        prev_q: Tensor,
        cube_pos: Tensor,
        prev_cube_pos: Tensor,
        target_pos: Tensor,
        action: Tensor,
        ee_pos: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Differentiable single-step physics transition (1 control frame @ 20 Hz)."""
        a_clamped = self.fk.clamp_action(action)
        alpha = torch.sigmoid(self.pd_alpha_logit).to(dtype=q.dtype)

        # 1. Joint dynamics: PD prior + residual
        q_prior = (1.0 - alpha) * q + alpha * a_clamped
        q_vel = q - prev_q
        q_err = a_clamped - q
        joint_feat = torch.cat([q, q_vel, q_err], dim=-1) / self.joint_in_scale.to(dtype=q.dtype)
        q_res = self.joint_res_net(joint_feat) * self.joint_out_scale.to(dtype=q.dtype)
        q_next = self.fk.clamp_action(q_prior + q_res)

        # 2. Exact analytic differentiable FK
        if ee_pos is None:
            ee_pos = self.fk(q)
        ee_pos_next = self.fk(q_next)
        ee_vel = ee_pos_next - ee_pos

        # 3. Relative-frame cube contact dynamics
        rel_ee = ee_pos - cube_pos
        rel_ee_next = ee_pos_next - cube_pos
        cube_vel = cube_pos - prev_cube_pos
        rel_target = cube_pos - target_pos
        cube_z_above = cube_pos[..., 2:3] - FLOOR_Z
        ee_cube_dist = torch.sqrt((rel_ee * rel_ee).sum(dim=-1, keepdim=True) + 1e-8)

        cube_feat = torch.cat(
            [
                rel_ee,
                rel_ee_next,
                ee_vel,
                cube_vel,
                rel_target,
                cube_z_above,
                q[..., 4:5],
                q_next[..., 4:5],
                a_clamped[..., 4:5],
                ee_cube_dist,
            ],
            dim=-1,
        ) / self.cube_in_scale.to(dtype=q.dtype)

        delta_cube = self.cube_net(cube_feat) * self.config.cube_delta_scale
        cube_raw_next = cube_pos + delta_cube

        # Smooth non-penetration floor bound (differentiable)
        z_floor_min = CUBE_MIN_Z - 0.0015
        z_clamped = z_floor_min + F.softplus((cube_raw_next[..., 2:3] - z_floor_min) * 500.0) / 500.0
        cube_next = torch.cat([cube_raw_next[..., :2], z_clamped], dim=-1)

        return {
            "q": q_next,
            "ee_pos": ee_pos_next,
            "cube_pos": cube_next,
        }

    def rollout(
        self,
        q0: Tensor,
        prev_q0: Tensor,
        cube_pos0: Tensor,
        prev_cube_pos0: Tensor,
        target_pos: Tensor,
        actions: Tensor,
    ) -> dict[str, Tensor]:
        """Roll out H steps given action sequence (B, H, 5)."""
        horizon = actions.shape[1]
        q = q0
        prev_q = prev_q0
        cube = cube_pos0
        prev_cube = prev_cube_pos0
        ee = self.fk(q)

        q_seq, ee_seq, cube_seq = [], [], []
        for t in range(horizon):
            out = self.step(q, prev_q, cube, prev_cube, target_pos, actions[:, t], ee_pos=ee)
            prev_q, q = q, out["q"]
            prev_cube, cube = cube, out["cube_pos"]
            ee = out["ee_pos"]
            q_seq.append(q)
            ee_seq.append(ee)
            cube_seq.append(cube)

        return {
            "q": torch.stack(q_seq, dim=1),
            "ee_pos": torch.stack(ee_seq, dim=1),
            "cube_pos": torch.stack(cube_seq, dim=1),
        }


class ResidualWorldModelEnsemble(nn.Module):
    """Ensemble of Plan A+ residual world models with epistemic uncertainty estimation."""

    def __init__(self, config: WorldModelConfig):
        super().__init__()
        self.config = config
        self.fk = PotatoArmSeedDiffFK(config.xml_path)
        self.members = nn.ModuleList(
            [ResidualWorldModel(config, self.fk) for _ in range(config.ensemble_size)]
        )

    def rollout(
        self,
        q0: Tensor,
        prev_q0: Tensor,
        cube_pos0: Tensor,
        prev_cube_pos0: Tensor,
        target_pos: Tensor,
        actions: Tensor,
    ) -> dict[str, Tensor]:
        """Roll out all ensemble members and return mean trajectories + epistemic variance."""
        outs = [
            m.rollout(q0, prev_q0, cube_pos0, prev_cube_pos0, target_pos, actions)
            for m in self.members
        ]
        qs = torch.stack([o["q"] for o in outs], dim=0)  # (E, B, H, 5)
        ees = torch.stack([o["ee_pos"] for o in outs], dim=0)  # (E, B, H, 3)
        cubes = torch.stack([o["cube_pos"] for o in outs], dim=0)  # (E, B, H, 3)

        return {
            "q": qs.mean(dim=0),
            "ee_pos": ees.mean(dim=0),
            "cube_pos": cubes.mean(dim=0),
            "q_var": qs.var(dim=0, unbiased=False),
            "ee_var": ees.var(dim=0, unbiased=False),
            "cube_var": cubes.var(dim=0, unbiased=False),
            "all_q": qs,
            "all_ee_pos": ees,
            "all_cube_pos": cubes,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.config),
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "ResidualWorldModelEnsemble":
        ckpt: dict[str, Any] = torch.load(path, map_location=device, weights_only=False)
        cfg = WorldModelConfig(**ckpt["config"])
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        return model
