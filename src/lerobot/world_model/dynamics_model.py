"""Plan A+ Differentiable Residual World Model (v2) for PotatoArm_Seed.

Architecture:
1. Command Smoothing State: Exact deterministic EMA matching `PotatoArmSeed.send_action`
   (`ctrl_next = (1 - alpha_ctrl) * ctrl + alpha_ctrl * clamp(action)`), with inward-gradient STE
   clamping so actions sitting on ctrlrange bounds (96% of expert gripper commands) still receive
   clean inward gradients.
2. Contact-Aware Joint Dynamics: Learnable per-joint first-order PD tracking prior + MLP residual
   conditioned on both joint state `(q, q_vel, ctrl_next - q)` AND wrist-local cylinder relative
   geometry `(rel_cube_local, ee_cube_dist, cube_z_above, cube_axis)` so the gripper can distinguish
   closing onto the 16mm cylinder (~6.9mm) vs closing empty (0.0mm).
3. Exact Differentiable FK with Orientation: `PotatoArmSeedDiffFK.forward_with_rot` maps `q[:4]`
   to exact 3D end-effector position `ee_pos` AND wrist rotation matrix `ee_rot`.
4. Orientation-Aware Object Contact Dynamics: Relative feature MLP (both world & wrist-local frames,
   plus 6D wrist rotation and cylinder axis state) predicting 3D displacement `delta_cube_pos` AND
   cylinder Z-axis tilt update `delta_cube_axis`.
5. Ensemble Wrapper: Independently bootstrapped members provide per-member trajectories (for
   pessimistic fine-tuning) plus epistemic variance penalties.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .diff_fk import DEFAULT_XML_PATH, PotatoArmSeedDiffFK

FLOOR_Z = -0.07593
CUBE_HALF_HEIGHT = 0.00734
CUBE_MIN_Z = FLOOR_Z + CUBE_HALF_HEIGHT
CTRL_SMOOTH_ALPHA = 0.80
WM_ARCH_VERSION = 2


@dataclass
class WorldModelConfig:
    xml_path: str = DEFAULT_XML_PATH
    ensemble_size: int = 4
    joint_hidden_dim: int = 160
    cube_hidden_dim: int = 224
    n_layers: int = 3
    init_pd_alpha: float = 0.70
    joint_res_scale: float = 0.15
    cube_delta_scale: float = 0.025
    cube_axis_delta_scale: float = 0.25
    ctrl_smooth_alpha: float = CTRL_SMOOTH_ALPHA
    trained_horizon: int = 20
    arch_version: int = WM_ARCH_VERSION


def _default_cube_axis(cube_pos: Tensor) -> Tensor:
    axis = torch.zeros_like(cube_pos)
    axis[..., 2] = 1.0
    return axis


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
    """Single Plan A+ v2 world model member: smoothed ctrl + contact-aware joint residual + DiffFK(pos,rot) + cube(pos,axis) MLP."""

    def __init__(self, config: WorldModelConfig, fk: PotatoArmSeedDiffFK):
        super().__init__()
        self.config = config
        self.fk = fk

        # Per-joint learnable PD blending coefficient alpha in (0, 1)
        alpha_logit = torch.logit(torch.full((5,), config.init_pd_alpha, dtype=torch.float32))
        self.pd_alpha_logit = nn.Parameter(alpha_logit)

        # Joint residual input (23D):
        # [q(5), q_vel(5), ctrl_next - q(5), rel_cube_local(3), ee_cube_dist(1), cube_z_above(1), cube_axis(3)]
        self.joint_res_net = _build_mlp(23, config.joint_hidden_dim, 5, config.n_layers)

        # Cube contact input (41D):
        # [rel_ee(3), rel_ee_next(3), rel_ee_local(3), rel_ee_next_local(3),
        #  ee_vel(3), ee_vel_local(3), cube_vel(3), rel_target(3),
        #  cube_z_above(1), gripper_q(1), gripper_next(1), gripper_ctrl(1), ee_cube_dist(1),
        #  ee_rot_6d(6), cube_axis(3), cube_axis_vel(3)] = 41
        # Output (6D): [delta_cube_pos(3), delta_cube_axis(3)]
        self.cube_net = _build_mlp(41, config.cube_hidden_dim, 6, config.n_layers)

        # Feature scaling constants (physical units -> ~O(1))
        self.register_buffer(
            "joint_in_scale",
            torch.tensor(
                [1.0, 1.0, 1.0, 1.0, 0.01] * 3
                + [0.05, 0.05, 0.05]  # rel_cube_local
                + [0.05]  # ee_cube_dist
                + [0.05]  # cube_z_above
                + [1.0, 1.0, 1.0],  # cube_axis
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
                [0.05, 0.05, 0.05]  # rel_ee (world)
                + [0.05, 0.05, 0.05]  # rel_ee_next (world)
                + [0.05, 0.05, 0.05]  # rel_ee_local (wrist frame)
                + [0.05, 0.05, 0.05]  # rel_ee_next_local (wrist frame)
                + [0.01, 0.01, 0.01]  # ee_vel (world)
                + [0.01, 0.01, 0.01]  # ee_vel_local (wrist frame)
                + [0.01, 0.01, 0.01]  # cube_vel
                + [0.05, 0.05, 0.05]  # rel_target
                + [0.05]  # cube_z_above_floor
                + [0.01, 0.01, 0.01]  # gripper q, q_next, ctrl_next
                + [0.05]  # ee_cube_dist
                + [1.0] * 6  # ee_rot_6d
                + [1.0, 1.0, 1.0]  # cube_axis
                + [0.1, 0.1, 0.1],  # cube_axis_vel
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
        cube_axis: Tensor | None = None,
        prev_cube_axis: Tensor | None = None,
        smoothed_ctrl: Tensor | None = None,
        ee_pos: Tensor | None = None,
        ee_rot: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Differentiable single-step physics transition (1 control frame = 8 * 2ms = 16ms sim time)."""
        if cube_axis is None:
            cube_axis = _default_cube_axis(cube_pos)
        if prev_cube_axis is None:
            prev_cube_axis = cube_axis
        if smoothed_ctrl is None:
            smoothed_ctrl = q

        # 1. Exact command smoothing EMA matching PotatoArmSeed.send_action
        a_clamped = self.fk.clamp_action(action)
        c_alpha = self.config.ctrl_smooth_alpha
        ctrl_next = (1.0 - c_alpha) * smoothed_ctrl + c_alpha * a_clamped

        # 2. Current FK (position + wrist rotation) so joint residual sees cylinder in wrist frame
        if ee_pos is None or ee_rot is None:
            ee_pos, ee_rot = self.fk.forward_with_rot(q)

        rel_cube_world = cube_pos - ee_pos
        rel_cube_local = torch.einsum("...ji,...j->...i", ee_rot, rel_cube_world)
        ee_cube_dist = torch.sqrt((rel_cube_world * rel_cube_world).sum(dim=-1, keepdim=True) + 1e-8)
        cube_z_above = cube_pos[..., 2:3] - FLOOR_Z

        # 3. Contact-aware joint dynamics: PD prior + residual
        alpha = torch.sigmoid(self.pd_alpha_logit).to(dtype=q.dtype)
        q_prior = (1.0 - alpha) * q + alpha * ctrl_next
        q_vel = q - prev_q
        q_err = ctrl_next - q
        joint_feat = torch.cat(
            [q, q_vel, q_err, rel_cube_local, ee_cube_dist, cube_z_above, cube_axis],
            dim=-1,
        ) / self.joint_in_scale.to(dtype=q.dtype)
        q_res = self.joint_res_net(joint_feat) * self.joint_out_scale.to(dtype=q.dtype)
        q_next = self.fk.clamp_action(q_prior + q_res)

        # 4. Exact analytic differentiable FK (position + wrist rotation) at q_next
        ee_pos_next, ee_rot_next = self.fk.forward_with_rot(q_next)
        ee_vel = ee_pos_next - ee_pos

        # 5. Relative-frame (world + wrist-local) cube contact & tilt dynamics
        rel_ee = -rel_cube_world  # ee_pos - cube_pos
        rel_ee_next = ee_pos_next - cube_pos
        rel_ee_local = -rel_cube_local
        rel_ee_next_local = torch.einsum("...ji,...j->...i", ee_rot_next, rel_ee_next)
        ee_vel_local = torch.einsum("...ji,...j->...i", ee_rot_next, ee_vel)
        cube_vel = cube_pos - prev_cube_pos
        rel_target = cube_pos - target_pos
        ee_rot_6d = ee_rot_next[..., :, :2].reshape(*q.shape[:-1], 6)
        cube_axis_vel = cube_axis - prev_cube_axis

        cube_feat = torch.cat(
            [
                rel_ee,
                rel_ee_next,
                rel_ee_local,
                rel_ee_next_local,
                ee_vel,
                ee_vel_local,
                cube_vel,
                rel_target,
                cube_z_above,
                q[..., 4:5],
                q_next[..., 4:5],
                ctrl_next[..., 4:5],
                ee_cube_dist,
                ee_rot_6d,
                cube_axis,
                cube_axis_vel,
            ],
            dim=-1,
        ) / self.cube_in_scale.to(dtype=q.dtype)

        cube_out = self.cube_net(cube_feat)
        delta_cube = cube_out[..., :3] * self.config.cube_delta_scale
        delta_axis = cube_out[..., 3:6] * self.config.cube_axis_delta_scale
        cube_raw_next = cube_pos + delta_cube

        # Smooth non-penetration floor bound (differentiable)
        z_floor_min = CUBE_MIN_Z - 0.0015
        z_clamped = z_floor_min + F.softplus((cube_raw_next[..., 2:3] - z_floor_min) * 500.0) / 500.0
        cube_next = torch.cat([cube_raw_next[..., :2], z_clamped], dim=-1)
        cube_axis_next = F.normalize(cube_axis + delta_axis, dim=-1, eps=1e-6)

        return {
            "q": q_next,
            "ee_pos": ee_pos_next,
            "ee_rot": ee_rot_next,
            "cube_pos": cube_next,
            "cube_axis": cube_axis_next,
            "smoothed_ctrl": ctrl_next,
        }

    def rollout(
        self,
        q0: Tensor,
        prev_q0: Tensor,
        cube_pos0: Tensor,
        prev_cube_pos0: Tensor,
        target_pos: Tensor,
        actions: Tensor,
        cube_axis0: Tensor | None = None,
        prev_cube_axis0: Tensor | None = None,
        smoothed_ctrl0: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Roll out H steps given action sequence (B, H, 5)."""
        horizon = actions.shape[1]
        q = q0
        prev_q = prev_q0
        cube = cube_pos0
        prev_cube = prev_cube_pos0
        axis = _default_cube_axis(cube_pos0) if cube_axis0 is None else cube_axis0
        prev_axis = axis if prev_cube_axis0 is None else prev_cube_axis0
        ctrl = q0 if smoothed_ctrl0 is None else smoothed_ctrl0
        ee, ee_rot = self.fk.forward_with_rot(q)

        q_seq, ee_seq, cube_seq, axis_seq, ctrl_seq = [], [], [], [], []
        for t in range(horizon):
            out = self.step(
                q=q,
                prev_q=prev_q,
                cube_pos=cube,
                prev_cube_pos=prev_cube,
                target_pos=target_pos,
                action=actions[:, t],
                cube_axis=axis,
                prev_cube_axis=prev_axis,
                smoothed_ctrl=ctrl,
                ee_pos=ee,
                ee_rot=ee_rot,
            )
            prev_q, q = q, out["q"]
            prev_cube, cube = cube, out["cube_pos"]
            prev_axis, axis = axis, out["cube_axis"]
            ctrl = out["smoothed_ctrl"]
            ee, ee_rot = out["ee_pos"], out["ee_rot"]
            q_seq.append(q)
            ee_seq.append(ee)
            cube_seq.append(cube)
            axis_seq.append(axis)
            ctrl_seq.append(ctrl)

        return {
            "q": torch.stack(q_seq, dim=1),
            "ee_pos": torch.stack(ee_seq, dim=1),
            "cube_pos": torch.stack(cube_seq, dim=1),
            "cube_axis": torch.stack(axis_seq, dim=1),
            "smoothed_ctrl": torch.stack(ctrl_seq, dim=1),
        }


class ResidualWorldModelEnsemble(nn.Module):
    """Ensemble of Plan A+ v2 residual world models with epistemic uncertainty & per-member outputs."""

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
        cube_axis0: Tensor | None = None,
        prev_cube_axis0: Tensor | None = None,
        smoothed_ctrl0: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Roll out all ensemble members and return mean trajectories, variance, and per-member stacks."""
        outs = [
            m.rollout(
                q0,
                prev_q0,
                cube_pos0,
                prev_cube_pos0,
                target_pos,
                actions,
                cube_axis0=cube_axis0,
                prev_cube_axis0=prev_cube_axis0,
                smoothed_ctrl0=smoothed_ctrl0,
            )
            for m in self.members
        ]
        qs = torch.stack([o["q"] for o in outs], dim=0)  # (E, B, H, 5)
        ees = torch.stack([o["ee_pos"] for o in outs], dim=0)  # (E, B, H, 3)
        cubes = torch.stack([o["cube_pos"] for o in outs], dim=0)  # (E, B, H, 3)
        axes = torch.stack([o["cube_axis"] for o in outs], dim=0)  # (E, B, H, 3)

        return {
            "q": qs.mean(dim=0),
            "ee_pos": ees.mean(dim=0),
            "cube_pos": cubes.mean(dim=0),
            "cube_axis": F.normalize(axes.mean(dim=0), dim=-1, eps=1e-6),
            "q_var": qs.var(dim=0, unbiased=False),
            "ee_var": ees.var(dim=0, unbiased=False),
            "cube_var": cubes.var(dim=0, unbiased=False),
            "cube_axis_var": axes.var(dim=0, unbiased=False),
            "all_q": qs,
            "all_ee_pos": ees,
            "all_cube_pos": cubes,
            "all_cube_axis": axes,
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
        raw_cfg = ckpt["config"]
        arch_ver = raw_cfg.get("arch_version", 1)
        if arch_ver != WM_ARCH_VERSION:
            raise RuntimeError(
                f"World model checkpoint {path} has arch_version={arch_ver}, "
                f"expected arch_version={WM_ARCH_VERSION} (v2: contact-aware joints, wrist rot, "
                f"cylinder axis, smoothed_ctrl). Please retrain the world model with train_wm.py."
            )
        valid_keys = {f.name for f in fields(WorldModelConfig)}
        cfg = WorldModelConfig(**{k: v for k, v in raw_cfg.items() if k in valid_keys})
        model = cls(cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        return model


def collect_episode_files(data_dirs: str | Path | Sequence[str | Path]) -> list[Path]:
    """Resolve one or more rollout directories into a deterministically ordered list of ep_*.npz files."""
    dirs = [Path(data_dirs)] if isinstance(data_dirs, (str, Path)) else [Path(d) for d in data_dirs]
    ep_files: list[Path] = []
    for d in dirs:
        ep_files.extend(sorted(d.glob("ep_*.npz")))
    return ep_files


def quat_wxyz_to_z_axis_np(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion (..., 4) in (w, x, y, z) order to body Z-axis unit vector (..., 3)."""
    quat = np.asarray(quat, dtype=np.float32)
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat / np.maximum(norm, 1e-12)
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    zx = 2.0 * (x * z + w * y)
    zy = 2.0 * (y * z - w * x)
    zz = 1.0 - 2.0 * (x * x + y * y)
    return np.stack([zx, zy, zz], axis=-1).astype(np.float32)


def reconstruct_smoothed_ctrl_np(
    q0: np.ndarray,
    actions: np.ndarray,
    alpha: float = CTRL_SMOOTH_ALPHA,
) -> np.ndarray:
    """Reconstruct exact PotatoArmSeed._smoothed_ctrl sequence (T+1, 5) for legacy .npz files."""
    T = len(actions)
    out = np.empty((T + 1, 5), dtype=np.float32)
    out[0] = np.asarray(q0, dtype=np.float32)
    for t in range(T):
        out[t + 1] = (1.0 - alpha) * out[t] + alpha * actions[t]
    return out

