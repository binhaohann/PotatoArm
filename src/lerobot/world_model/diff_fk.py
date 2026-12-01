"""Exact differentiable forward kinematics (PyTorch) for PotatoArm_Seed.

Parses the kinematic chain directly from the MuJoCo MJCF model (assets/PotatoArm_Seed/scene.xml)
so that `ee_center` position and Jacobian match MuJoCo to floating-point precision (< 1e-6 m),
while remaining 100% differentiable for BPTT fine-tuning of ACT.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import torch
from torch import Tensor, nn

DEFAULT_XML_PATH = "assets/PotatoArm_Seed/scene.xml"
CHAIN_BODIES = ("shoulder_ring", "main_arm_main", "forearm_main", "wrist_right")
CHAIN_JOINTS = ("dof_shoulder", "dof_main", "dof_forearm", "dof_wrist")
EE_SITE_NAME = "ee_center"


def _quat_wxyz_to_rotmat(quat: Tensor) -> Tensor:
    """Convert quaternion (w, x, y, z) of shape (..., 4) to rotation matrix (..., 3, 3)."""
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = quat.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def quat_wxyz_to_z_axis(quat: Tensor) -> Tensor:
    """Convert quaternion (w, x, y, z) of shape (..., 4) to world-frame body Z-axis unit vector (..., 3)."""
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = quat.unbind(dim=-1)
    zx = 2.0 * (x * z + w * y)
    zy = 2.0 * (y * z - w * x)
    zz = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([zx, zy, zz], dim=-1)


class _InwardGradClamp(torch.autograd.Function):
    """Exact box clamp in forward; passes inward gradients at/beyond bounds (one-sided STE).

    Solves zero-gradient dead zones when actions sit on ctrlrange limits (e.g. 96% of expert
    gripper commands are at 0.0 or 0.0127), without letting outward gradients drift to infinity.
    """

    @staticmethod
    def forward(ctx, x: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
        ctx.save_for_backward(x, lo, hi)
        return torch.clamp(x, min=lo, max=hi)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, None, None]:
        x, lo, hi = ctx.saved_tensors
        # Strictly inside (lo, hi): pass full gradient.
        # At/below lo: pass only if grad < 0 (gradient descent increases x back into [lo, hi]).
        # At/above hi: pass only if grad > 0 (gradient descent decreases x back into [lo, hi]).
        pass_mask = (
            ((x > lo) & (x < hi))
            | ((x <= lo) & (grad_output < 0))
            | ((x >= hi) & (grad_output > 0))
        )
        grad_x = torch.where(pass_mask, grad_output, torch.zeros_like(grad_output))
        return grad_x, None, None


def _axis_angle_to_rotmat(axis: Tensor, angle: Tensor) -> Tensor:
    """Rodrigues formula: unit axis (3,) and angle (...,) -> rotation matrix (..., 3, 3)."""
    axis = axis / axis.norm().clamp_min(1e-12)
    kx, ky, kz = axis[0], axis[1], axis[2]
    zero = torch.zeros_like(kx)
    K = torch.stack(
        [
            torch.stack([zero, -kz, ky]),
            torch.stack([kz, zero, -kx]),
            torch.stack([-ky, kx, zero]),
        ]
    )  # (3, 3)
    K2 = K @ K

    eye = torch.eye(3, device=angle.device, dtype=angle.dtype)
    sin_a = torch.sin(angle).unsqueeze(-1).unsqueeze(-1)
    one_minus_cos = (1.0 - torch.cos(angle)).unsqueeze(-1).unsqueeze(-1)
    return eye + sin_a * K + one_minus_cos * K2


class PotatoArmSeedDiffFK(nn.Module):
    """Differentiable forward kinematics for PotatoArm_Seed (4 revolute arm joints -> ee_center)."""

    def __init__(self, xml_path: str | Path = DEFAULT_XML_PATH):
        super().__init__()
        xml_path = Path(xml_path)
        if not xml_path.exists():
            # Fallback relative to lerobot package root if invoked from workspace parent
            alt = Path(__file__).resolve().parents[3] / xml_path
            if alt.exists():
                xml_path = alt
            else:
                raise FileNotFoundError(f"PotatoArm_Seed XML not found: {xml_path}")

        model = mujoco.MjModel.from_xml_path(str(xml_path))

        body_pos_list = []
        body_rot_list = []
        jnt_pos_list = []
        jnt_axis_list = []
        ctrl_lo_list = []
        ctrl_hi_list = []

        for b_name, j_name in zip(CHAIN_BODIES, CHAIN_JOINTS, strict=True):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b_name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j_name)
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j_name)
            if bid < 0 or jid < 0:
                raise ValueError(f"Missing body {b_name} or joint {j_name} in {xml_path}")

            b_pos = torch.tensor(model.body_pos[bid], dtype=torch.float32)
            b_quat = torch.tensor(model.body_quat[bid], dtype=torch.float32)
            b_rot = _quat_wxyz_to_rotmat(b_quat)
            j_pos = torch.tensor(model.jnt_pos[jid], dtype=torch.float32)
            j_axis = torch.tensor(model.jnt_axis[jid], dtype=torch.float32)

            body_pos_list.append(b_pos)
            body_rot_list.append(b_rot)
            jnt_pos_list.append(j_pos)
            jnt_axis_list.append(j_axis)

            if aid >= 0:
                ctrl_lo_list.append(float(model.actuator_ctrlrange[aid][0]))
                ctrl_hi_list.append(float(model.actuator_ctrlrange[aid][1]))
            else:
                ctrl_lo_list.append(float(model.jnt_range[jid][0]))
                ctrl_hi_list.append(float(model.jnt_range[jid][1]))

        # Gripper range
        ctrl_lo_list.append(0.0)
        ctrl_hi_list.append(0.0127)

        ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
        if ee_sid < 0:
            raise ValueError(f"Missing site {EE_SITE_NAME} in {xml_path}")
        ee_site_pos = torch.tensor(model.site_pos[ee_sid], dtype=torch.float32)

        self.register_buffer("body_pos", torch.stack(body_pos_list, dim=0))  # (4, 3)
        self.register_buffer("body_rot", torch.stack(body_rot_list, dim=0))  # (4, 3, 3)
        self.register_buffer("jnt_pos", torch.stack(jnt_pos_list, dim=0))  # (4, 3)
        self.register_buffer("jnt_axis", torch.stack(jnt_axis_list, dim=0))  # (4, 3)
        self.register_buffer("ee_site_pos", ee_site_pos)  # (3,)
        self.register_buffer("ctrl_lo", torch.tensor(ctrl_lo_list, dtype=torch.float32))  # (5,)
        self.register_buffer("ctrl_hi", torch.tensor(ctrl_hi_list, dtype=torch.float32))  # (5,)

    def forward(self, q: Tensor) -> Tensor:
        """Compute `ee_center` 3D world position from joint angles.

        Args:
            q: Tensor of shape (..., 4) or (..., 5). If 5D, only the first 4 arm joints are used.

        Returns:
            ee_pos: Tensor of shape (..., 3) in meters.
        """
        q4 = q[..., :4]
        batch_shape = q4.shape[:-1]
        R = torch.eye(3, device=q4.device, dtype=q4.dtype).expand(*batch_shape, 3, 3).clone()
        p = torch.zeros(*batch_shape, 3, device=q4.device, dtype=q4.dtype)

        for i in range(4):
            # Fixed transform from parent body to child body frame
            b_pos = self.body_pos[i].to(dtype=q4.dtype)
            b_rot = self.body_rot[i].to(dtype=q4.dtype)
            p = p + torch.einsum("...ij,j->...i", R, b_pos)
            R = torch.matmul(R, b_rot)

            # Revolute joint rotation around jnt_axis passing through jnt_pos
            j_pos = self.jnt_pos[i].to(dtype=q4.dtype)
            j_axis = self.jnt_axis[i].to(dtype=q4.dtype)
            R_j = _axis_angle_to_rotmat(j_axis, q4[..., i])
            if torch.any(j_pos != 0):
                p = p + torch.einsum("...ij,j->...i", R, j_pos)
                R = torch.matmul(R, R_j)
                p = p - torch.einsum("...ij,j->...i", R, j_pos)
            else:
                R = torch.matmul(R, R_j)

        ee_local = self.ee_site_pos.to(dtype=q4.dtype)
        ee_pos = p + torch.einsum("...ij,j->...i", R, ee_local)
        return ee_pos

    def forward_with_rot(self, q: Tensor) -> tuple[Tensor, Tensor]:
        """Compute both `ee_center` position (..., 3) and wrist rotation matrix (..., 3, 3)."""
        q4 = q[..., :4]
        batch_shape = q4.shape[:-1]
        R = torch.eye(3, device=q4.device, dtype=q4.dtype).expand(*batch_shape, 3, 3).clone()
        p = torch.zeros(*batch_shape, 3, device=q4.device, dtype=q4.dtype)

        for i in range(4):
            b_pos = self.body_pos[i].to(dtype=q4.dtype)
            b_rot = self.body_rot[i].to(dtype=q4.dtype)
            p = p + torch.einsum("...ij,j->...i", R, b_pos)
            R = torch.matmul(R, b_rot)

            j_pos = self.jnt_pos[i].to(dtype=q4.dtype)
            j_axis = self.jnt_axis[i].to(dtype=q4.dtype)
            R_j = _axis_angle_to_rotmat(j_axis, q4[..., i])
            if torch.any(j_pos != 0):
                p = p + torch.einsum("...ij,j->...i", R, j_pos)
                R = torch.matmul(R, R_j)
                p = p - torch.einsum("...ij,j->...i", R, j_pos)
            else:
                R = torch.matmul(R, R_j)

        ee_local = self.ee_site_pos.to(dtype=q4.dtype)
        ee_pos = p + torch.einsum("...ij,j->...i", R, ee_local)
        return ee_pos, R

    def clamp_action(self, action: Tensor) -> Tensor:
        """Exact forward clamp to actuator ctrlrange with inward-gradient STE backward."""
        lo = self.ctrl_lo.to(device=action.device, dtype=action.dtype)
        hi = self.ctrl_hi.to(device=action.device, dtype=action.dtype)
        return _InwardGradClamp.apply(action, lo, hi)


def verify_against_mujoco(xml_path: str | Path = DEFAULT_XML_PATH, n_samples: int = 500) -> tuple[float, float]:
    """Verify PyTorch DiffFK position & Jacobian against MuJoCo."""
    import numpy as np

    xml_path = Path(xml_path)
    if not xml_path.exists():
        xml_path = Path(__file__).resolve().parents[3] / xml_path

    fk = PotatoArmSeedDiffFK(xml_path).double()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
    qpos_adrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in CHAIN_JOINTS]
    dof_adrs = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in CHAIN_JOINTS]
    lo = fk.ctrl_lo[:4].numpy()
    hi = fk.ctrl_hi[:4].numpy()

    rng = np.random.default_rng(42)
    qs = rng.uniform(lo, hi, size=(n_samples, 4))

    max_pos_err = 0.0
    max_jac_err = 0.0
    for i in range(n_samples):
        for k in range(4):
            data.qpos[qpos_adrs[k]] = qs[i, k]
        mujoco.mj_forward(model, data)
        mj_ee = data.site_xpos[ee_sid].copy()

        q_t = torch.tensor(qs[i], dtype=torch.float64, requires_grad=True)
        pt_ee = fk(q_t)
        pos_err = float(np.linalg.norm(pt_ee.detach().numpy() - mj_ee))
        max_pos_err = max(max_pos_err, pos_err)

        if i < 50:
            jacp = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacSite(model, data, jacp, None, ee_sid)
            mj_jac = jacp[:, dof_adrs]
            pt_jac = torch.autograd.functional.jacobian(fk, q_t).detach().numpy()
            jac_err = float(np.max(np.abs(pt_jac - mj_jac)))
            max_jac_err = max(max_jac_err, jac_err)

    return max_pos_err, max_jac_err


if __name__ == "__main__":
    pos_err, jac_err = verify_against_mujoco()
    print(f"[DiffFK Verification] max_pos_err = {pos_err:.3e} m, max_jac_err = {jac_err:.3e} m/rad")
    assert pos_err < 1e-6, f"Position error too large: {pos_err}"
    assert jac_err < 1e-5, f"Jacobian error too large: {jac_err}"
    print("[DiffFK Verification] PASSED!")
