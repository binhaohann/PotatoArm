from functools import cached_property
from pathlib import Path
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np

from ..robot import Robot
from .config_so101_mujoco import SO101MujocoConfig

SO101_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# High-clearance, centered non-singular ready pose (EE ~[0.285, 0.0, 0.169])
HOME_QPOS = np.array([0.0, -0.70, 0.50, 0.70, 0.0, 0.50], dtype=np.float64)


class SO101Mujoco(Robot):
    """MuJoCo simulation wrapper for the SO-101 robot arm."""

    config_class = SO101MujocoConfig
    name = "so101_mujoco"

    def __init__(self, config: SO101MujocoConfig):
        super().__init__(config)
        self.config = config
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.viewer = None
        self.cameras: dict[str, Any] = {}
        self._target_ctrl = HOME_QPOS.copy()
        self._smoothed_ctrl = HOME_QPOS.copy()
        self._target_ee_pos = np.zeros(3, dtype=np.float64)
        self._site_id: int = -1
        self._joint_qpos_adrs: list[int] = []
        self._actuator_ids: list[int] = []
        self._is_connected = False

    @cached_property
    def observation_features(self) -> dict[str, type]:
        return {f"{joint}.pos": float for joint in SO101_JOINTS}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {f"{joint}.pos": float for joint in SO101_JOINTS}

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        xml_path = Path(self.config.xml_path)
        if not xml_path.exists():
            raise FileNotFoundError(f"SO-101 MJCF file not found: {xml_path}")
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self._site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._joint_qpos_adrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)])
            for j in SO101_JOINTS
        ]
        self._actuator_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, j)) for j in SO101_JOINTS
        ]

        # Initialize to comfortable ready pose
        self._target_ctrl = HOME_QPOS.copy()
        self._smoothed_ctrl = HOME_QPOS.copy()
        for i, qpos_adr in enumerate(self._joint_qpos_adrs):
            self.data.qpos[qpos_adr] = HOME_QPOS[i]
            self.data.ctrl[self._actuator_ids[i]] = HOME_QPOS[i]
        mujoco.mj_forward(self.model, self.data)
        self._target_ee_pos = self.data.site_xpos[self._site_id].copy()

        if self.config.show_viewer:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self._is_connected = True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_observation(self) -> dict[str, Any]:
        if not self._is_connected or self.data is None or self.model is None:
            raise RuntimeError("SO101Mujoco is not connected.")
        return {
            f"{joint}.pos": float(self.data.qpos[qpos_adr])
            for joint, qpos_adr in zip(SO101_JOINTS, self._joint_qpos_adrs, strict=True)
        }

    def _solve_ik_step(self, err: np.ndarray, cur_q: np.ndarray) -> np.ndarray:
        """Weighted 4-DOF damped least squares IK with active joint-limit masking."""
        assert self.model is not None and self.data is not None
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, None, self._site_id)

        # Joints 0..3: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex (lower weight on wrist_flex)
        weights = np.array([1.0, 1.0, 1.0, 0.35], dtype=np.float64)
        j_sub = jacp[:, :4].copy()
        active = np.ones(4, dtype=bool)
        margin = 0.03
        damping = 0.08

        dq = np.zeros(4, dtype=np.float64)
        for _ in range(3):
            w_eff = weights * active.astype(np.float64)
            jw = j_sub * w_eff[None, :]
            a = jw @ j_sub.T + (damping**2) * np.eye(3)
            dq = (jw.T @ np.linalg.solve(a, err)) * active.astype(np.float64)

            # Mask out any joint trying to push further into its limit
            blocked = False
            for i in range(4):
                if not active[i]:
                    continue
                lo, hi = self.model.actuator_ctrlrange[self._actuator_ids[i]]
                if (cur_q[i] <= lo + margin and dq[i] < 0.0) or (cur_q[i] >= hi - margin and dq[i] > 0.0):
                    active[i] = False
                    blocked = True
            if not blocked:
                break

        return np.clip(dq, -0.05, 0.05)

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self._is_connected or self.data is None or self.model is None:
            raise RuntimeError("SO101Mujoco is not connected.")

        if "delta_x" in action or "delta_y" in action or "delta_z" in action:
            if float(action.get("reset_home", 0.0)) > 0.5:
                self._target_ctrl = HOME_QPOS.copy()
                # Re-sync target EE pos to home pose
                cur_ee = self.data.site_xpos[self._site_id].copy()
                self._target_ee_pos = cur_ee
            else:
                cur_q = np.array([self.data.qpos[adr] for adr in self._joint_qpos_adrs], dtype=np.float64)
                cur_ee = self.data.site_xpos[self._site_id].copy()

                dx = np.array(
                    [
                        float(action.get("delta_x", 0.0)),
                        float(action.get("delta_y", 0.0)),
                        float(action.get("delta_z", 0.0)),
                    ],
                    dtype=np.float64,
                )

                if np.linalg.norm(dx) > 1e-6 and self._site_id >= 0:
                    # Advance virtual EE target and clamp to safe reachable workspace
                    cand = self._target_ee_pos + dx
                    xy_r = float(np.hypot(cand[0], cand[1]))
                    if xy_r > 0.36:
                        cand[0] *= 0.36 / xy_r
                        cand[1] *= 0.36 / xy_r
                    elif xy_r < 0.10 and xy_r > 1e-6:
                        cand[0] *= 0.10 / xy_r
                        cand[1] *= 0.10 / xy_r
                    cand[2] = float(np.clip(cand[2], 0.02, 0.34))

                    # Anti-windup leash: keep target close to actual EE so it never gets stuck
                    diff = cand - cur_ee
                    dist = float(np.linalg.norm(diff))
                    if dist > 0.04:
                        cand = cur_ee + diff * (0.04 / dist)
                    self._target_ee_pos = cand

                    err = self._target_ee_pos - cur_ee
                    dq = self._solve_ik_step(err, cur_q)
                    self._target_ctrl[:4] = cur_q[:4] + dq
                else:
                    # Keep EE target synced to actual EE when sticks are released
                    self._target_ee_pos = cur_ee

                d_wflex = float(action.get("delta_wrist_flex", 0.0))
                if abs(d_wflex) > 1e-6:
                    self._target_ctrl[3] += d_wflex
                self._target_ctrl[4] += float(action.get("delta_wrist_roll", 0.0))

                if float(action.get("gripper_toggle", 0.0)) > 0.5:
                    self._target_ctrl[5] = 0.0 if self._target_ctrl[5] > 0.5 else 1.2
                elif "delta_gripper" in action:
                    self._target_ctrl[5] += float(action["delta_gripper"])
                elif "gripper" in action:
                    g = float(action["gripper"])
                    if g > 1.5:
                        self._target_ctrl[5] += 0.03
                    elif g < 0.5:
                        self._target_ctrl[5] -= 0.03

            for i, act_id in enumerate(self._actuator_ids):
                lo, hi = self.model.actuator_ctrlrange[act_id]
                self._target_ctrl[i] = float(np.clip(self._target_ctrl[i], lo, hi))
        else:
            for i, joint in enumerate(SO101_JOINTS):
                key = f"{joint}.pos"
                if key in action:
                    act_id = self._actuator_ids[i]
                    lo, hi = self.model.actuator_ctrlrange[act_id]
                    self._target_ctrl[i] = float(np.clip(float(action[key]), lo, hi))

        # Smooth low-pass filter for silky motion
        alpha = 0.30
        self._smoothed_ctrl = (1.0 - alpha) * self._smoothed_ctrl + alpha * self._target_ctrl
        for i, act_id in enumerate(self._actuator_ids):
            self.data.ctrl[act_id] = self._smoothed_ctrl[i]

        for _ in range(self.config.n_sim_steps):
            mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise KeyboardInterrupt("MuJoCo viewer closed by user.")
            self.viewer.sync()

        return {f"{joint}.pos": float(self._target_ctrl[i]) for i, joint in enumerate(SO101_JOINTS)}

    def disconnect(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        self._is_connected = False
