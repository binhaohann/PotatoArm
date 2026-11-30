from functools import cached_property
from pathlib import Path
import time
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np

from .mujoco_hud import MuJoCoSidebarHUD
from ..robot import Robot
from .config_PotatoArm_Seed import PotatoArmSeedConfig

POTATO_ARM_SEED_JOINTS = (
    "dof_shoulder",
    "dof_main",
    "dof_forearm",
    "dof_wrist",
    "dof_gripper",
)

# Ready pose: centered facing -Y, jaws closed (0.0 m)
HOME_QPOS = np.array([0.0, -0.35, -0.35, -0.50, 0.0], dtype=np.float64)
CUBE_INIT_POS = np.array([-0.02, -0.095, -0.06859], dtype=np.float64)
TARGET_INIT_POS = np.array([0.045, -0.095, -0.07593], dtype=np.float64)
SHOULDER_XY = np.array([0.0, -0.0100304], dtype=np.float64)
# Reachable & camera-visible table region for both red cylinder and green cup
WORK_X_RANGE = (-0.070, 0.070)
WORK_Y_RANGE = (-0.125, -0.075)
WORK_R_RANGE = (0.075, 0.118)
MIN_OBJ_DIST = 0.042
GRIPPER_MIN = 0.0
GRIPPER_MAX = 0.0127


class PotatoArmSeed(Robot):
    """MuJoCo simulation wrapper for the PotatoArm_Seed robot with symmetric 2-finger gripper."""

    config_class = PotatoArmSeedConfig
    name = "PotatoArm_Seed"

    def __init__(self, config: PotatoArmSeedConfig):
        super().__init__(config)
        self.config = config
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.viewer = None
        self.renderer: mujoco.Renderer | None = None
        self.hud: MuJoCoSidebarHUD | None = None
        self.cameras: dict[str, Any] = {"wrist": True, "front": True} if config.use_camera else {}
        self._target_ctrl = HOME_QPOS.copy()
        self._smoothed_ctrl = HOME_QPOS.copy()
        self._ee_site_id: int = -1
        self._ee_body_id: int = -1
        self._base_joint_id: int = -1
        self._base_axis_sign: float = -1.0
        self._cube_qpos_adr: int = -1
        self._cube_dof_adr: int = -1
        self._target_mocap_id: int = -1
        self._arm_qpos_adrs: list[int] = []
        self._arm_dof_adrs: list[int] = []
        self._arm_act_ids: list[int] = []
        self._grip_l_qpos_adr: int = -1
        self._grip_r_qpos_adr: int = -1
        self._grip_l_dof_adr: int = -1
        self._grip_r_dof_adr: int = -1
        self._grip_l_act_id: int = -1
        self._grip_r_act_id: int = -1
        self._homing = False
        self._last_hud_t = 0.0
        self._is_connected = False

    @cached_property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        feats: dict[str, type | tuple[int, int, int]] = {
            f"{joint}.pos": float for joint in POTATO_ARM_SEED_JOINTS
        }
        if self.config.use_camera:
            feats["wrist"] = (self.config.camera_height, self.config.camera_width, 3)
            feats["front"] = (self.config.camera_height, self.config.camera_width, 3)
        return feats

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {f"{joint}.pos": float for joint in POTATO_ARM_SEED_JOINTS}

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def _apply_qpos_and_ctrl(self, q5: np.ndarray) -> None:
        assert self.data is not None
        for i in range(4):
            self.data.qpos[self._arm_qpos_adrs[i]] = q5[i]
            self.data.qvel[self._arm_dof_adrs[i]] = 0.0
            self.data.ctrl[self._arm_act_ids[i]] = q5[i]
        g = float(np.clip(q5[4], GRIPPER_MIN, GRIPPER_MAX))
        self.data.qpos[self._grip_r_qpos_adr] = g
        self.data.qpos[self._grip_l_qpos_adr] = -g
        self.data.qvel[self._grip_r_dof_adr] = 0.0
        self.data.qvel[self._grip_l_dof_adr] = 0.0
        self.data.ctrl[self._grip_r_act_id] = g
        self.data.ctrl[self._grip_l_act_id] = -g

    @staticmethod
    def _sample_workspace_xy(avoid_xy: np.ndarray | None = None) -> np.ndarray:
        for _ in range(200):
            x = float(np.random.uniform(WORK_X_RANGE[0], WORK_X_RANGE[1]))
            y = float(np.random.uniform(WORK_Y_RANGE[0], WORK_Y_RANGE[1]))
            xy = np.array([x, y], dtype=np.float64)
            r = float(np.linalg.norm(xy - SHOULDER_XY))
            if not (WORK_R_RANGE[0] <= r <= WORK_R_RANGE[1]):
                continue
            if avoid_xy is not None and float(np.linalg.norm(xy - avoid_xy)) < MIN_OBJ_DIST:
                continue
            return xy
        # Fallback if rejection sampling ever exhausts attempts
        return CUBE_INIT_POS[:2].copy() if avoid_xy is None else TARGET_INIT_POS[:2].copy()

    def _reset_objects(self) -> None:
        if self.data is None:
            return
        target_pos = TARGET_INIT_POS.copy()
        cube_pos = CUBE_INIT_POS.copy()

        if self.config.randomize_target:
            target_pos[:2] = self._sample_workspace_xy()

        if self.config.randomize_cube:
            cube_pos[:2] = self._sample_workspace_xy(avoid_xy=target_pos[:2])
        elif self.config.randomize_target and float(np.linalg.norm(target_pos[:2] - cube_pos[:2])) < MIN_OBJ_DIST:
            target_pos[:2] = self._sample_workspace_xy(avoid_xy=cube_pos[:2])

        if self._target_mocap_id >= 0:
            self.data.mocap_pos[self._target_mocap_id] = target_pos
            self.data.mocap_quat[self._target_mocap_id] = [1.0, 0.0, 0.0, 0.0]

        if self._cube_qpos_adr >= 0:
            self.data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3] = cube_pos
            self.data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            if self._cube_dof_adr >= 0:
                self.data.qvel[self._cube_dof_adr : self._cube_dof_adr + 6] = 0.0

    def reset_env(self) -> None:
        """Immediately reset arm + gripper to HOME_QPOS, cube, and target cup."""
        if self.model is None or self.data is None:
            return
        self._homing = False
        self._target_ctrl = HOME_QPOS.copy()
        self._smoothed_ctrl = HOME_QPOS.copy()
        self._apply_qpos_and_ctrl(HOME_QPOS)
        self._reset_objects()
        mujoco.mj_forward(self.model, self.data)
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()

    def connect(self, calibrate: bool = True) -> None:
        xml_path = Path(self.config.xml_path)
        if not xml_path.exists():
            raise FileNotFoundError(f"Arduino arm (with gripper) MJCF file not found: {xml_path}")
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_center")
        self._ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wrist_right")
        self._base_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "dof_shoulder")

        arm_names = POTATO_ARM_SEED_JOINTS[:4]
        self._arm_qpos_adrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)])
            for j in arm_names
        ]
        self._arm_dof_adrs = [
            int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)])
            for j in arm_names
        ]
        self._arm_act_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, j)) for j in arm_names
        ]

        jl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "dof_gripper_left_1")
        jr = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "dof_gripper_right_1")
        self._grip_l_qpos_adr = int(self.model.jnt_qposadr[jl])
        self._grip_r_qpos_adr = int(self.model.jnt_qposadr[jr])
        self._grip_l_dof_adr = int(self.model.jnt_dofadr[jl])
        self._grip_r_dof_adr = int(self.model.jnt_dofadr[jr])
        self._grip_l_act_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "dof_gripper_left_1"))
        self._grip_r_act_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "dof_gripper_right_1"))

        cube_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
        if cube_jnt >= 0:
            self._cube_qpos_adr = int(self.model.jnt_qposadr[cube_jnt])
            self._cube_dof_adr = int(self.model.jnt_dofadr[cube_jnt])

        target_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_cup")
        if target_body >= 0:
            self._target_mocap_id = int(self.model.body_mocapid[target_body])

        self._target_ctrl = HOME_QPOS.copy()
        self._smoothed_ctrl = HOME_QPOS.copy()
        self._apply_qpos_and_ctrl(HOME_QPOS)
        self._reset_objects()
        mujoco.mj_forward(self.model, self.data)
        self._base_axis_sign = 1.0 if float(self.data.xaxis[self._base_joint_id][2]) >= 0.0 else -1.0

        if self.config.use_camera:
            self.renderer = mujoco.Renderer(
                self.model,
                height=self.config.camera_height,
                width=self.config.camera_width,
            )

        if self.config.show_viewer:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            if self.config.show_hud and self.config.use_camera:
                j_ranges = [
                    (float(self.model.actuator_ctrlrange[aid][0]), float(self.model.actuator_ctrlrange[aid][1]))
                    for aid in self._arm_act_ids
                ] + [(GRIPPER_MIN, GRIPPER_MAX)]
                self.hud = MuJoCoSidebarHUD(
                    POTATO_ARM_SEED_JOINTS,
                    j_ranges,
                    height=self.config.camera_height,
                    width=self.config.camera_width,
                    camera_names=("wrist", "front"),
                )
                self.hud.start()
        self._is_connected = True

    def set_hud_status(self, text: str, mode: int = 0) -> None:
        if self.hud is not None:
            self.hud.set_status(text, mode)

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def _current_q5(self) -> list[float]:
        assert self.data is not None
        vals = [float(self.data.qpos[adr]) for adr in self._arm_qpos_adrs]
        g = 0.5 * (float(self.data.qpos[self._grip_r_qpos_adr]) - float(self.data.qpos[self._grip_l_qpos_adr]))
        vals.append(g)
        return vals

    def get_observation(self) -> dict[str, Any]:
        if not self._is_connected or self.data is None or self.model is None:
            raise RuntimeError("PotatoArmSeed is not connected.")
        q5 = self._current_q5()
        obs: dict[str, Any] = {
            f"{joint}.pos": q5[i] for i, joint in enumerate(POTATO_ARM_SEED_JOINTS)
        }
        if self.config.use_camera and self.renderer is not None:
            self.renderer.update_scene(self.data, camera="wrist")
            wrist_rgb = self.renderer.render()
            self.renderer.update_scene(self.data, camera="front")
            front_rgb = self.renderer.render()
            obs["wrist"] = wrist_rgb
            obs["front"] = front_rgb
            if self.hud is not None:
                self.hud.update([wrist_rgb, front_rgb], q5)
                self._last_hud_t = time.perf_counter()
        return obs

    def _solve_decoupled_ik(
        self,
        cmd_fwd: float,
        cmd_left: float,
        cmd_up: float,
        cur_q: np.ndarray,
    ) -> np.ndarray:
        assert self.model is not None and self.data is not None

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        if self._ee_site_id >= 0:
            mujoco.mj_jacSite(self.model, self.data, jacp, None, self._ee_site_id)
            ee_pos = self.data.site_xpos[self._ee_site_id]
        else:
            mujoco.mj_jacBody(self.model, self.data, jacp, None, self._ee_body_id)
            ee_pos = self.data.xpos[self._ee_body_id]

        # At dof_shoulder = 0, arm faces world -Y (angle = -pi/2)
        theta = -0.5 * np.pi + self._base_axis_sign * float(cur_q[0])
        u_r = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=np.float64)
        u_t = np.array([-np.sin(theta), np.cos(theta), 0.0], dtype=np.float64)

        base_anchor = self.data.xanchor[self._base_joint_id]
        r_signed = float(np.dot(ee_pos - base_anchor, u_r))

        scale = 1.1
        if self.config.control_mode == "polar":
            # Positive cmd_left -> CCW yaw (+u_t) -> multiply by _base_axis_sign
            dq_base = self._base_axis_sign * cmd_left * 20.0
            v_r = cmd_fwd * scale
            v_z = cmd_up * scale
        else:
            dx_world = np.array([cmd_left * scale, -cmd_fwd * scale, cmd_up * scale], dtype=np.float64)
            v_r = float(np.dot(dx_world, u_r))
            v_t = float(np.dot(dx_world, u_t))
            v_z = float(dx_world[2])
            dq_base = self._base_axis_sign * (v_t / max(r_signed, 0.045))

        if r_signed <= 0.018 and v_r < 0.0:
            v_r = 0.0

        lo0, hi0 = self.model.actuator_ctrlrange[self._arm_act_ids[0]]
        if (cur_q[0] <= lo0 + 0.02 and dq_base < 0.0) or (cur_q[0] >= hi0 - 0.02 and dq_base > 0.0):
            dq_base = 0.0
        dq_base = float(np.clip(dq_base, -0.15, 0.15))

        j_arm = jacp[:, self._arm_dof_adrs[1:3]]
        j_rz = np.vstack([u_r @ j_arm, j_arm[2, :]])
        target_rz = np.array([v_r, v_z], dtype=np.float64)

        active = np.ones(2, dtype=bool)
        margin = 0.025
        damping = 0.012
        dq_planar = np.zeros(2, dtype=np.float64)

        for _ in range(2):
            w_eff = active.astype(np.float64)
            jw = j_rz * w_eff[None, :]
            a = jw @ j_rz.T + (damping**2) * np.eye(2)
            dq_planar = (jw.T @ np.linalg.solve(a, target_rz)) * w_eff

            blocked = False
            for k in range(2):
                if not active[k]:
                    continue
                j_idx = k + 1
                lo, hi = self.model.actuator_ctrlrange[self._arm_act_ids[j_idx]]
                if (cur_q[j_idx] <= lo + margin and dq_planar[k] < 0.0) or (
                    cur_q[j_idx] >= hi - margin and dq_planar[k] > 0.0
                ):
                    active[k] = False
                    blocked = True
            if not blocked:
                break

        dq_planar = np.clip(dq_planar, -0.20, 0.20)
        return np.array([dq_base, dq_planar[0], dq_planar[1]], dtype=np.float64)

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self._is_connected or self.data is None or self.model is None:
            raise RuntimeError("PotatoArmSeed is not connected.")

        if "delta_x" in action or "delta_y" in action or "delta_z" in action:
            if float(action.get("reset_home", 0.0)) > 0.5:
                self._homing = True
                self._target_ctrl = HOME_QPOS.copy()
                self._reset_objects()
            elif float(action.get("reset_arm_only", 0.0)) > 0.5:
                self._homing = True
                self._target_ctrl = HOME_QPOS.copy()
            else:
                cur_q = np.array(self._current_q5(), dtype=np.float64)

                cmd_fwd = float(action.get("delta_x", 0.0))
                cmd_left = float(action.get("delta_y", 0.0))
                cmd_up = float(action.get("delta_z", 0.0))
                # LB/LT -> wrist pitch; RB/RT & A -> gripper open/close
                d_wflex = float(action.get("delta_wrist_flex", 0.0)) * 1.5
                d_grip = float(action.get("delta_gripper", 0.0)) * 0.04  # ~1.2 mm/frame
                grip_toggle = float(action.get("gripper_toggle", 0.0)) > 0.5

                has_move = abs(cmd_fwd) > 1e-6 or abs(cmd_left) > 1e-6 or abs(cmd_up) > 1e-6
                has_user_input = has_move or abs(d_wflex) > 1e-6 or abs(d_grip) > 1e-6 or grip_toggle
                if has_user_input:
                    self._homing = False

                if self._homing:
                    self._target_ctrl = HOME_QPOS.copy()
                    if float(np.max(np.abs(cur_q[:4] - HOME_QPOS[:4]))) < 0.02:
                        self._homing = False
                else:
                    if has_move:
                        dq = self._solve_decoupled_ik(cmd_fwd, cmd_left, cmd_up, cur_q)
                        self._target_ctrl[:3] = cur_q[:3] + dq
                    # When idle, HOLD _target_ctrl constant (do NOT overwrite with sagged cur_q, which causes gravity droop!)

                    if abs(d_wflex) > 1e-6:
                        self._target_ctrl[3] += d_wflex

                    if grip_toggle:
                        self._target_ctrl[4] = GRIPPER_MIN if self._target_ctrl[4] > 0.006 else GRIPPER_MAX
                    elif abs(d_grip) > 1e-6:
                        self._target_ctrl[4] += d_grip

            for i in range(4):
                lo, hi = self.model.actuator_ctrlrange[self._arm_act_ids[i]]
                self._target_ctrl[i] = float(np.clip(self._target_ctrl[i], lo, hi))
            self._target_ctrl[4] = float(np.clip(self._target_ctrl[4], GRIPPER_MIN, GRIPPER_MAX))
        else:
            for i in range(4):
                key = f"{POTATO_ARM_SEED_JOINTS[i]}.pos"
                if key in action:
                    lo, hi = self.model.actuator_ctrlrange[self._arm_act_ids[i]]
                    self._target_ctrl[i] = float(np.clip(float(action[key]), lo, hi))
            if "dof_gripper.pos" in action:
                self._target_ctrl[4] = float(np.clip(float(action["dof_gripper.pos"]), GRIPPER_MIN, GRIPPER_MAX))

        alpha = 0.80
        self._smoothed_ctrl = (1.0 - alpha) * self._smoothed_ctrl + alpha * self._target_ctrl
        for i in range(4):
            self.data.ctrl[self._arm_act_ids[i]] = self._smoothed_ctrl[i]
        g = float(self._smoothed_ctrl[4])
        self.data.ctrl[self._grip_r_act_id] = g
        self.data.ctrl[self._grip_l_act_id] = -g

        for _ in range(self.config.n_sim_steps):
            mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise KeyboardInterrupt("MuJoCo viewer closed by user.")
            self.viewer.sync()

        if self.hud is not None and self.renderer is not None:
            now = time.perf_counter()
            if now - self._last_hud_t >= 0.065:
                self.renderer.update_scene(self.data, camera="wrist")
                wrist_rgb = self.renderer.render()
                self.renderer.update_scene(self.data, camera="front")
                front_rgb = self.renderer.render()
                self.hud.update([wrist_rgb, front_rgb], self._current_q5())
                self._last_hud_t = now

        return {f"{joint}.pos": float(self._target_ctrl[i]) for i, joint in enumerate(POTATO_ARM_SEED_JOINTS)}

    def disconnect(self) -> None:
        if self.hud is not None:
            self.hud.close()
            self.hud = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        self._is_connected = False
