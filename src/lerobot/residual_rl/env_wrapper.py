"""Residual RL environment wrapper for PotatoArm_Seed pick-into-cup task.

Provides:
- Pure-vision Actor observation: [visual_feat(384), q(5), dq(5), a_act(5), chunk_phase(1)] = 400D
  (usable identically at deployment without any privileged state!)
- Privileged Critic state: [q(5), dq(5), a_act(5), ee_pos(3), ee_vel(3), cube_pos(3), cube_vel(3),
  target_pos(3), ee_to_cube(3), cube_to_target(3), is_lifted(1), chunk_phase(1)] = 38D
  (training-only Asymmetric Critic input for fast, accurate Q-value learning!)
- Bounded residual action execution: a_exec = clip(a_act + residual_action * residual_scale, lo, hi)
- Potential-based + staged precision reward tailored for 8mm red cylinder into 10.5mm green cup.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from lerobot.robots.PotatoArm_Seed import PotatoArmSeed, PotatoArmSeedConfig
from lerobot.robots.PotatoArm_Seed.PotatoArm_Seed import (
    GRIPPER_MAX,
    GRIPPER_MIN,
    POTATO_ARM_SEED_JOINTS,
)
from lerobot.world_model.collect_wm_data import check_cube_in_cup
from lerobot.world_model.dynamics_model import FLOOR_Z

from .feature_extractor import FrozenACTFeatureExtractor


@dataclass
class ResidualEnvConfig:
    xml_path: str = "assets/PotatoArm_Seed/scene.xml"
    max_steps: int = 340
    # Max residual offset per joint: ±0.10 rad for 4 arm joints, ±0.0045 m for gripper
    arm_residual_scale: float = 0.10
    gripper_residual_scale: float = 0.0045
    show_viewer: bool = False
    randomize_cube: bool = True
    randomize_target: bool = True
    settle_steps: int = 12
    # Reward weights
    w_approach_delta: float = 18.0
    w_lift_bonus: float = 1.5
    w_transport_delta: float = 35.0
    w_cup_precision: float = 0.25
    w_success_bonus: float = 15.0
    w_table_pen: float = 0.4
    w_action_pen: float = 0.015


class PotatoArmResidualEnv:
    """Gym-like environment where agent outputs normalized residual actions in [-1, 1]^5."""

    def __init__(
        self,
        act_extractor: FrozenACTFeatureExtractor,
        config: ResidualEnvConfig | None = None,
    ):
        self.cfg = config or ResidualEnvConfig()
        self.act = act_extractor

        robot_cfg = PotatoArmSeedConfig(
            xml_path=self.cfg.xml_path,
            show_viewer=self.cfg.show_viewer,
            show_hud=False,
            use_camera=True,
            camera_width=160,
            camera_height=120,
            randomize_cube=self.cfg.randomize_cube,
            randomize_target=self.cfg.randomize_target,
        )
        self.robot = PotatoArmSeed(robot_cfg)
        self.robot.connect()

        self.ctrl_lo = np.array(
            [self.robot.model.actuator_ctrlrange[aid][0] for aid in self.robot._arm_act_ids] + [GRIPPER_MIN],
            dtype=np.float32,
        )
        self.ctrl_hi = np.array(
            [self.robot.model.actuator_ctrlrange[aid][1] for aid in self.robot._arm_act_ids] + [GRIPPER_MAX],
            dtype=np.float32,
        )
        self.residual_scale = np.array(
            [
                self.cfg.arm_residual_scale,
                self.cfg.arm_residual_scale,
                self.cfg.arm_residual_scale,
                self.cfg.arm_residual_scale,
                self.cfg.gripper_residual_scale,
            ],
            dtype=np.float32,
        )

        # Fixed feature dimensions
        self.action_dim = 5
        self.actor_obs_dim = self.act.visual_feat_dim + 5 + 5 + 5 + 1  # 384 + 16 = 400
        self.critic_state_dim = 38

        # Episode tracking buffers
        self._step_count = 0
        self._settle_count = 0
        self._grasped_ever = False
        self._lift_bonus_given = False
        self._table_hits = 0
        self._min_cube_cup_xy = float("inf")

        self._prev_q = np.zeros(5, dtype=np.float32)
        self._prev_ee = np.zeros(3, dtype=np.float32)
        self._prev_cube = np.zeros(3, dtype=np.float32)
        self._target_pos = np.zeros(3, dtype=np.float32)
        self._cur_base_action = np.zeros(5, dtype=np.float32)

    def close(self) -> None:
        self.robot.disconnect()

    def _read_privileged(self) -> tuple[np.ndarray, np.ndarray]:
        ee = self.robot.data.site_xpos[self.robot._ee_site_id].copy().astype(np.float32)
        cube = self.robot.data.qpos[self.robot._cube_qpos_adr : self.robot._cube_qpos_adr + 3].copy().astype(
            np.float32
        )
        return ee, cube

    def _build_obs(
        self,
        obs: dict[str, Any],
        is_reset: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = np.array([obs[f"{j}.pos"] for j in POTATO_ARM_SEED_JOINTS], dtype=np.float32)
        ee, cube = self._read_privileged()

        if is_reset:
            self._prev_q = q.copy()
            self._prev_ee = ee.copy()
            self._prev_cube = cube.copy()

        dq = q - self._prev_q
        ee_vel = ee - self._prev_ee
        cube_vel = cube - self._prev_cube

        a_act, vis_feat, chunk_phase = self.act.get_base_action_and_features(obs)
        self._cur_base_action = a_act

        # Normalize low-dim proprioception gently so magnitudes match visual descriptors
        q_norm = np.array([q[0], q[1], q[2], q[3], q[4] * 80.0], dtype=np.float32)
        dq_norm = np.array([dq[0] * 10.0, dq[1] * 10.0, dq[2] * 10.0, dq[3] * 10.0, dq[4] * 400.0], dtype=np.float32)
        a_norm = np.array([a_act[0], a_act[1], a_act[2], a_act[3], a_act[4] * 80.0], dtype=np.float32)

        actor_obs = np.concatenate(
            [vis_feat, q_norm, dq_norm, a_norm, np.array([chunk_phase], dtype=np.float32)],
            axis=0,
        ).astype(np.float32)

        ee_to_cube = (ee - cube) * 10.0
        cube_to_target = (cube - self._target_pos) * 10.0
        is_lifted = np.array([1.0 if cube[2] > FLOOR_Z + 0.018 else 0.0], dtype=np.float32)

        critic_state = np.concatenate(
            [
                q_norm,
                dq_norm,
                a_norm,
                ee * 10.0,
                ee_vel * 50.0,
                cube * 10.0,
                cube_vel * 50.0,
                self._target_pos * 10.0,
                ee_to_cube,
                cube_to_target,
                is_lifted,
                np.array([chunk_phase], dtype=np.float32),
            ],
            axis=0,
        ).astype(np.float32)

        return actor_obs, critic_state, a_act

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        if seed is not None:
            np.random.seed(seed)
        self.robot.reset_env()
        self.act.reset()

        self._step_count = 0
        self._settle_count = 0
        self._grasped_ever = False
        self._lift_bonus_given = False
        self._table_hits = 0
        self._min_cube_cup_xy = float("inf")
        self._target_pos = self.robot.data.mocap_pos[self.robot._target_mocap_id].copy().astype(np.float32)

        obs = self.robot.get_observation()
        actor_obs, critic_state, _ = self._build_obs(obs, is_reset=True)
        return actor_obs, critic_state, {"target_pos": self._target_pos.copy()}

    def step(
        self, residual_action: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute `a_act + clip(residual_action, -1, 1) * residual_scale` in MuJoCo."""
        res_clipped = np.clip(np.asarray(residual_action, dtype=np.float32), -1.0, 1.0)
        a_exec = np.clip(
            self._cur_base_action + res_clipped * self.residual_scale,
            self.ctrl_lo,
            self.ctrl_hi,
        )

        # Record pre-step distances for potential-based progress shaping
        ee_before, cube_before = self._read_privileged()
        dist_ee_cube_before = float(np.linalg.norm(ee_before - cube_before))
        dist_cube_cup_xy_before = float(np.linalg.norm(cube_before[:2] - self._target_pos[:2]))

        # Step MuJoCo
        q_before = np.array(self.robot._current_q5(), dtype=np.float32)
        act_dict = {f"{j}.pos": float(a_exec[i]) for i, j in enumerate(POTATO_ARM_SEED_JOINTS)}
        self.robot.send_action(act_dict)
        self._step_count += 1

        # Update prev buffers with pre-step state before reading post-step observation
        self._prev_q = q_before
        self._prev_ee = ee_before
        self._prev_cube = cube_before

        obs_after = self.robot.get_observation()
        ee_after, cube_after = self._read_privileged()
        dist_ee_cube_after = float(np.linalg.norm(ee_after - cube_after))
        dist_cube_cup_xy_after = float(np.linalg.norm(cube_after[:2] - self._target_pos[:2]))

        self._min_cube_cup_xy = min(self._min_cube_cup_xy, dist_cube_cup_xy_after)
        is_lifted = cube_after[2] > FLOOR_Z + 0.020
        if is_lifted:
            self._grasped_ever = True

        # --- Compute dense + sparse precision reward ---
        reward = 0.0

        # 1. Approach shaping (only before lifting)
        if not is_lifted:
            reward += self.cfg.w_approach_delta * (dist_ee_cube_before - dist_ee_cube_after)

        # 2. One-time lift milestone bonus + transport shaping toward 2.5mm cup center
        if is_lifted:
            if not self._lift_bonus_given:
                reward += self.cfg.w_lift_bonus
                self._lift_bonus_given = True
            reward += self.cfg.w_transport_delta * (dist_cube_cup_xy_before - dist_cube_cup_xy_after)
            # Continuous precision bonus when hovering directly over the 10.5mm-radius cup
            if dist_cube_cup_xy_after < 0.015:
                reward += self.cfg.w_cup_precision * float(np.exp(-((dist_cube_cup_xy_after / 0.006) ** 2)))

        # 3. Safety & minimal-intervention residual regularization
        if ee_after[2] < FLOOR_Z + 0.005:
            reward -= self.cfg.w_table_pen
            self._table_hits += 1
        reward -= self.cfg.w_action_pen * float(np.mean(res_clipped * res_clipped))

        # 4. Success termination check (cube settled inside green cup)
        terminated = False
        success = False
        if check_cube_in_cup(cube_after, self._target_pos):
            self._settle_count += 1
            reward += 0.3  # Reward staying settled inside cup
            if self._settle_count >= self.cfg.settle_steps:
                reward += self.cfg.w_success_bonus
                terminated = True
                success = True
        else:
            self._settle_count = 0

        truncated = (not terminated) and (self._step_count >= self.cfg.max_steps)

        next_actor_obs, next_critic_state, _ = self._build_obs(obs_after, is_reset=False)
        info = {
            "success": success,
            "grasped": self._grasped_ever,
            "cube_cup_xy_mm": dist_cube_cup_xy_after * 1000.0,
            "min_cube_cup_xy_mm": self._min_cube_cup_xy * 1000.0,
            "table_hits": self._table_hits,
            "step": self._step_count,
            "residual_l2": float(np.linalg.norm(res_clipped)),
        }
        return next_actor_obs, next_critic_state, float(reward), terminated, truncated, info
