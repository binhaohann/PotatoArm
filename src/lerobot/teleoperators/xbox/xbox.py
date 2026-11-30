from typing import Any

import pygame

from ..teleoperator import Teleoperator
from .config_xbox import XboxConfig


class XboxTeleop(Teleoperator):
    """Intuitive Xbox Series X controller teleoperator."""

    config_class = XboxConfig
    name = "xbox"

    def __init__(self, config: XboxConfig):
        super().__init__(config)
        self.config = config
        self.joystick: pygame.joystick.JoystickType | None = None
        self._is_connected = False
        self._prev_a = False
        self._prev_b = False
        self._prev_x = False
        self._prev_hat_x = 0
        self._pending_exit_early = False
        self._pending_rerecord = False
        self._pending_toggle_pause = False

    @property
    def action_features(self) -> dict[str, type]:
        return {
            "delta_x": float,
            "delta_y": float,
            "delta_z": float,
            "delta_wrist_flex": float,
            "delta_wrist_roll": float,
            "delta_gripper": float,
            "gripper_toggle": float,
            "reset_home": float,
            "reset_arm_only": float,
        }

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No Xbox/gamepad controller detected.")
        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()
        self._is_connected = True
        print(f"Connected Xbox controller: {self.joystick.get_name()}")
        print("SO-101 Xbox Controls:")
        print("  Left Stick         : Move end-effector (polar arc / radial)")
        print("  Right Stick Up/Dn  : Move end-effector Z (up / down)")
        print("  D-Pad Right / Left : Save episode / Discard & re-record (during record)")
        print("  LT / LB            : Wrist pitch up / down")
        print("  RB / RT            : Gripper open / close")
        print("  A button           : Reset arm to Home AND reset cube")
        print("  X button           : Reset arm to Home (keep cube)")
        print("  B button           : Pause / Resume recording (lerobot-record only)")

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def _axis(self, idx: int) -> float:
        if self.joystick is None or idx >= self.joystick.get_numaxes():
            return 0.0
        val = float(self.joystick.get_axis(idx))
        if abs(val) < self.config.deadzone:
            return 0.0
        # Smooth quadratic curve for fine millimeter precision near center
        sign = 1.0 if val > 0 else -1.0
        scaled = (abs(val) - self.config.deadzone) / (1.0 - self.config.deadzone)
        return sign * (scaled**2.0)

    def _btn(self, idx: int) -> bool:
        if self.joystick is None or idx >= self.joystick.get_numbuttons():
            return False
        return bool(self.joystick.get_button(idx))

    def get_action(self) -> dict[str, Any]:
        if not self._is_connected or self.joystick is None:
            raise RuntimeError("XboxTeleop is not connected.")

        pygame.event.pump()

        # Left stick: axis 1 (forward/back -> X), axis 0 (left/right -> Y)
        dx = -self._axis(1) * self.config.linear_speed
        dy = -self._axis(0) * self.config.linear_speed

        # D-Pad: Right = save & finish episode, Left = discard & re-record; Up/Down unused
        if self.joystick.get_numhats() > 0:
            hat_x, _ = self.joystick.get_hat(0)
            if hat_x == 1 and self._prev_hat_x != 1:
                self._pending_exit_early = True
            elif hat_x == -1 and self._prev_hat_x != -1:
                self._pending_rerecord = True
            self._prev_hat_x = hat_x

        # Right stick: axis 3 (up/down -> Z), axis 2 (left/right -> wrist_roll)
        dz = -self._axis(3) * self.config.linear_speed
        d_wrist_roll = self._axis(2) * self.config.wrist_speed

        # LT (axis 4) / LB (button 4) -> wrist pitch up / down
        d_wrist_flex = 0.0
        if self._btn(4):
            d_wrist_flex -= self.config.wrist_speed

        # RB (button 5) / RT (axis 5) -> gripper open / close
        d_gripper = 0.0
        if self._btn(5):
            d_gripper += self.config.gripper_speed

        if self.joystick.get_numaxes() >= 6:
            lt = (float(self.joystick.get_axis(4)) + 1.0) * 0.5
            rt = (float(self.joystick.get_axis(5)) + 1.0) * 0.5
            if lt > 0.15:
                d_wrist_flex += lt * self.config.wrist_speed
            if rt > 0.15:
                d_gripper -= rt * self.config.gripper_speed

        # Edge-triggered:
        #   A (0) = reset arm + cube
        #   B (1) = toggle pause/resume (lerobot-record only; unused in teleop)
        #   X (2) = reset arm only (keep cube)
        a_now = self._btn(0)
        b_now = self._btn(1)
        x_now = self._btn(2)
        gripper_toggle = 0.0
        reset_home = 1.0 if (a_now and not self._prev_a) else 0.0
        reset_arm_only = 1.0 if (x_now and not self._prev_x) else 0.0
        if b_now and not self._prev_b:
            self._pending_toggle_pause = True
        self._prev_a = a_now
        self._prev_b = b_now
        self._prev_x = x_now

        return {
            "delta_x": dx,
            "delta_y": dy,
            "delta_z": dz,
            "delta_wrist_flex": d_wrist_flex,
            "delta_wrist_roll": d_wrist_roll,
            "delta_gripper": d_gripper,
            "gripper_toggle": gripper_toggle,
            "reset_home": reset_home,
            "reset_arm_only": reset_arm_only,
        }

    def consume_record_events(self) -> dict[str, bool]:
        ev = {
            "exit_early": self._pending_exit_early,
            "rerecord_episode": self._pending_rerecord,
            "toggle_pause": self._pending_toggle_pause,
        }
        self._pending_exit_early = False
        self._pending_rerecord = False
        self._pending_toggle_pause = False
        return ev

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        if self.joystick is not None:
            self.joystick.quit()
            self.joystick = None
        pygame.joystick.quit()
        pygame.quit()
        self._is_connected = False
