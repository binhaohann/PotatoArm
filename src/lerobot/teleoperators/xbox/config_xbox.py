from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("xbox")
@dataclass
class XboxConfig(TeleoperatorConfig):
    """Xbox controller configuration for teleoperation."""

    deadzone: float = 0.15
    linear_speed: float = 0.0045
    wrist_speed: float = 0.02
    gripper_speed: float = 0.03
    precision_scale: float = 0.35
