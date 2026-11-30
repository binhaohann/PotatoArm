from dataclasses import dataclass

from ..config import RobotConfig


@RobotConfig.register_subclass("PotatoArm_Seed")
@dataclass
class PotatoArmSeedConfig(RobotConfig):
    """Configuration for the PotatoArm_Seed MuJoCo simulated robot."""

    xml_path: str = "assets/PotatoArm_Seed/scene.xml"
    show_viewer: bool = True
    n_sim_steps: int = 8
    control_mode: str = "polar"  # "polar" (arc yaw + radial reach) or "cartesian" (world XY)
    use_camera: bool = True
    show_hud: bool = True
    camera_width: int = 160
    camera_height: int = 120
    randomize_cube: bool = True
    randomize_target: bool = True
