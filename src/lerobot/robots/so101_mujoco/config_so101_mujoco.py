from dataclasses import dataclass

from ..config import RobotConfig


@RobotConfig.register_subclass("so101_mujoco")
@dataclass
class SO101MujocoConfig(RobotConfig):
    """Configuration for the SO-101 MuJoCo simulated robot."""

    xml_path: str = "assets/so101_repo/Simulation/SO101/scene_fast.xml"
    show_viewer: bool = True
    n_sim_steps: int = 8
