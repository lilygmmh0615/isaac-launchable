# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.push import mdp

from . import ik_rel_env_cfg


@configclass
class FrankaCubePushEnvCfg(ik_rel_env_cfg.FrankaCubePushEnvCfg):
    """Push task using only real-hardware-legitimate observations: proprioception
    (joint_pos/joint_vel/eef_pos/eef_quat, all directly measured or derived from forward
    kinematics on real hardware) plus two cameras. The privileged simulator-only object/goal
    tracking terms (object_position, object_to_goal_distance, eef_object_distance) are
    dropped entirely -- a real robot has no such sensor, only cameras.
    """

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Wrist-mounted (eye-in-hand) camera, rigidly attached to the hand link -- good for
        # close-up grasp precision but can lose the cube from view or get occluded by the
        # gripper right before contact.
        self.scene.wrist_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam",
            update_period=0.0,
            height=84,
            width=84,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 2)
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.13, 0.0, -0.15), rot=(-0.70614, 0.03701, 0.03701, -0.70614), convention="ros"
            ),
        )

        # Fixed table-view camera, giving a consistent global view of the whole workspace
        # (cube + goal marker) regardless of where the wrist happens to be pointed.
        self.scene.table_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/table_cam",
            update_period=0.0,
            height=84,
            width=84,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 4)
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(1.1, 0.1, 0.7), rot=(0.35355, -0.61237, -0.61237, 0.35355), convention="ros"
            ),
        )

        # An extra render pass after reset so the first frame of every episode reflects
        # the post-reset scene, not stale pre-reset pixels -- important for Mimic-generated
        # demos where the very first observation of every episode gets recorded.
        self.rerender_on_reset = True
        self.sim.render.antialiasing_mode = "OFF"

        # Add the cameras as policy observations.
        self.observations.policy.wrist_cam = ObsTerm(
            func=mdp.image, params={"sensor_cfg": SceneEntityCfg("wrist_cam"), "data_type": "rgb", "normalize": False}
        )
        self.observations.policy.table_cam = ObsTerm(
            func=mdp.image, params={"sensor_cfg": SceneEntityCfg("table_cam"), "data_type": "rgb", "normalize": False}
        )

        # robomimic play.py/robust_eval.py auto-normalize any image_obs_list entries.
        self.image_obs_list = ["wrist_cam", "table_cam"]

        # Drop the privileged, sim-only object/goal tracking terms -- no real sensor
        # provides these directly; the cameras above are what stand in for them.
        self.observations.policy.object_position = None
        self.observations.policy.object_to_goal_distance = None
        self.observations.policy.eef_object_distance = None


@configclass
class FrankaCubePushEnvCfg_PLAY(FrankaCubePushEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False
