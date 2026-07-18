# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
import os

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

##
# Joint Position Control
##

gym.register(
    id="Isaac-Push-Cube-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:FrankaCubePushEnvCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Push-Cube-Franka-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:FrankaCubePushEnvCfg_PLAY",
    },
    disable_env_checker=True,
)

##
# Inverse Kinematics - Relative Pose Control
##

gym.register(
    id="Isaac-Push-Cube-Franka-IK-Rel-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ik_rel_env_cfg:FrankaCubePushEnvCfg",
        "robomimic_bc_cfg_entry_point": os.path.join(agents.__path__[0], "robomimic/bc.json"),
        "robomimic_bc_rnn_cfg_entry_point": os.path.join(agents.__path__[0], "robomimic/bc_rnn.json"),
        "robomimic_bc_gripper_cfg_entry_point": os.path.join(agents.__path__[0], "robomimic/bc_gripper.json"),
        "robomimic_bc_gripper_distonly_cfg_entry_point": os.path.join(
            agents.__path__[0], "robomimic/bc_gripper_distonly.json"
        ),
        "robomimic_bc_gripper_rnn_cfg_entry_point": os.path.join(
            agents.__path__[0], "robomimic/bc_gripper_rnn.json"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Push-Cube-Franka-IK-Rel-Visuomotor-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ik_rel_visuomotor_env_cfg:FrankaCubePushEnvCfg",
        "robomimic_bc_cfg_entry_point": os.path.join(agents.__path__[0], "robomimic/bc_visuomotor.json"),
        "robomimic_bc_poseonly_cfg_entry_point": os.path.join(
            agents.__path__[0], "robomimic/bc_visuomotor_poseonly.json"
        ),
        "robomimic_bc_gripperonly_cfg_entry_point": os.path.join(
            agents.__path__[0], "robomimic/bc_visuomotor_gripperonly.json"
        ),
    },
    disable_env_checker=True,
)
