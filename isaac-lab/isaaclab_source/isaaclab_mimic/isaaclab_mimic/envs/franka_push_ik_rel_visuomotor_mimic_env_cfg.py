# Copyright (c) 2024-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.push.config.franka.ik_rel_visuomotor_env_cfg import (
    FrankaCubePushEnvCfg,
)


@configclass
class FrankaCubePushIKRelVisuomotorMimicEnvCfg(FrankaCubePushEnvCfg, MimicEnvCfg):
    """Same Mimic subtask/datagen configuration as the state-based push Mimic env
    (franka_push_ik_rel_mimic_env_cfg.py), just built on top of the visuomotor
    (camera-equipped, privileged-state-free) env config instead, so generated demos carry
    wrist_cam/table_cam renders. Inherits from the visuomotor env cfg directly (not from
    the state-based Mimic cfg) to avoid diamond inheritance through the shared env cfg base.
    """

    def __post_init__(self):
        # post init of parents
        super().__post_init__()

        # Override the existing values
        self.datagen_config.name = "demo_src_push_isaac_lab_task_D0"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = True
        self.datagen_config.generation_num_trials = 10
        self.datagen_config.generation_select_src_per_subtask = True
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True
        self.datagen_config.generation_relative = True
        self.datagen_config.max_num_failures = 25
        self.datagen_config.seed = 1

        # Subtask configuration for the push task: grasp the cube, then carry/push it to the goal.
        subtask_configs = []
        subtask_configs.append(
            SubTaskConfig(
                object_ref="object",
                subtask_term_signal="grasp",
                subtask_term_offset_range=(10, 20),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 3},
                action_noise=0.03,
                num_interpolation_steps=5,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Grasp the cube",
                next_subtask_description="Carry the cube to the goal marker",
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                object_ref="object",
                subtask_term_signal=None,
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 3},
                action_noise=0.03,
                num_interpolation_steps=5,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Carry the cube to the goal marker",
            )
        )
        self.subtask_configs["franka"] = subtask_configs
