# Copyright (c) 2024-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
from collections.abc import Sequence

from .franka_stack_ik_rel_mimic_env import FrankaCubeStackIKRelMimicEnv


class FrankaCubePushIKRelMimicEnv(FrankaCubeStackIKRelMimicEnv):
    """
    Isaac Lab Mimic environment wrapper class for the Franka Cube Push IK Rel env.

    Reuses FrankaCubeStackIKRelMimicEnv's pose/action conversion logic as-is -- it's generic to any
    single-arm Franka IK-relative task, not stack-specific -- and only overrides the subtask signal
    lookup, since this task has a different (simpler) subtask structure than Stack.
    """

    def get_subtask_term_signals(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        if env_ids is None:
            env_ids = slice(None)

        signals = dict()
        subtask_terms = self.obs_buf["subtask_terms"]
        signals["grasp"] = subtask_terms["grasp"][env_ids]
        # final subtask (carrying/pushing the cube to the goal) has no termination signal of its own
        return signals
