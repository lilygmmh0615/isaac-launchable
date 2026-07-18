# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to activate certain terminations for the push task.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_reached_goal(
    env: ManagerBasedRLEnv,
    goal_pos: tuple[float, float],
    xy_threshold: float = 0.05,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Termination condition for the object reaching the fixed goal spot on the table.

    Only the flat (x, y) distance is checked -- there is no height component to this task.

    Args:
        env: The environment.
        goal_pos: The (x, y) goal position, in each env's local frame.
        xy_threshold: The flat distance below which the object counts as "at the goal".
        object_cfg: The object configuration. Defaults to SceneEntityCfg("object").
    """
    object: RigidObject = env.scene[object_cfg.name]
    goal_xy = torch.tensor(goal_pos, dtype=torch.float32, device=env.device) + env.scene.env_origins[:, :2]
    distance = torch.norm(object.data.root_pos_w[:, :2] - goal_xy, dim=1)
    return distance < xy_threshold
