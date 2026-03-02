from __future__ import annotations

from typing import Sequence

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase


class terrain_level_curriculum(ManagerTermBase):
    """Curriculum that limits terrain levels based on learning iteration."""

    def __init__(self, cfg: CurriculumTermCfg, env):
        super().__init__(cfg, env)
        self._last_level: int | None = None

    def __call__(
        self,
        env,
        env_ids: Sequence[int],
        step_iters: int = 2500,
        max_level: int | None = None,
    ) -> dict[str, int] | None:
        terrain = getattr(env.scene, "terrain", None)
        if terrain is None or getattr(terrain, "terrain_origins", None) is None:
            return None

        num_rows = int(terrain.terrain_origins.shape[0])
        if num_rows <= 0:
            return None

        if max_level is None:
            max_level = num_rows - 1
        else:
            max_level = min(int(max_level), num_rows - 1)

        # derive learning iteration
        learning_iter = getattr(env, "learning_iteration", None)
        if learning_iter is None:
            num_steps_per_env = getattr(env, "num_steps_per_env", None)
            if num_steps_per_env is None or num_steps_per_env <= 0:
                learning_iter = int(getattr(env, "common_step_counter", 0))
            else:
                learning_iter = int(getattr(env, "common_step_counter", 0)) // int(num_steps_per_env)

        # compute allowed max level
        if step_iters <= 0:
            allowed_level = max_level
        else:
            allowed_level = min(max_level, int(learning_iter) // int(step_iters))

        # update terrain config for reset sampling
        if terrain.cfg.max_init_terrain_level != allowed_level:
            terrain.cfg.max_init_terrain_level = int(allowed_level)

        if self._last_level is None or self._last_level != int(allowed_level):
            print(
                f"[INFO] Terrain curriculum level updated: {self._last_level} -> {int(allowed_level)} "
                f"(learning_iteration={int(learning_iter)})"
            )
            self._last_level = int(allowed_level)

        return {"learning_iteration": int(learning_iter), "max_level": int(allowed_level)}
