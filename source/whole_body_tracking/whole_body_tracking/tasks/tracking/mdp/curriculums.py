from __future__ import annotations

from typing import Sequence

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase


class terrain_level_curriculum(ManagerTermBase):
    """Curriculum that upgrades terrain level by timeout performance + cooldown."""

    def __init__(self, cfg: CurriculumTermCfg, env):
        super().__init__(cfg, env)
        self._last_level: int | None = None
        self._last_upgrade_iter: int | None = None

    def __call__(
        self,
        env,
        env_ids: Sequence[int],
        timeout_threshold: float = 0.5,
        cooldown_iters: int = 500,
        initial_level: int = 0,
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

        # always enforce initial level at startup before enough episode statistics exist
        init_level = max(0, min(int(initial_level), max_level))
        current_level_cfg = terrain.cfg.max_init_terrain_level
        if current_level_cfg is None:
            current_level = init_level
        else:
            current_level = max(0, min(int(current_level_cfg), max_level))
        if self._last_level is None:
            current_level = init_level
            terrain.cfg.max_init_terrain_level = current_level
            self._last_level = current_level
            print(
                f"[INFO] Terrain curriculum level initialized: {current_level} "
                f"(learning_iteration={int(learning_iter)})"
            )
        elif int(self._last_level) != int(current_level):
            self._last_level = int(current_level)

        timeout_rate_raw = getattr(env, "episode_timeout_rate", None)
        if timeout_rate_raw is None:
            timeout_rate = None
        else:
            try:
                timeout_rate = float(timeout_rate_raw)
            except (TypeError, ValueError):
                timeout_rate = None
        upgrade_ready = (
            timeout_rate is not None
            and timeout_rate > float(timeout_threshold)
            and (
                self._last_upgrade_iter is None
                or int(learning_iter) - int(self._last_upgrade_iter) >= int(cooldown_iters)
            )
        )

        if upgrade_ready and current_level < max_level:
            old_level = int(current_level)
            new_level = old_level + 1
            terrain.cfg.max_init_terrain_level = int(new_level)
            self._last_level = int(new_level)
            self._last_upgrade_iter = int(learning_iter)
            print(
                f"[INFO] Terrain curriculum level updated: {old_level} -> {new_level} "
                f"(learning_iteration={int(learning_iter)}, "
                f"Episode_Termination/time_out={timeout_rate:.4f}, cooldown_iters={int(cooldown_iters)})"
            )
            current_level = new_level

        return {
            "learning_iteration": int(learning_iter),
            "max_level": int(current_level),
        }
