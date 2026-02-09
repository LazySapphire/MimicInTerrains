from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable

import torch


@dataclass
class NaNGuardConfig:
    """Configuration for NaN/Inf guarding and reset behavior."""

    max_nan_resets_total: int = 20
    max_nan_resets_per_window: int = 5
    window_steps: int = 1000
    log_every: int = 1
    raise_on_excess: bool = True
    reset_on_nan: bool = True
    zero_actions_on_nan: bool = True
    log_first_event: bool = True

    @classmethod
    def from_env(cls) -> "NaNGuardConfig":
        return cls(
            max_nan_resets_total=int(os.getenv("WBT_NAN_MAX_TOTAL", "20")),
            max_nan_resets_per_window=int(os.getenv("WBT_NAN_MAX_WINDOW", "5")),
            window_steps=int(os.getenv("WBT_NAN_WINDOW_STEPS", "1000")),
            log_every=int(os.getenv("WBT_NAN_LOG_EVERY", "1")),
            raise_on_excess=os.getenv("WBT_NAN_RAISE", "1") not in ("0", "false", "False"),
            reset_on_nan=os.getenv("WBT_NAN_RESET", "1") not in ("0", "false", "False"),
            zero_actions_on_nan=os.getenv("WBT_NAN_ZERO_ACTION", "1") not in ("0", "false", "False"),
            log_first_event=os.getenv("WBT_NAN_LOG_FIRST", "1") not in ("0", "false", "False"),
        )


class NaNSafeVecEnvWrapper:
    """Wrap VecEnv to guard against NaN/Inf in actions, observations, or rewards.

    Behavior:
    - If actions contain NaN/Inf: optionally zero them for the step.
    - If observations or rewards contain NaN/Inf: mark envs done, reset them, and replace obs.
    - If NaN events are frequent, raise an error to surface root cause.
    """

    def __init__(self, env: Any, cfg: NaNGuardConfig | None = None, log_dir: str | None = None) -> None:
        self.env = env
        self.cfg = cfg or NaNGuardConfig()
        self.log_dir = log_dir
        self._step_count = 0
        self._nan_events_total = 0
        self._nan_events_window = 0
        self._window_start_step = 0
        self._nan_reported = False
        self._nan_log_path = None
        if self.log_dir is not None:
            os.makedirs(self.log_dir, exist_ok=True)
            self._nan_log_path = os.path.join(self.log_dir, "nan_guard.log")

    def __getattr__(self, name: str):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        obs = self.env.reset(*args, **kwargs)
        return self._nan_to_num_obs(obs)

    def step(self, actions):
        self._step_count += 1

        action_nan_mask = self._nonfinite_mask(actions)
        if action_nan_mask is not None and action_nan_mask.any():
            self._register_nan_event(action_nan_mask, "actions")
            self._log_first_nan_event("actions", action_nan_mask, actions=actions)
            if self.cfg.zero_actions_on_nan:
                actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)

        obs, rewards, dones, infos = self.env.step(actions)

        obs_nan_mask = self._nonfinite_mask(obs)
        reward_nan_mask = self._nonfinite_mask(rewards)
        nan_mask = self._merge_masks(action_nan_mask, obs_nan_mask, reward_nan_mask)

        if nan_mask is not None and nan_mask.any():
            self._register_nan_event(nan_mask, "step")
            self._log_first_nan_event("step", nan_mask, actions=actions, obs=obs, rewards=rewards)
            if self.cfg.reset_on_nan:
                env_ids = nan_mask.nonzero(as_tuple=False).squeeze(-1)
                obs = self._reset_envs_and_patch_obs(obs, env_ids)
            # ensure observations are finite before returning
            obs = self._nan_to_num_obs(obs)

            # mark as done and zero reward to avoid corrupting returns
            if torch.is_tensor(dones):
                dones = dones.clone()
                dones[nan_mask] = True
            if torch.is_tensor(rewards):
                rewards = rewards.clone()
                rewards[nan_mask] = 0.0

            infos = self._attach_nan_info(infos, nan_mask)

        return obs, rewards, dones, infos

    def _attach_nan_info(self, infos, nan_mask: torch.Tensor):
        if isinstance(infos, dict):
            infos = dict(infos)
            infos["nan_reset_mask"] = nan_mask
        return infos

    def _register_nan_event(self, nan_mask: torch.Tensor, where: str) -> None:
        self._nan_events_total += int(nan_mask.sum().item())
        # reset window if needed
        if self._step_count - self._window_start_step >= self.cfg.window_steps:
            self._window_start_step = self._step_count
            self._nan_events_window = 0
        self._nan_events_window += int(nan_mask.sum().item())

        if self.cfg.log_every > 0 and (self._nan_events_total % self.cfg.log_every == 0):
            env_ids = nan_mask.nonzero(as_tuple=False).squeeze(-1)
            print(
                f"[WARN] NaN/Inf detected in {where}. "
                f"step={self._step_count} count={int(nan_mask.sum().item())} total={self._nan_events_total} "
                f"window={self._nan_events_window}/{self.cfg.window_steps} env_ids={env_ids.tolist()}"
            )

        if self.cfg.raise_on_excess:
            if self.cfg.max_nan_resets_total > 0 and self._nan_events_total >= self.cfg.max_nan_resets_total:
                raise RuntimeError(
                    f"NaN/Inf events exceeded total limit ({self._nan_events_total}/"
                    f"{self.cfg.max_nan_resets_total})."
                )
            if (
                self.cfg.max_nan_resets_per_window > 0
                and self._nan_events_window >= self.cfg.max_nan_resets_per_window
            ):
                raise RuntimeError(
                    f"NaN/Inf events exceeded window limit ({self._nan_events_window}/"
                    f"{self.cfg.max_nan_resets_per_window}) within {self.cfg.window_steps} steps."
                )

    def _log_first_nan_event(
        self,
        where: str,
        nan_mask: torch.Tensor,
        actions=None,
        obs=None,
        rewards=None,
    ) -> None:
        if not self.cfg.log_first_event or self._nan_reported:
            return
        self._nan_reported = True
        env_ids = nan_mask.nonzero(as_tuple=False).squeeze(-1)
        header = (
            f"[WARN] First NaN/Inf detected at step={self._step_count} "
            f"where={where} env_ids={env_ids.tolist()}"
        )
        lines = [header, f"NaNGuardConfig: {self.cfg}"]
        if actions is not None:
            lines.extend(self._summarize_tensor("actions", actions, env_ids))
        if rewards is not None:
            lines.extend(self._summarize_tensor("rewards", rewards, env_ids))
        if obs is not None:
            lines.extend(self._summarize_obs(obs, env_ids))
        self._write_nan_report(lines)

    def _write_nan_report(self, lines: list[str]) -> None:
        for line in lines:
            print(line)
        if self._nan_log_path is None:
            return
        try:
            with open(self._nan_log_path, "a", encoding="utf-8") as f:
                for line in lines:
                    f.write(line + "\n")
        except Exception:
            pass

    def _summarize_obs(self, obs, env_ids: torch.Tensor) -> list[str]:
        lines = ["[NaN] Observation summary:"]
        if isinstance(obs, dict) or hasattr(obs, "items"):
            for key, value in obs.items():
                if not torch.is_tensor(value):
                    continue
                lines.extend(self._summarize_tensor(f"obs.{key}", value, env_ids))
            return lines
        if torch.is_tensor(obs):
            return lines + self._summarize_tensor("obs", obs, env_ids)
        return lines + ["[NaN] Observation type is not tensor/dict."]

    def _summarize_tensor(self, name: str, tensor: torch.Tensor, env_ids: torch.Tensor) -> list[str]:
        lines = []
        if not torch.is_tensor(tensor):
            return lines + [f"[NaN] {name}: non-tensor"]
        data = tensor
        if tensor.dim() >= 1 and tensor.shape[0] >= int(env_ids.max().item()) + 1:
            idx = env_ids.to(tensor.device)
            data = tensor[idx]
        finite = torch.isfinite(data)
        finite_count = int(finite.sum().item())
        total = int(data.numel())
        shape = tuple(data.shape)
        if finite_count == 0:
            lines.append(f"[NaN] {name}: shape={shape} finite=0/{total} all_nonfinite=True")
            return lines
        finite_vals = data[finite].float()
        v_min = float(finite_vals.min().item())
        v_max = float(finite_vals.max().item())
        v_mean = float(finite_vals.mean().item())
        v_std = float(finite_vals.std().item()) if finite_vals.numel() > 1 else 0.0
        lines.append(
            f"[NaN] {name}: shape={shape} finite={finite_count}/{total} "
            f"min={v_min:.6g} max={v_max:.6g} mean={v_mean:.6g} std={v_std:.6g}"
        )
        return lines

    def _reset_envs_and_patch_obs(self, obs, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return obs
        reset_obs = self._try_reset_envs(env_ids)
        if reset_obs is None:
            return obs
        return self._merge_obs(obs, reset_obs, env_ids)

    def _try_reset_envs(self, env_ids: torch.Tensor):
        if hasattr(self.env, "reset_idx") and callable(getattr(self.env, "reset_idx")):
            return self.env.reset_idx(env_ids)
        if hasattr(self.env, "reset") and callable(getattr(self.env, "reset")):
            try:
                return self.env.reset(env_ids)
            except TypeError:
                return self.env.reset()
        return None

    def _merge_obs(self, obs, reset_obs, env_ids: torch.Tensor):
        if reset_obs is None:
            return obs
        if isinstance(reset_obs, tuple):
            reset_obs = reset_obs[0]
        if isinstance(obs, dict) or hasattr(obs, "items"):
            merged = obs
            for key, value in obs.items():
                if not torch.is_tensor(value):
                    continue
                if key not in reset_obs:
                    continue
                reset_value = reset_obs[key]
                if not torch.is_tensor(reset_value):
                    continue
                idx = env_ids.to(reset_value.device)
                if reset_value.shape[0] == value.shape[0]:
                    merged[key][idx] = reset_value[idx]
                elif reset_value.shape[0] == idx.shape[0]:
                    merged[key][idx] = reset_value
            return merged
        if torch.is_tensor(obs) and torch.is_tensor(reset_obs):
            idx = env_ids.to(reset_obs.device)
            if reset_obs.shape[0] == obs.shape[0]:
                obs[idx] = reset_obs[idx]
            elif reset_obs.shape[0] == idx.shape[0]:
                obs[idx] = reset_obs
            return obs
        return obs

    def _nan_to_num_obs(self, obs):
        if torch.is_tensor(obs):
            return torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        if isinstance(obs, dict) or hasattr(obs, "items"):
            for key, value in obs.items():
                if torch.is_tensor(value):
                    obs[key] = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            return obs
        return obs

    def _nonfinite_mask(self, data) -> torch.Tensor | None:
        if torch.is_tensor(data):
            return self._nonfinite_mask_from_tensor(data)
        if isinstance(data, dict) or hasattr(data, "items"):
            mask = None
            for _, value in data.items():
                if not torch.is_tensor(value):
                    continue
                value_mask = self._nonfinite_mask_from_tensor(value)
                if value_mask is None:
                    continue
                mask = value_mask if mask is None else (mask | value_mask)
            return mask
        return None

    def _nonfinite_mask_from_tensor(self, tensor: torch.Tensor) -> torch.Tensor | None:
        if tensor.numel() == 0:
            return None
        if tensor.dim() == 0:
            return ~torch.isfinite(tensor).unsqueeze(0)
        if tensor.dim() == 1:
            return ~torch.isfinite(tensor)
        flat = tensor.view(tensor.shape[0], -1)
        return ~torch.isfinite(flat).all(dim=1)

    def _merge_masks(self, *masks: Iterable[torch.Tensor | None]) -> torch.Tensor | None:
        merged = None
        for mask in masks:
            if mask is None:
                continue
            merged = mask if merged is None else (merged | mask)
        return merged
