#!/usr/bin/env python
"""Enhanced observation normalization with EMA stats and per-group clipping."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class EnhancedVecNormalizeConfig:
    ema_decay: float = 0.999
    epsilon: float = 1e-5
    use_raw_clip: bool = True
    market_clip_obs: float = 8.0
    position_clip_obs: float = 6.0
    bypass_clip_obs: float = 6.0
    oracle_context_clip_obs: float = 6.0
    normalize_oracle_contexts: bool = False
    market_passthrough_indices: tuple[int, ...] = ()


@dataclass
class FeatureGroupState:
    name: str
    mean: np.ndarray
    sq_mean: np.ndarray
    clip_low: np.ndarray | None
    clip_high: np.ndarray | None
    clip_obs: float
    updates: int = 0

    @property
    def std(self) -> np.ndarray:
        variance = np.maximum(self.sq_mean - np.square(self.mean), 1e-8)
        return np.sqrt(variance).astype(np.float32, copy=False)

    def update(self, batch: np.ndarray, decay: float) -> None:
        batch_mean = batch.mean(axis=0, dtype=np.float32)
        batch_sq_mean = np.square(batch, dtype=np.float32).mean(axis=0, dtype=np.float32)
        self.mean = decay * self.mean + (1.0 - decay) * batch_mean
        self.sq_mean = decay * self.sq_mean + (1.0 - decay) * batch_sq_mean
        self.updates += int(batch.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mean": self.mean.astype(float).tolist(),
            "sq_mean": self.sq_mean.astype(float).tolist(),
            "clip_low": None if self.clip_low is None else self.clip_low.astype(float).tolist(),
            "clip_high": None if self.clip_high is None else self.clip_high.astype(float).tolist(),
            "clip_obs": float(self.clip_obs),
            "updates": int(self.updates),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FeatureGroupState":
        clip_low = payload.get("clip_low")
        clip_high = payload.get("clip_high")
        return cls(
            name=str(payload["name"]),
            mean=np.asarray(payload["mean"], dtype=np.float32),
            sq_mean=np.asarray(payload["sq_mean"], dtype=np.float32),
            clip_low=None if clip_low is None else np.asarray(clip_low, dtype=np.float32),
            clip_high=None if clip_high is None else np.asarray(clip_high, dtype=np.float32),
            clip_obs=float(payload["clip_obs"]),
            updates=int(payload.get("updates", 0)),
        )


class EnhancedVecNormalize:
    def __init__(
        self,
        groups: dict[str, FeatureGroupState],
        *,
        config: EnhancedVecNormalizeConfig | None = None,
        training: bool = True,
    ) -> None:
        self.groups = groups
        self.config = config or EnhancedVecNormalizeConfig()
        self.training = training

    @classmethod
    def from_metadata(
        cls,
        metadata: Mapping[str, Any],
        *,
        market_features_dim: int,
        position_features_dim: int,
        bypass_features_dim: int,
        micro_window: int,
        oracle_fast_context_dim: int | None = None,
        oracle_mid_context_dim: int | None = None,
        oracle_slow_context_dim: int | None = None,
        config: EnhancedVecNormalizeConfig | None = None,
        training: bool = True,
    ) -> "EnhancedVecNormalize":
        cfg = cls._config_with_metadata_passthrough(
            config or EnhancedVecNormalizeConfig(),
            metadata=metadata,
            market_features_dim=market_features_dim,
        )
        stats = metadata.get("stats", {})

        market_group = cls._market_group_from_metadata(
            stats=stats,
            micro_window=micro_window,
            market_features_dim=market_features_dim,
            clip_obs=cfg.market_clip_obs,
        )
        position_group = cls._zero_group(
            name="position_features",
            dim=position_features_dim,
            clip_obs=cfg.position_clip_obs,
        )
        bypass_group = cls._simple_group_from_metadata(
            name="bypass_features",
            group_stats=stats.get("bypass_features", {}),
            expected_dim=bypass_features_dim,
            clip_obs=cfg.bypass_clip_obs,
        )
        groups = {
            "market_features": market_group,
            "position_features": position_group,
            "bypass_features": bypass_group,
        }
        if cfg.normalize_oracle_contexts:
            notes = metadata.get("notes", {})
            context_dims = notes.get("oracle_context_dims", {}) if isinstance(notes, Mapping) else {}
            oracle_dims = {
                "oracle_context_fast": oracle_fast_context_dim if oracle_fast_context_dim is not None else context_dims.get("fast"),
                "oracle_context_mid": oracle_mid_context_dim if oracle_mid_context_dim is not None else context_dims.get("mid"),
                "oracle_context_slow": oracle_slow_context_dim if oracle_slow_context_dim is not None else context_dims.get("slow"),
            }
            for name, dim in oracle_dims.items():
                if dim is None:
                    continue
                groups[name] = cls._zero_group(
                    name=name,
                    dim=int(dim),
                    clip_obs=cfg.oracle_context_clip_obs,
                )
        return cls(groups, config=cfg, training=training)

    @staticmethod
    def _config_with_metadata_passthrough(
        cfg: EnhancedVecNormalizeConfig,
        *,
        metadata: Mapping[str, Any],
        market_features_dim: int,
    ) -> EnhancedVecNormalizeConfig:
        if cfg.market_passthrough_indices:
            return cfg
        notes = metadata.get("notes", {})
        if not isinstance(notes, Mapping):
            return cfg
        payload = notes.get("normalization_passthrough_indices", {})
        if not isinstance(payload, Mapping):
            return cfg
        raw_indices = payload.get("market_features", ())
        try:
            indices = tuple(
                sorted(
                    {
                        int(index)
                        for index in raw_indices
                        if 0 <= int(index) < int(market_features_dim)
                    }
                )
            )
        except (TypeError, ValueError):
            indices = ()
        if not indices:
            return cfg
        return replace(cfg, market_passthrough_indices=indices)

    @staticmethod
    def _simple_group_from_metadata(
        *,
        name: str,
        group_stats: Mapping[str, Any],
        expected_dim: int,
        clip_obs: float,
    ) -> FeatureGroupState:
        mean = np.asarray(group_stats.get("mean", [0.0] * expected_dim), dtype=np.float32)
        std = np.asarray(group_stats.get("std", [1.0] * expected_dim), dtype=np.float32)
        if mean.shape[0] != expected_dim:
            mean = np.zeros(expected_dim, dtype=np.float32)
            std = np.ones(expected_dim, dtype=np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        clip_low_raw = group_stats.get("clip_low")
        clip_high_raw = group_stats.get("clip_high")
        clip_low = None if clip_low_raw is None else np.asarray(clip_low_raw, dtype=np.float32)
        clip_high = None if clip_high_raw is None else np.asarray(clip_high_raw, dtype=np.float32)
        if clip_low is not None and clip_low.shape[0] != expected_dim:
            clip_low = None
        if clip_high is not None and clip_high.shape[0] != expected_dim:
            clip_high = None
        return FeatureGroupState(
            name=name,
            mean=mean,
            sq_mean=np.square(std, dtype=np.float32) + np.square(mean, dtype=np.float32),
            clip_low=clip_low,
            clip_high=clip_high,
            clip_obs=clip_obs,
        )

    @classmethod
    def _market_group_from_metadata(
        cls,
        *,
        stats: Mapping[str, Any],
        micro_window: int,
        market_features_dim: int,
        clip_obs: float,
    ) -> FeatureGroupState:
        micro = cls._simple_group_from_metadata(
            name="micro_features",
            group_stats=stats.get("micro_features", {}),
            expected_dim=len(stats.get("micro_features", {}).get("mean", [])),
            clip_obs=clip_obs,
        )
        indicator = cls._simple_group_from_metadata(
            name="indicator_features",
            group_stats=stats.get("indicator_features", {}),
            expected_dim=len(stats.get("indicator_features", {}).get("mean", [])),
            clip_obs=clip_obs,
        )
        time_group = cls._simple_group_from_metadata(
            name="time_features",
            group_stats=stats.get("time_features", {}),
            expected_dim=len(stats.get("time_features", {}).get("mean", [])),
            clip_obs=clip_obs,
        )

        micro_mean = np.tile(micro.mean, micro_window)
        micro_sq_mean = np.tile(micro.sq_mean, micro_window)
        micro_clip_low = None if micro.clip_low is None else np.tile(micro.clip_low, micro_window)
        micro_clip_high = None if micro.clip_high is None else np.tile(micro.clip_high, micro_window)

        mean = np.concatenate([micro_mean, indicator.mean, time_group.mean]).astype(np.float32)
        sq_mean = np.concatenate([micro_sq_mean, indicator.sq_mean, time_group.sq_mean]).astype(np.float32)
        clip_low_parts = [part for part in (micro_clip_low, indicator.clip_low, time_group.clip_low) if part is not None]
        clip_high_parts = [part for part in (micro_clip_high, indicator.clip_high, time_group.clip_high) if part is not None]
        clip_low = np.concatenate(clip_low_parts).astype(np.float32) if len(clip_low_parts) == 3 else None
        clip_high = np.concatenate(clip_high_parts).astype(np.float32) if len(clip_high_parts) == 3 else None

        if mean.shape[0] != market_features_dim:
            return cls._zero_group(name="market_features", dim=market_features_dim, clip_obs=clip_obs)
        return FeatureGroupState(
            name="market_features",
            mean=mean,
            sq_mean=sq_mean,
            clip_low=clip_low,
            clip_high=clip_high,
            clip_obs=clip_obs,
        )

    @staticmethod
    def _zero_group(*, name: str, dim: int, clip_obs: float) -> FeatureGroupState:
        mean = np.zeros(dim, dtype=np.float32)
        sq_mean = np.ones(dim, dtype=np.float32)
        return FeatureGroupState(
            name=name,
            mean=mean,
            sq_mean=sq_mean,
            clip_low=None,
            clip_high=None,
            clip_obs=clip_obs,
        )

    def set_training(self, training: bool) -> None:
        self.training = training

    def force_constant_features(
        self,
        name: str,
        indices: tuple[int, ...] | list[int] | np.ndarray,
        *,
        value: float = 0.0,
    ) -> None:
        """Make selected channels deterministic before and after normalization."""
        group = self.groups[name]
        selected = np.asarray(indices, dtype=np.int64)
        selected = selected[(selected >= 0) & (selected < group.mean.shape[0])]
        if selected.size == 0:
            return
        selected = np.unique(selected)
        constant = np.float32(value)
        group.mean[selected] = constant
        group.sq_mean[selected] = np.float32(constant * constant + 1.0)
        if group.clip_low is not None:
            group.clip_low[selected] = constant
        if group.clip_high is not None:
            group.clip_high[selected] = constant

    def normalize_observation(self, observation: Mapping[str, Any], *, update: bool) -> dict[str, Any]:
        normalized = dict(observation)
        keys = ["market_features", "position_features", "bypass_features"]
        if self.config.normalize_oracle_contexts:
            keys.extend(["oracle_context_fast", "oracle_context_mid", "oracle_context_slow"])
        for key in keys:
            if key not in observation:
                continue
            if key not in self.groups:
                continue
            normalized[key] = self.normalize_array(key, observation[key], update=update and self.training)
        return normalized

    def normalize_array(self, name: str, values: np.ndarray | list[float], *, update: bool) -> np.ndarray:
        group = self.groups[name]
        array = np.asarray(values, dtype=np.float32)
        was_1d = array.ndim == 1
        batch = array.reshape(1, -1) if was_1d else array.astype(np.float32, copy=False)
        raw_batch = batch.copy()
        passthrough_indices = self._passthrough_indices(name, batch.shape[-1])
        if self.config.use_raw_clip and group.clip_low is not None and group.clip_high is not None:
            batch = np.clip(batch, group.clip_low, group.clip_high)
        if update:
            update_batch = batch
            if passthrough_indices.size:
                update_batch = batch.copy()
                update_batch[:, passthrough_indices] = group.mean[passthrough_indices]
            group.update(update_batch, decay=self.config.ema_decay)
        std = np.maximum(group.std, self.config.epsilon)
        normalized = (batch - group.mean) / std
        normalized = np.clip(normalized, -group.clip_obs, group.clip_obs)
        if passthrough_indices.size:
            normalized[:, passthrough_indices] = raw_batch[:, passthrough_indices]
        return normalized.reshape(array.shape).astype(np.float32, copy=False)

    def _passthrough_indices(self, name: str, dim: int) -> np.ndarray:
        if name != "market_features" or not self.config.market_passthrough_indices:
            return np.empty(0, dtype=np.int64)
        indices = np.asarray(self.config.market_passthrough_indices, dtype=np.int64)
        if indices.size == 0:
            return indices
        indices = indices[(indices >= 0) & (indices < int(dim))]
        return np.unique(indices)

    def state_dict(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "training": bool(self.training),
            "groups": {name: group.to_dict() for name, group in self.groups.items()},
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        groups = payload.get("groups", {})
        for name, group_payload in groups.items():
            if name in self.groups:
                self.groups[name] = FeatureGroupState.from_dict(group_payload)
        self.training = bool(payload.get("training", self.training))

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.state_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        default: "EnhancedVecNormalize",
    ) -> "EnhancedVecNormalize":
        input_path = Path(path)
        if not input_path.exists():
            return default
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        default.load_state_dict(payload)
        return default
