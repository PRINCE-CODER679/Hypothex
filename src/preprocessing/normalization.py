"""Training-only, mask-aware normalisation with exact inverse transforms back to Watts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .quality_control import LABEL_DIRECT_MEASURED, LABEL_INFERRED_WALL_OFF


@dataclass(frozen=True)
class ScalarFeatureScaler:
    """Parameters and transforms for one 1D power channel (Mains or single appliance)."""

    method: str  # "zscore" or "minmax"
    mean: float
    std: float
    min_val: float
    max_val: float
    n_samples_fitted: int
    eps: float = 1e-6

    @classmethod
    def fit(
        cls,
        values: np.ndarray,
        *,
        method: str = "zscore",
        eps: float = 1e-6,
    ) -> "ScalarFeatureScaler":
        if method not in ("zscore", "minmax"):
            raise ValueError(f"Unsupported normalisation method {method!r}; choose 'zscore' or 'minmax'.")
        arr = np.asarray(values, dtype=np.float64)
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            raise ValueError("Cannot fit scaler on empty or all-NaN training array.")

        mean = float(valid.mean())
        std = float(valid.std(ddof=0))
        min_v = float(valid.min())
        max_v = float(valid.max())
        return cls(
            method=method,
            mean=mean,
            std=std,
            min_val=min_v,
            max_val=max_v,
            n_samples_fitted=int(len(valid)),
            eps=float(eps),
        )

    @property
    def _scale(self) -> float:
        if self.method == "zscore":
            return max(self.std, self.eps)
        return max(self.max_val - self.min_val, self.eps)

    @property
    def _offset(self) -> float:
        if self.method == "zscore":
            return self.mean
        return self.min_val

    def transform(self, values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Normalise values while strictly preserving NaN / masked entries."""
        arr = np.asarray(values, dtype=np.float64)
        out = np.full(arr.shape, np.nan, dtype=np.float32)
        valid = np.isfinite(arr) if mask is None else (np.isfinite(arr) & np.asarray(mask, dtype=bool))
        if valid.any():
            out[valid] = ((arr[valid] - self._offset) / self._scale).astype(np.float32)
        return out

    def inverse_transform(
        self,
        values_norm: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        clip_non_negative: bool = False,
    ) -> np.ndarray:
        """Invert normalised values back into Watts while preserving NaN / masked entries."""
        arr = np.asarray(values_norm, dtype=np.float64)
        out = np.full(arr.shape, np.nan, dtype=np.float32)
        valid = np.isfinite(arr) if mask is None else (np.isfinite(arr) & np.asarray(mask, dtype=bool))
        if valid.any():
            inv = arr[valid] * self._scale + self._offset
            if clip_non_negative:
                inv = np.maximum(inv, 0.0)
            out[valid] = inv.astype(np.float32)
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScalarFeatureScaler":
        return cls(
            method=str(data["method"]),
            mean=float(data["mean"]),
            std=float(data["std"]),
            min_val=float(data["min_val"]),
            max_val=float(data["max_val"]),
            n_samples_fitted=int(data["n_samples_fitted"]),
            eps=float(data.get("eps", 1e-6)),
        )


class TargetAwareScaler:
    """Fits Mains and per-target scalers exclusively on training-split valid readings.

    Maintains separate fitted scalers for:
    - `direct_only`: fitted strictly on `label_code == LABEL_DIRECT_MEASURED (1)`.
    - `with_inferred_off`: fitted on `label_code in {1, 2}` (includes verified wall-OFF zeros).

    This guarantees exact invertibility under either training regime without silently conflating
    directly measured ground truth and Mains-inferred wall-switched OFF labels.
    """

    def __init__(
        self,
        *,
        method: str = "zscore",
        eps: float = 1e-6,
        mains_scaler: ScalarFeatureScaler | None = None,
        target_scalers_direct: dict[str, ScalarFeatureScaler] | None = None,
        target_scalers_with_inferred_off: dict[str, ScalarFeatureScaler] | None = None,
        fitted_on_split: str = "train",
        train_start_ts: int | None = None,
        train_end_ts: int | None = None,
    ) -> None:
        self.method = method
        self.eps = float(eps)
        self.mains_scaler = mains_scaler
        self.target_scalers_direct: dict[str, ScalarFeatureScaler] = target_scalers_direct or {}
        self.target_scalers_with_inferred_off: dict[str, ScalarFeatureScaler] = (
            target_scalers_with_inferred_off or {}
        )
        self.fitted_on_split = fitted_on_split
        self.train_start_ts = train_start_ts
        self.train_end_ts = train_end_ts

    def fit(
        self,
        mains_train: np.ndarray,
        targets_train: dict[str, np.ndarray],
        label_codes_train: dict[str, np.ndarray],
        *,
        split_name: str = "train",
        train_timestamps: np.ndarray | None = None,
    ) -> "TargetAwareScaler":
        """Fit Mains and all target scalers strictly on training-split valid readings."""
        if split_name != "train":
            raise ValueError(
                f"Leakage guard: scalers must be fitted exclusively on the 'train' split, got {split_name!r}."
            )

        self.fitted_on_split = split_name
        if train_timestamps is not None and len(train_timestamps) > 0:
            self.train_start_ts = int(train_timestamps[0])
            self.train_end_ts = int(train_timestamps[-1])

        self.mains_scaler = ScalarFeatureScaler.fit(mains_train, method=self.method, eps=self.eps)
        self.target_scalers_direct = {}
        self.target_scalers_with_inferred_off = {}

        for name, y_arr in targets_train.items():
            codes = label_codes_train[name]
            direct_mask = (codes == LABEL_DIRECT_MEASURED) & np.isfinite(y_arr)
            usable_mask = (
                ((codes == LABEL_DIRECT_MEASURED) | (codes == LABEL_INFERRED_WALL_OFF))
                & np.isfinite(y_arr)
            )
            if not direct_mask.any():
                raise ValueError(f"Target {name!r} has 0 direct valid readings in training split.")

            self.target_scalers_direct[name] = ScalarFeatureScaler.fit(
                y_arr[direct_mask], method=self.method, eps=self.eps
            )
            self.target_scalers_with_inferred_off[name] = ScalarFeatureScaler.fit(
                y_arr[usable_mask], method=self.method, eps=self.eps
            )

        return self

    def _get_target_scaler(self, target_name: str, mask_mode: str) -> ScalarFeatureScaler:
        if mask_mode == "direct_only":
            table = self.target_scalers_direct
        elif mask_mode == "with_inferred_off":
            table = self.target_scalers_with_inferred_off
        else:
            raise ValueError(f"Unknown mask_mode {mask_mode!r}; use 'direct_only' or 'with_inferred_off'.")
        if target_name not in table:
            raise KeyError(f"Scaler not fitted for target {target_name!r} (mode={mask_mode!r}).")
        return table[target_name]

    def transform_mains(self, mains: np.ndarray) -> np.ndarray:
        if self.mains_scaler is None:
            raise RuntimeError("TargetAwareScaler must be fitted before transform_mains().")
        return self.mains_scaler.transform(mains)

    def inverse_transform_mains(
        self,
        mains_norm: np.ndarray,
        *,
        clip_non_negative: bool = False,
    ) -> np.ndarray:
        if self.mains_scaler is None:
            raise RuntimeError("TargetAwareScaler must be fitted before inverse_transform_mains().")
        return self.mains_scaler.inverse_transform(mains_norm, clip_non_negative=clip_non_negative)

    def transform_targets(
        self,
        targets: np.ndarray,
        target_names: Sequence[str],
        *,
        mask: np.ndarray | None = None,
        mask_mode: str = "direct_only",
    ) -> np.ndarray:
        """Transform 1D `(K,)` or 2D `(..., K)` target arrays while preserving masked NaNs."""
        arr = np.asarray(targets, dtype=np.float64)
        if arr.shape[-1] != len(target_names):
            raise ValueError(
                f"Last dimension of targets ({arr.shape[-1]}) does not match len(target_names) ({len(target_names)})."
            )
        out = np.full(arr.shape, np.nan, dtype=np.float32)
        for j, name in enumerate(target_names):
            sc = self._get_target_scaler(name, mask_mode)
            m_j = None if mask is None else np.asarray(mask, dtype=bool)[..., j]
            out[..., j] = sc.transform(arr[..., j], mask=m_j)
        return out

    def inverse_transform_targets(
        self,
        targets_norm: np.ndarray,
        target_names: Sequence[str],
        *,
        mask: np.ndarray | None = None,
        mask_mode: str = "direct_only",
        clip_non_negative: bool = False,
    ) -> np.ndarray:
        """Invert normalised target arrays back to Watts while preserving masked NaNs."""
        arr = np.asarray(targets_norm, dtype=np.float64)
        if arr.shape[-1] != len(target_names):
            raise ValueError(
                f"Last dimension of targets_norm ({arr.shape[-1]}) does not match len(target_names) ({len(target_names)})."
            )
        out = np.full(arr.shape, np.nan, dtype=np.float32)
        for j, name in enumerate(target_names):
            sc = self._get_target_scaler(name, mask_mode)
            m_j = None if mask is None else np.asarray(mask, dtype=bool)[..., j]
            out[..., j] = sc.inverse_transform(arr[..., j], mask=m_j, clip_non_negative=clip_non_negative)
        return out

    def to_dict(self) -> dict[str, Any]:
        if self.mains_scaler is None:
            raise RuntimeError("Cannot serialize an unfitted TargetAwareScaler.")
        return {
            "method": self.method,
            "eps": self.eps,
            "fitted_on_split": self.fitted_on_split,
            "train_start_ts": self.train_start_ts,
            "train_end_ts": self.train_end_ts,
            "mains": self.mains_scaler.to_dict(),
            "targets_direct_only": {k: v.to_dict() for k, v in self.target_scalers_direct.items()},
            "targets_with_inferred_off": {
                k: v.to_dict() for k, v in self.target_scalers_with_inferred_off.items()
            },
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TargetAwareScaler":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            method=str(data["method"]),
            eps=float(data["eps"]),
            mains_scaler=ScalarFeatureScaler.from_dict(data["mains"]),
            target_scalers_direct={
                k: ScalarFeatureScaler.from_dict(v) for k, v in data["targets_direct_only"].items()
            },
            target_scalers_with_inferred_off={
                k: ScalarFeatureScaler.from_dict(v)
                for k, v in data["targets_with_inferred_off"].items()
            },
            fitted_on_split=str(data.get("fitted_on_split", "train")),
            train_start_ts=data.get("train_start_ts"),
            train_end_ts=data.get("train_end_ts"),
        )
