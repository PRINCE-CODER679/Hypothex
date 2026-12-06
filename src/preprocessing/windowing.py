"""Memory-efficient lazy index-based sliding window dataset for NILM S2P / S2Pe."""

from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import numpy as np

from .config import WindowSpec
from .normalization import TargetAwareScaler
from .quality_control import LABEL_DIRECT_MEASURED, LABEL_INFERRED_WALL_OFF


class WindowSample(NamedTuple):
    """Single sliding-window training/evaluation item `(X, Y, validity_mask, target_timestamp)`."""

    x: np.ndarray  # float32, shape (L,)
    y: np.ndarray  # float32, shape (K,) — NaN wherever validity_mask is False
    validity_mask: np.ndarray  # bool, shape (K,)
    target_timestamp: int  # UTC epoch seconds of the predicted target bin


class LazySlidingWindowDataset:
    """Lazy, zero-copy-materialisation sliding window generator over a single chronological split.

    Precomputes ONLY a 1D integer array of valid window start indices (`O(N)` time and memory),
    completely avoiding dense `(num_windows, L)` 3D tensor allocation in RAM.

    Supports:
    - Paper 1 baseline S2P midpoint (`mode="midpoint"`, e.g. `L=599`, `target_offset=299`)
    - Proposed S2Pe causal endpoint (`mode="endpoint"`, e.g. `L=512`, `target_offset=511`)
    - Arbitrary ablation window lengths (`L=256`, `L=1024`, custom strides)
    - Explicit separation of `direct_only` (`label_code == 1`) vs `with_inferred_off` (`label_code in {1, 2}`).
    """

    def __init__(
        self,
        *,
        timestamps: np.ndarray,
        mains: np.ndarray,
        targets: np.ndarray,
        label_codes: np.ndarray,
        target_names: Sequence[str],
        window_spec: WindowSpec,
        interval_seconds: int = 6,
        mask_mode: str = "direct_only",
        require_any_valid_target: bool = True,
        scaler: TargetAwareScaler | None = None,
        apply_normalization: bool = False,
        split_name: str = "unknown",
    ) -> None:
        if mask_mode not in ("direct_only", "with_inferred_off"):
            raise ValueError(
                f"mask_mode must be 'direct_only' or 'with_inferred_off', got {mask_mode!r}"
            )
        if apply_normalization and scaler is None:
            raise ValueError("apply_normalization=True requires a fitted TargetAwareScaler.")

        ts = np.asarray(timestamps, dtype=np.int64)
        m = np.asarray(mains, dtype=np.float32)
        y = np.asarray(targets, dtype=np.float32)
        c = np.asarray(label_codes, dtype=np.int8)

        if y.ndim == 1:
            y = y[:, None]
        if c.ndim == 1:
            c = c[:, None]
        if not (len(ts) == len(m) == len(y) == len(c)):
            raise ValueError("timestamps, mains, targets, and label_codes must have identical length N.")
        if y.shape != c.shape or y.shape[1] != len(target_names):
            raise ValueError("targets, label_codes, and target_names shape mismatch.")

        self.timestamps = ts
        self.mains = m
        self.targets = y
        self.label_codes = c
        self.target_names = tuple(str(t) for t in target_names)
        self.window_spec = window_spec
        self.interval_seconds = int(interval_seconds)
        self.mask_mode = mask_mode
        self.require_any_valid_target = bool(require_any_valid_target)
        self.scaler = scaler
        self.apply_normalization = bool(apply_normalization)
        self.split_name = str(split_name)

        self.start_indices = self._build_valid_start_indices()

    def _compute_valid_mask_matrix(self, row_indices: np.ndarray) -> np.ndarray:
        codes = self.label_codes[row_indices]
        y_vals = self.targets[row_indices]
        if self.mask_mode == "direct_only":
            valid = codes == LABEL_DIRECT_MEASURED
        else:
            valid = (codes == LABEL_DIRECT_MEASURED) | (codes == LABEL_INFERRED_WALL_OFF)
        return valid & np.isfinite(y_vals)

    def _build_valid_start_indices(self) -> np.ndarray:
        n = len(self.timestamps)
        L = self.window_spec.window_length
        stride = self.window_spec.stride
        if n < L:
            return np.array([], dtype=np.int64)

        starts = np.arange(0, n - L + 1, stride, dtype=np.int64)
        ends = starts + (L - 1)

        # 1. Enforce exact contiguous time span across window (zero grid discontinuities)
        expected_span = (L - 1) * self.interval_seconds
        keep = (self.timestamps[ends] - self.timestamps[starts]) == expected_span

        # 2. Enforce zero missing Mains readings inside input window when required
        if self.window_spec.require_complete_mains:
            nan_prefix = np.concatenate(([0], np.cumsum((~np.isfinite(self.mains)).astype(np.int32))))
            missing_in_win = nan_prefix[starts + L] - nan_prefix[starts]
            keep &= missing_in_win == 0

        starts = starts[keep]
        if len(starts) == 0:
            return starts

        # 3. Require at least one valid target at target_idx (default)
        if self.require_any_valid_target:
            target_idx = starts + self.window_spec.target_offset
            valid_mat = self._compute_valid_mask_matrix(target_idx)
            starts = starts[valid_mat.any(axis=1)]

        return starts

    def __len__(self) -> int:
        return int(len(self.start_indices))

    def __getitem__(self, idx: int) -> WindowSample:
        n_win = len(self.start_indices)
        if idx < 0:
            idx += n_win
        if idx < 0 or idx >= n_win:
            raise IndexError(f"Window index {idx} out of bounds for dataset of size {n_win}")

        s = int(self.start_indices[idx])
        L = self.window_spec.window_length
        t_idx = s + self.window_spec.target_offset

        x = self.mains[s : s + L].copy()
        codes_row = self.label_codes[t_idx]
        y_raw = self.targets[t_idx].copy()

        if self.mask_mode == "direct_only":
            mask = (codes_row == LABEL_DIRECT_MEASURED) & np.isfinite(y_raw)
        else:
            mask = (
                ((codes_row == LABEL_DIRECT_MEASURED) | (codes_row == LABEL_INFERRED_WALL_OFF))
                & np.isfinite(y_raw)
            )
        y_raw[~mask] = np.nan

        if self.apply_normalization and self.scaler is not None:
            x = self.scaler.transform_mains(x)
            y_out = self.scaler.transform_targets(
                y_raw, self.target_names, mask=mask, mask_mode=self.mask_mode
            )
        else:
            y_out = y_raw

        return WindowSample(
            x=x,
            y=y_out,
            validity_mask=mask,
            target_timestamp=int(self.timestamps[t_idx]),
        )

    def get_batch(
        self,
        indices: Sequence[int] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Materialise only the requested mini-batch `(X, Y, validity_mask, target_timestamps)`."""
        idx_arr = np.asarray(indices, dtype=np.int64)
        starts = self.start_indices[idx_arr]
        L = self.window_spec.window_length
        t_idx = starts + self.window_spec.target_offset

        # Vectorized gather of shape (B, L) without storing full dataset windows
        offsets = np.arange(L, dtype=np.int64)[None, :]
        x_batch = self.mains[starts[:, None] + offsets].copy()
        y_batch = self.targets[t_idx].copy()
        mask_batch = self._compute_valid_mask_matrix(t_idx)
        y_batch[~mask_batch] = np.nan
        ts_batch = self.timestamps[t_idx].copy()

        if self.apply_normalization and self.scaler is not None:
            x_batch = self.scaler.transform_mains(x_batch)
            y_batch = self.scaler.transform_targets(
                y_batch, self.target_names, mask=mask_batch, mask_mode=self.mask_mode
            )

        return x_batch, y_batch, mask_batch, ts_batch

    def input_timestamp_bounds(self) -> tuple[int, int] | None:
        """Earliest and latest Mains timestamp seen by ANY window in this dataset."""
        if len(self.start_indices) == 0:
            return None
        L = self.window_spec.window_length
        return (
            int(self.timestamps[self.start_indices[0]]),
            int(self.timestamps[self.start_indices[-1] + L - 1]),
        )

    def target_timestamp_bounds(self) -> tuple[int, int] | None:
        """Earliest and latest target timestamp predicted by ANY window in this dataset."""
        if len(self.start_indices) == 0:
            return None
        off = self.window_spec.target_offset
        return (
            int(self.timestamps[self.start_indices[0] + off]),
            int(self.timestamps[self.start_indices[-1] + off]),
        )

    def verify_split_isolation(
        self,
        later_dataset: "LazySlidingWindowDataset",
        min_gap_seconds: int = 3600,
    ) -> dict[str, Any]:
        """Assert zero input or target timestamp overlap and >= min_gap_seconds separation."""
        b_early = self.input_timestamp_bounds()
        b_late = later_dataset.input_timestamp_bounds()
        if b_early is None or b_late is None:
            return {
                "early_split": self.split_name,
                "later_split": later_dataset.split_name,
                "isolated": True,
                "actual_input_gap_seconds": None,
            }

        gap_s = int(b_late[0] - b_early[1])
        if gap_s < min_gap_seconds:
            raise AssertionError(
                f"Split leakage detected between {self.split_name!r} (max input ts={b_early[1]}) "
                f"and {later_dataset.split_name!r} (min input ts={b_late[0]}): gap={gap_s}s < {min_gap_seconds}s"
            )
        return {
            "early_split": self.split_name,
            "later_split": later_dataset.split_name,
            "isolated": True,
            "actual_input_gap_seconds": gap_s,
            "required_gap_seconds": int(min_gap_seconds),
        }

    def summary(self) -> dict[str, Any]:
        """Return compact statistics and lazy vs dense memory comparison."""
        n_win = len(self.start_indices)
        L = self.window_spec.window_length
        per_target_valid: dict[str, int] = {}
        if n_win > 0:
            t_idx = self.start_indices + self.window_spec.target_offset
            valid_mat = self._compute_valid_mask_matrix(t_idx)
            for j, name in enumerate(self.target_names):
                per_target_valid[name] = int(valid_mat[:, j].sum())
        else:
            for name in self.target_names:
                per_target_valid[name] = 0

        lazy_index_mb = round(self.start_indices.nbytes / (1024 * 1024), 3)
        dense_x_mb = round((n_win * L * 4) / (1024 * 1024), 2)

        return {
            "split": self.split_name,
            "window_config": self.window_spec.name,
            "window_length": L,
            "mode": self.window_spec.mode,
            "target_offset": self.window_spec.target_offset,
            "stride": self.window_spec.stride,
            "mask_mode": self.mask_mode,
            "num_valid_windows": n_win,
            "per_target_valid_labels": per_target_valid,
            "input_timestamp_bounds": self.input_timestamp_bounds(),
            "target_timestamp_bounds": self.target_timestamp_bounds(),
            "lazy_index_ram_mb": lazy_index_mb,
            "avoided_dense_x_ram_mb": dense_x_mb,
        }
