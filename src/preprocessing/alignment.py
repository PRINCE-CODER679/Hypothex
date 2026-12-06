"""Mains alignment and strictly causal resampling onto a regular UTC grid."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class MainsAlignmentStats:
    """Audit statistics for aligning Mains 1 and Mains 2 and causal resampling."""

    m1_unique_ts: int
    m2_unique_ts: int
    common_timestamps: int
    dropped_unpaired_m1: int
    dropped_unpaired_m2: int
    dropped_nan_in_either_mains: int
    aligned_valid_1s_rows: int
    interval_seconds: int
    resampling_convention: str
    grid_start_ts: int
    grid_end_ts: int
    grid_total_bins: int
    grid_valid_mains_bins: int
    grid_missing_mains_bins: int
    grid_valid_pct: float
    combined_mean_w: float
    combined_median_w: float
    combined_p95_w: float
    combined_max_w: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def causal_bin_timestamps(ts: np.ndarray, interval_seconds: int) -> np.ndarray:
    """Map Unix-second timestamps into strictly causal right-closed, right-labeled bins.

    Every raw sample `t` in `(T - dt, T]` maps to bin timestamp `T`, where `T` is a
    multiple of `interval_seconds`. Consequently, bin `T` NEVER incorporates raw readings
    at timestamps strictly greater than `T` (zero future information leakage for S2Pe).
    """
    if interval_seconds < 1:
        raise ValueError(f"interval_seconds must be >= 1, got {interval_seconds}")
    ts_i64 = np.asarray(ts, dtype=np.int64)
    return ((ts_i64 + (interval_seconds - 1)) // interval_seconds) * interval_seconds


def build_regular_grid(start_ts: int, end_ts: int, interval_seconds: int) -> np.ndarray:
    """Construct an exact regular Unix-second grid aligned to multiples of `interval_seconds`."""
    g0 = int(causal_bin_timestamps(np.array([start_ts], dtype=np.int64), interval_seconds)[0])
    g1 = (int(end_ts) // interval_seconds) * interval_seconds
    if g1 < g0:
        raise ValueError(f"Empty grid: aligned start {g0} > aligned end {g1}")
    return np.arange(g0, g1 + 1, interval_seconds, dtype=np.int64)


def causal_resample_to_grid(
    ts: np.ndarray,
    w: np.ndarray,
    grid_ts: np.ndarray,
    interval_seconds: int,
    aggregation: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Resample `(ts, w)` causally onto `grid_ts`, preserving missing bins as `np.nan`.

    Returns:
        values: float32 array of shape `(len(grid_ts),)` with `np.nan` wherever no finite
            raw sample fell inside `(T - interval_seconds, T]`.
        counts: int32 array of raw finite sample counts contributing to each bin.
    """
    n_grid = len(grid_ts)
    out_val = np.full(n_grid, np.nan, dtype=np.float32)
    out_cnt = np.zeros(n_grid, dtype=np.int32)
    if len(ts) == 0 or n_grid == 0:
        return out_val, out_cnt

    ts_arr = np.asarray(ts, dtype=np.int64)
    w_arr = np.asarray(w, dtype=np.float64)
    fin = np.isfinite(w_arr)
    if not fin.any():
        return out_val, out_cnt

    ts_f = ts_arr[fin]
    w_f = w_arr[fin]
    bin_ts = causal_bin_timestamps(ts_f, interval_seconds)

    g0 = int(grid_ts[0])
    g1 = int(grid_ts[-1])
    in_range = (bin_ts >= g0) & (bin_ts <= g1)
    if not in_range.any():
        return out_val, out_cnt

    bin_idx = ((bin_ts[in_range] - g0) // interval_seconds).astype(np.int64)
    w_in = w_f[in_range]

    counts = np.bincount(bin_idx, minlength=n_grid).astype(np.int32)
    out_cnt[:] = counts

    if aggregation == "mean":
        sums = np.bincount(bin_idx, weights=w_in, minlength=n_grid)
        has = counts > 0
        out_val[has] = (sums[has] / counts[has]).astype(np.float32)
    elif aggregation == "median":
        grp = pd.Series(w_in).groupby(bin_idx).median()
        out_val[grp.index.to_numpy(dtype=np.int64)] = grp.to_numpy(dtype=np.float32)
    else:
        raise ValueError(f"Unsupported aggregation {aggregation!r}; choose 'mean' or 'median'.")

    return out_val, out_cnt


def align_and_combine_mains(
    ts1: np.ndarray,
    w1: np.ndarray,
    ts2: np.ndarray,
    w2: np.ndarray,
    *,
    grid_ts: np.ndarray,
    interval_seconds: int = 6,
    aggregation: str = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MainsAlignmentStats]:
    """Inner-align Mains 1 and Mains 2 on exact Unix timestamps, sum, and causally resample.

    Missing readings in either Mains 1 or Mains 2 are NEVER filled with zero: if either
    meter lacks a finite reading at timestamp `t`, the combined Mains value at `t` is omitted.
    """
    ts1_i = np.asarray(ts1, dtype=np.int64)
    ts2_i = np.asarray(ts2, dtype=np.int64)
    w1_f = np.asarray(w1, dtype=np.float64)
    w2_f = np.asarray(w2, dtype=np.float64)

    common_ts, idx1, idx2 = np.intersect1d(ts1_i, ts2_i, assume_unique=True, return_indices=True)
    w1_c = w1_f[idx1]
    w2_c = w2_f[idx2]

    both_valid = np.isfinite(w1_c) & np.isfinite(w2_c)
    dropped_nan = int((~both_valid).sum())

    ts_al = common_ts[both_valid]
    w1_al = w1_c[both_valid]
    w2_al = w2_c[both_valid]
    wtot_al = w1_al + w2_al

    # Causal resampling onto regular grid (missing bins stay np.nan)
    m_tot_grid, m_cnt_grid = causal_resample_to_grid(
        ts_al, wtot_al, grid_ts, interval_seconds, aggregation=aggregation
    )
    m1_grid, _ = causal_resample_to_grid(
        ts_al, w1_al, grid_ts, interval_seconds, aggregation=aggregation
    )
    m2_grid, _ = causal_resample_to_grid(
        ts_al, w2_al, grid_ts, interval_seconds, aggregation=aggregation
    )

    valid_grid = np.isfinite(m_tot_grid)
    n_valid = int(valid_grid.sum())
    n_total = int(len(grid_ts))
    v_vals = m_tot_grid[valid_grid].astype(np.float64)

    stats = MainsAlignmentStats(
        m1_unique_ts=int(len(ts1_i)),
        m2_unique_ts=int(len(ts2_i)),
        common_timestamps=int(len(common_ts)),
        dropped_unpaired_m1=int(len(ts1_i) - len(common_ts)),
        dropped_unpaired_m2=int(len(ts2_i) - len(common_ts)),
        dropped_nan_in_either_mains=dropped_nan,
        aligned_valid_1s_rows=int(len(ts_al)),
        interval_seconds=interval_seconds,
        resampling_convention="causal_right_(T-dt,T]->T",
        grid_start_ts=int(grid_ts[0]),
        grid_end_ts=int(grid_ts[-1]),
        grid_total_bins=n_total,
        grid_valid_mains_bins=n_valid,
        grid_missing_mains_bins=int(n_total - n_valid),
        grid_valid_pct=round(100.0 * n_valid / max(n_total, 1), 2),
        combined_mean_w=round(float(v_vals.mean()), 2) if n_valid else 0.0,
        combined_median_w=round(float(np.median(v_vals)), 2) if n_valid else 0.0,
        combined_p95_w=round(float(np.percentile(v_vals, 95)), 2) if n_valid else 0.0,
        combined_max_w=round(float(v_vals.max()), 2) if n_valid else 0.0,
    )

    return m_tot_grid, m1_grid, m2_grid, m_cnt_grid, stats
