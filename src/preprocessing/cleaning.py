"""Memory-efficient chunked ingestion and data cleaning for iAWE CSV channels."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ChannelCleaningStats:
    """Exact counts of every cleaning operation performed on one channel CSV."""

    channel: int
    label: str
    raw_rows: int = 0
    mysql_null_w_count: int = 0
    invalid_timestamp_rows: int = 0
    out_of_year_rows: int = 0
    non_monotonic_inversions_raw: int = 0
    duplicate_timestamps_removed: int = 0
    negative_w_masked: int = 0
    saturation_spike_w_masked: int = 0
    max_watts_cap: float = 10_000.0
    retained_unique_timestamps: int = 0
    retained_valid_w_rows: int = 0
    raw_min_w: float | None = None
    raw_max_w: float | None = None
    clean_min_w: float | None = None
    clean_max_w: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_channel_labels(raw_electricity_dir: Path) -> dict[int, str]:
    """Read official `labels.dat` channel mappings."""
    labels_path = raw_electricity_dir / "labels.dat"
    labels: dict[int, str] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cid_str, name = line.split(" ", 1)
        labels[int(cid_str)] = name
    return labels


def clean_channel_arrays(
    ts_raw: np.ndarray,
    w_raw: np.ndarray,
    *,
    channel: int,
    label: str,
    max_watts_cap: float,
    plausible_year_min: int = 2013,
    plausible_year_max: int = 2013,
    mysql_null_w_count: int = 0,
    invalid_timestamp_rows: int = 0,
    raw_rows_total: int | None = None,
) -> tuple[np.ndarray, np.ndarray, ChannelCleaningStats]:
    """Clean, sort, deduplicate, and mask invalid active-power readings for one channel.

    Rules:
    - Filter out timestamps outside `[plausible_year_min, plausible_year_max]` (UTC).
    - Record raw chronological inversions before sorting (`mergesort` preserves first-seen order).
    - Resolve duplicate timestamps deterministically by keeping the first finite reading
      (falling back to the first seen reading if all duplicates are NaN).
    - Mask `W < 0` and `W > max_watts_cap` as `np.nan` (preserving timestamp presence as missing
      rather than silently replacing corrupted readings with zero).
    """
    n_in = len(ts_raw)
    stats = ChannelCleaningStats(
        channel=channel,
        label=label,
        raw_rows=raw_rows_total if raw_rows_total is not None else n_in,
        mysql_null_w_count=mysql_null_w_count,
        invalid_timestamp_rows=invalid_timestamp_rows,
        max_watts_cap=float(max_watts_cap),
    )

    if n_in == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32), stats

    ts_arr = np.asarray(ts_raw, dtype=np.int64)
    w_arr = np.asarray(w_raw, dtype=np.float64)

    fin_raw = w_arr[np.isfinite(w_arr)]
    if len(fin_raw):
        stats.raw_min_w = round(float(fin_raw.min()), 4)
        stats.raw_max_w = round(float(fin_raw.max()), 4)

    # Filter implausible timestamps outside plausible calendar years
    ts_min_utc = int(datetime(plausible_year_min, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
    ts_max_utc = int(datetime(plausible_year_max + 1, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()) - 1
    in_year = (ts_arr >= ts_min_utc) & (ts_arr <= ts_max_utc)
    stats.out_of_year_rows = int((~in_year).sum())
    ts_arr = ts_arr[in_year]
    w_arr = w_arr[in_year]

    if len(ts_arr) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32), stats

    # Count chronological inversions in raw stream before sorting
    stats.non_monotonic_inversions_raw = int((np.diff(ts_arr) < 0).sum()) if len(ts_arr) > 1 else 0

    # Mask negative values and hardware saturation spikes as NaN BEFORE deduplication
    # so that if a duplicate timestamp has one corrupted and one clean reading, the clean one wins.
    neg_mask = np.isfinite(w_arr) & (w_arr < 0.0)
    spike_mask = np.isfinite(w_arr) & (w_arr > max_watts_cap)
    stats.negative_w_masked = int(neg_mask.sum())
    stats.saturation_spike_w_masked = int(spike_mask.sum())

    w_masked = w_arr.copy()
    w_masked[neg_mask | spike_mask] = np.nan

    # Stable sort by (timestamp, is_nan) so finite readings precede NaNs at identical timestamps
    # while preserving original order among finite duplicates.
    is_nan_flag = (~np.isfinite(w_masked)).astype(np.int8)
    order = np.lexsort((is_nan_flag, ts_arr))
    ts_sorted = ts_arr[order]
    w_sorted = w_masked[order]

    # Deduplicate keeping first occurrence per unique timestamp
    if len(ts_sorted) > 1:
        keep = np.empty(len(ts_sorted), dtype=bool)
        keep[0] = True
        keep[1:] = ts_sorted[1:] != ts_sorted[:-1]
    else:
        keep = np.ones(len(ts_sorted), dtype=bool)

    stats.duplicate_timestamps_removed = int((~keep).sum())
    ts_clean = ts_sorted[keep]
    w_clean = w_sorted[keep]

    fin_clean = w_clean[np.isfinite(w_clean)]
    stats.retained_unique_timestamps = int(len(ts_clean))
    stats.retained_valid_w_rows = int(len(fin_clean))
    if len(fin_clean):
        stats.clean_min_w = round(float(fin_clean.min()), 4)
        stats.clean_max_w = round(float(fin_clean.max()), 4)

    return ts_clean.astype(np.int64), w_clean.astype(np.float32), stats


def load_and_clean_channel_csv(
    csv_path: Path,
    *,
    channel: int,
    label: str,
    max_watts_cap: float,
    chunk_size: int = 500_000,
    mysql_null_marker: str = "\\N",
    plausible_year_min: int = 2013,
    plausible_year_max: int = 2013,
) -> tuple[np.ndarray, np.ndarray, ChannelCleaningStats]:
    """Stream one raw iAWE CSV in chunks via pandas' C parser, loading only `timestamp` and `W`."""
    ts_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []

    raw_rows_total = 0
    mysql_null_w = 0
    invalid_ts = 0

    for chunk in pd.read_csv(
        csv_path,
        usecols=["timestamp", "W"],
        na_values=[mysql_null_marker],
        chunksize=chunk_size,
        low_memory=False,
    ):
        raw_rows_total += len(chunk)

        ts_col = chunk["timestamp"]
        if not pd.api.types.is_numeric_dtype(ts_col):
            ts_col = pd.to_numeric(ts_col, errors="coerce")
        bad_ts = ts_col.isna()
        invalid_ts += int(bad_ts.sum())

        w_col = chunk["W"]
        if not pd.api.types.is_numeric_dtype(w_col):
            w_col = pd.to_numeric(w_col, errors="coerce")
        mysql_null_w += int(w_col.isna().sum())

        valid_ts = ~bad_ts
        if not valid_ts.any():
            continue

        ts_parts.append(ts_col[valid_ts].to_numpy(dtype=np.int64))
        w_parts.append(w_col[valid_ts].to_numpy(dtype=np.float64))

    ts_raw = np.concatenate(ts_parts) if ts_parts else np.array([], dtype=np.int64)
    w_raw = np.concatenate(w_parts) if w_parts else np.array([], dtype=np.float64)

    return clean_channel_arrays(
        ts_raw,
        w_raw,
        channel=channel,
        label=label,
        max_watts_cap=max_watts_cap,
        plausible_year_min=plausible_year_min,
        plausible_year_max=plausible_year_max,
        mysql_null_w_count=mysql_null_w,
        invalid_timestamp_rows=invalid_ts,
        raw_rows_total=raw_rows_total,
    )
