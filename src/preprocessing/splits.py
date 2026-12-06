"""Chronological dataset splitting, purge-buffer verification, and coverage statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import SplitSpec, TargetSpec
from .quality_control import (
    LABEL_DIRECT_MEASURED,
    LABEL_INFERRED_WALL_OFF,
    LABEL_MASKED_ANOMALY,
    LABEL_MASKED_SKEW_OR_EC,
    LABEL_UNKNOWN_OR_DROPOUT,
)


@dataclass
class SplitData:
    """In-memory representation of one chronologically isolated split on the regular grid."""

    name: str
    spec: SplitSpec
    timestamps: np.ndarray  # int64, (N,)
    mains: np.ndarray  # float32, (N,)
    mains_1: np.ndarray  # float32, (N,)
    mains_2: np.ndarray  # float32, (N,)
    targets: dict[str, np.ndarray]  # name -> float32, (N,)
    label_codes: dict[str, np.ndarray]  # name -> int8, (N,)


def validate_split_boundaries(
    splits: dict[str, SplitSpec],
    purge_buffer_seconds: int = 3600,
) -> dict[str, int]:
    """Verify chronological order and minimum purge buffers between train, val, and test."""
    for req in ("train", "val", "test"):
        if req not in splits:
            raise ValueError(f"Missing required split specification: {req!r}")

    train_s, val_s, test_s = splits["train"], splits["val"], splits["test"]
    gap_tv = int(val_s.start_ts - train_s.end_ts)
    gap_vt = int(test_s.start_ts - val_s.end_ts)

    if gap_tv < purge_buffer_seconds:
        raise ValueError(
            f"Train->Val gap ({gap_tv}s) violates minimum purge buffer ({purge_buffer_seconds}s)"
        )
    if gap_vt < purge_buffer_seconds:
        raise ValueError(
            f"Val->Test gap ({gap_vt}s) violates minimum purge buffer ({purge_buffer_seconds}s)"
        )

    return {
        "purge_buffer_required_seconds": int(purge_buffer_seconds),
        "train_to_val_gap_seconds": gap_tv,
        "val_to_test_gap_seconds": gap_vt,
    }


def slice_raw_splits(
    grid_ts: np.ndarray,
    mains: np.ndarray,
    mains_1: np.ndarray,
    mains_2: np.ndarray,
    raw_targets: dict[str, np.ndarray],
    splits: dict[str, SplitSpec],
    purge_buffer_seconds: int = 3600,
) -> dict[str, dict[str, Any]]:
    """Slice regular-grid arrays into chronologically disjoint train/val/test partitions.

    Slicing BEFORE quality control and normalisation guarantees that neither split-level
    diagnostics nor scaler statistics can ever leak across split boundaries.
    """
    validate_split_boundaries(splits, purge_buffer_seconds=purge_buffer_seconds)

    partitioned: dict[str, dict[str, Any]] = {}
    for sname in ("train", "val", "test"):
        spec = splits[sname]
        mask = (grid_ts >= spec.start_ts) & (grid_ts <= spec.end_ts)
        if not mask.any():
            raise ValueError(f"Split {sname!r} produced 0 grid timestamps within [{spec.start_ts}, {spec.end_ts}]")
        partitioned[sname] = {
            "spec": spec,
            "timestamps": grid_ts[mask].copy(),
            "mains": mains[mask].copy(),
            "mains_1": mains_1[mask].copy(),
            "mains_2": mains_2[mask].copy(),
            "raw_targets": {k: v[mask].copy() for k, v in raw_targets.items()},
        }

    # Explicit non-overlap & purge assertion on realized timestamps
    t_end = int(partitioned["train"]["timestamps"][-1])
    v_start = int(partitioned["val"]["timestamps"][0])
    v_end = int(partitioned["val"]["timestamps"][-1])
    te_start = int(partitioned["test"]["timestamps"][0])

    if v_start - t_end < purge_buffer_seconds:
        raise AssertionError(
            f"Realized Train->Val timestamp gap ({v_start - t_end}s) < purge buffer ({purge_buffer_seconds}s)"
        )
    if te_start - v_end < purge_buffer_seconds:
        raise AssertionError(
            f"Realized Val->Test timestamp gap ({te_start - v_end}s) < purge buffer ({purge_buffer_seconds}s)"
        )

    return partitioned


def count_operating_cycles(
    y: np.ndarray,
    valid_mask: np.ndarray,
    on_threshold_w: float,
    interval_seconds: int = 6,
    max_bridge_gap_seconds: int = 30,
) -> int:
    """Count distinct ON operating cycles on valid readings.

    Brief telemetry drops or sub-threshold dips lasting `<= max_bridge_gap_seconds`
    within an active cycle are bridged so a single compressor/AC run is not fragmented
    into spurious micro-cycles.
    """
    on_flags = valid_mask & np.isfinite(y) & (y >= on_threshold_w)
    if not on_flags.any():
        return 0

    on_idx = np.where(on_flags)[0]
    if len(on_idx) == 1:
        return 1

    max_bridge_bins = max(1, (max_bridge_gap_seconds // interval_seconds) + 1)
    gaps = np.diff(on_idx)
    return int(1 + np.sum(gaps > max_bridge_bins))


def compute_split_statistics(
    split: SplitData,
    target_thresholds: dict[str, float],
    interval_seconds: int = 6,
) -> dict[str, Any]:
    """Compute detailed coverage, provenance breakdown, and operating-cycle stats for one split."""
    n_total = int(len(split.timestamps))
    m_valid = np.isfinite(split.mains)
    n_m_valid = int(m_valid.sum())
    m_vals = split.mains[m_valid].astype(np.float64)

    duration_days = (
        round((int(split.timestamps[-1]) - int(split.timestamps[0]) + interval_seconds) / 86400.0, 2)
        if n_total > 0
        else 0.0
    )

    per_target: dict[str, dict[str, Any]] = {}
    for tname, y in split.targets.items():
        codes = split.label_codes[tname]
        thresh = float(target_thresholds.get(tname, 10.0))

        m_direct = codes == LABEL_DIRECT_MEASURED
        m_inferred = codes == LABEL_INFERRED_WALL_OFF
        m_usable = m_direct | m_inferred
        m_skew = codes == LABEL_MASKED_SKEW_OR_EC
        m_unknown = codes == LABEL_UNKNOWN_OR_DROPOUT
        m_anom = codes == LABEL_MASKED_ANOMALY

        n_direct = int(m_direct.sum())
        n_inferred = int(m_inferred.sum())
        n_usable = int(m_usable.sum())

        y_dir = y[m_direct].astype(np.float64)
        y_usa = y[m_usable].astype(np.float64)

        direct_on_mask = m_direct & np.isfinite(y) & (y >= thresh)
        n_direct_on = int(direct_on_mask.sum())
        n_cycles = count_operating_cycles(
            y,
            m_direct,
            on_threshold_w=thresh,
            interval_seconds=interval_seconds,
        )

        per_target[tname] = {
            "on_threshold_w": thresh,
            "direct_valid_bins": n_direct,
            "direct_valid_pct_of_mains": round(100.0 * n_direct / max(n_m_valid, 1), 2),
            "inferred_wall_off_bins": n_inferred,
            "inferred_wall_off_pct_of_mains": round(100.0 * n_inferred / max(n_m_valid, 1), 2),
            "usable_with_inferred_off_bins": n_usable,
            "usable_with_inferred_off_pct_of_mains": round(100.0 * n_usable / max(n_m_valid, 1), 2),
            "masked_skew_or_ec_bins": int(m_skew.sum()),
            "unknown_or_dropout_bins": int(m_unknown.sum()),
            "masked_anomaly_bins": int(m_anom.sum()),
            "direct_on_bins": n_direct_on,
            "direct_on_pct_of_direct": round(100.0 * n_direct_on / max(n_direct, 1), 2),
            "direct_operating_cycles": n_cycles,
            "direct_mean_w": round(float(y_dir.mean()), 2) if n_direct else None,
            "direct_median_w": round(float(np.median(y_dir)), 2) if n_direct else None,
            "direct_p95_w": round(float(np.percentile(y_dir, 95)), 2) if n_direct else None,
            "direct_max_w": round(float(y_dir.max()), 2) if n_direct else None,
            "usable_with_inferred_off_mean_w": round(float(y_usa.mean()), 2) if n_usable else None,
        }

    return {
        "split": split.name,
        "start_ist": split.spec.start_ist,
        "end_ist": split.spec.end_ist,
        "start_ts": int(split.timestamps[0]) if n_total else None,
        "end_ts": int(split.timestamps[-1]) if n_total else None,
        "total_grid_bins": n_total,
        "duration_days": duration_days,
        "mains_valid_bins": n_m_valid,
        "mains_missing_bins": int(n_total - n_m_valid),
        "mains_valid_pct": round(100.0 * n_m_valid / max(n_total, 1), 2),
        "mains_mean_w": round(float(m_vals.mean()), 2) if n_m_valid else None,
        "mains_median_w": round(float(np.median(m_vals)), 2) if n_m_valid else None,
        "mains_p95_w": round(float(np.percentile(m_vals, 95)), 2) if n_m_valid else None,
        "mains_max_w": round(float(m_vals.max()), 2) if n_m_valid else None,
        "targets": per_target,
    }


def evaluate_experimental_targets(
    split_stats: dict[str, dict[str, Any]],
    experimental_specs: tuple[TargetSpec, ...],
) -> dict[str, dict[str, Any]]:
    """Verify whether each experimental target has adequate labelled coverage in train, val, and test."""
    decisions: dict[str, dict[str, Any]] = {}
    for spec in experimental_specs:
        per_split_check: dict[str, dict[str, Any]] = {}
        failing_reasons: list[str] = []

        for sname in ("train", "val", "test"):
            tstat = split_stats[sname]["targets"][spec.name]
            n_dir = int(tstat["direct_valid_bins"])
            n_on = int(tstat["direct_on_bins"])
            n_cyc = int(tstat["direct_operating_cycles"])
            ok_dir = n_dir >= spec.min_split_direct_bins
            ok_on = n_on >= spec.min_split_on_bins

            if not ok_dir:
                failing_reasons.append(
                    f"{sname}: direct_valid_bins={n_dir} < required {spec.min_split_direct_bins}"
                )
            if not ok_on:
                failing_reasons.append(
                    f"{sname}: direct_on_bins={n_on} < required {spec.min_split_on_bins}"
                )

            per_split_check[sname] = {
                "direct_valid_bins": n_dir,
                "direct_on_bins": n_on,
                "direct_operating_cycles": n_cyc,
                "meets_direct_threshold": ok_dir,
                "meets_on_threshold": ok_on,
            }

        included = len(failing_reasons) == 0
        decisions[spec.name] = {
            "channel": spec.channel,
            "included_in_processed_splits": included,
            "min_split_direct_bins": spec.min_split_direct_bins,
            "min_split_on_bins": spec.min_split_on_bins,
            "per_split": per_split_check,
            "reason": (
                "Passed direct-label and active-ON coverage thresholds across train, val, and test."
                if included
                else "Excluded from main chronological split: " + "; ".join(failing_reasons)
            ),
        }

    return decisions
