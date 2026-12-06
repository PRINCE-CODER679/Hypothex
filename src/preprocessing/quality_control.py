"""Quality-control masking, variable clock-skew diagnostics, and dual gap classification.

Explicit provenance / quality label codes (`int8`) kept separate across the pipeline:
    LABEL_UNKNOWN_OR_DROPOUT = 0      # Missing submeter reading; cannot verify OFF (e.g., wireless drop / unmonitored)
    LABEL_DIRECT_MEASURED    = 1      # Directly measured submeter value passing all QC checks
    LABEL_INFERRED_WALL_OFF  = 2      # High-power wall-switched appliance verified OFF via Mains drop (>120s gap)
    LABEL_MASKED_ANOMALY     = -1     # Missing Mains or hardware spike/negative masked during cleaning
    LABEL_MASKED_SKEW_OR_EC  = -2     # Masked due to energy-conservation violation or quarantined clock-skew day

By storing `label_code` explicitly:
- `mask_direct = (label_code == 1)` uses strictly directly measured labels (zero Mains-derived pseudo-labels).
- `mask_with_inferred_off = (label_code == 1) | (label_code == 2)` optionally includes verified wall-switched OFF
  periods for training wall-switched high-power appliances (`ac_1`, `ac_2`, `total_ac`), while evaluation can
  always inspect direct-measured and inferred-OFF metrics separately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import QualityControlConfig, TargetSpec


LABEL_UNKNOWN_OR_DROPOUT: int = 0
LABEL_DIRECT_MEASURED: int = 1
LABEL_INFERRED_WALL_OFF: int = 2
LABEL_MASKED_ANOMALY: int = -1
LABEL_MASKED_SKEW_OR_EC: int = -2


@dataclass
class TargetQCStats:
    """Before/after quality-control coverage counters for one appliance target."""

    name: str
    channel: int
    total_grid_bins: int
    mains_valid_bins: int
    raw_measured_bins_on_valid_mains: int
    raw_measured_pct_of_valid_mains: float
    point_energy_violation_bins: int
    edge_buffered_violation_bins: int
    quarantined_skew_days: list[str]
    quarantined_skew_bins: int
    retained_direct_valid_bins: int
    retained_direct_pct_of_valid_mains: float
    inferred_wall_off_bins: int
    inferred_wall_off_pct_of_valid_mains: float
    unknown_or_dropout_bins: int
    total_usable_with_inferred_off_bins: int
    total_usable_with_inferred_off_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def diagnose_daily_skew(
    grid_ts: np.ndarray,
    mains_w: np.ndarray,
    sub_w: np.ndarray,
    *,
    channel: int,
    name: str,
    interval_seconds: int,
    qc: QualityControlConfig,
    tz_name: str = "Asia/Kolkata",
) -> list[dict[str, Any]]:
    """Quantify daily energy-conservation violations and optimal lag against Mains.

    Never applies an arbitrary global shift; returns per-day diagnostics identifying
    severely clock-skewed days for transparent quarantine masking.
    """
    tz = ZoneInfo(tz_name)
    dt_ist = pd.to_datetime(grid_ts, unit="s", utc=True).tz_convert(tz)
    day_strs = dt_ist.strftime("%Y-%m-%d").to_numpy()
    unique_days = pd.unique(day_strs)

    max_lag_bins = max(1, qc.skew_max_search_lag_seconds // interval_seconds)
    diagnostics: list[dict[str, Any]] = []

    for day in unique_days:
        d_mask = day_strs == day
        m_day = mains_w[d_mask].astype(np.float64)
        s_day = sub_w[d_mask].astype(np.float64)
        both = np.isfinite(m_day) & np.isfinite(s_day)
        n_both = int(both.sum())
        if n_both < 20:
            continue

        viol = both & (s_day > m_day + qc.energy_violation_tolerance_w)
        n_viol = int(viol.sum())
        viol_pct = round(100.0 * n_viol / n_both, 2)

        # Compute lag0 correlation and lag search only on days with non-trivial variance or violations
        s_b = s_day[both]
        m_b = m_day[both]
        r_lag0: float | None = None
        best_lag_s = 0
        best_r: float | None = None

        if np.std(s_b) > 25.0 and np.std(m_b) > 25.0:
            r0 = float(np.corrcoef(s_b, m_b)[0, 1])
            r_lag0 = round(r0, 4)
            best_r_val = r0
            if n_viol >= 5 or r0 < 0.5:
                for lag_b in range(-max_lag_bins, max_lag_bins + 1):
                    if lag_b >= 0:
                        a = s_day[: len(s_day) - lag_b]
                        b = m_day[lag_b:]
                    else:
                        a = s_day[-lag_b:]
                        b = m_day[: len(m_day) + lag_b]
                    vld = np.isfinite(a) & np.isfinite(b)
                    if vld.sum() >= 30 and np.std(a[vld]) > 25.0 and np.std(b[vld]) > 25.0:
                        r = float(np.corrcoef(a[vld], b[vld])[0, 1])
                        if r > best_r_val:
                            best_r_val = r
                            best_lag_s = lag_b * interval_seconds
            best_r = round(best_r_val, 4)

        # Quarantine decision: severe excess violations paired with demonstrable timestamp skew
        # OR severe >10% physical impossibility rate (e.g., Jul 2 partial-night drift where daily lag averages near 0).
        is_severe_lag = (
            n_viol >= qc.skew_day_min_violation_bins
            and viol_pct >= qc.skew_day_violation_pct_threshold
            and abs(best_lag_s) >= qc.skew_day_min_lag_seconds
        )
        is_severe_violation_rate = (
            n_viol >= qc.skew_day_min_violation_bins
            and viol_pct >= (2.0 * qc.skew_day_violation_pct_threshold)
        )
        quarantined = bool(is_severe_lag or is_severe_violation_rate)

        diagnostics.append({
            "channel": channel,
            "target": name,
            "day_ist": str(day),
            "matched_bins": n_both,
            "violation_bins": n_viol,
            "violation_pct": viol_pct,
            "r_lag0": r_lag0,
            "best_lag_s": int(best_lag_s),
            "best_r": best_r,
            "quarantined": quarantined,
            "quarantine_reason": (
                "severe_lag_and_violation"
                if is_severe_lag
                else ("severe_energy_violation_rate" if is_severe_violation_rate else "none")
            ),
        })

    return diagnostics


def apply_target_quality_control(
    grid_ts: np.ndarray,
    mains_w: np.ndarray,
    sub_w_raw: np.ndarray,
    target_spec: TargetSpec,
    *,
    interval_seconds: int,
    qc: QualityControlConfig,
    tz_name: str = "Asia/Kolkata",
) -> tuple[np.ndarray, np.ndarray, TargetQCStats, list[dict[str, Any]]]:
    """Produce QC-filtered target power array and explicit `int8` provenance/quality codes.

    Returns:
        y_clean: float32 array of shape `(N,)`.
            - `label_code == 1`: directly measured power in Watts.
            - `label_code == 2`: `0.0` (verified wall-switched OFF, explicitly separated by code `2`).
            - `label_code <= 0`: `np.nan` (missing / dropout / masked anomaly / masked skew).
        label_code: int8 array of shape `(N,)` using `LABEL_*` constants.
        stats: `TargetQCStats` summarizing before/after target coverage.
        daily_diag: Per-day skew/energy-violation audit table.
    """
    n = len(grid_ts)
    mains_valid = np.isfinite(mains_w)
    sub_fin = np.isfinite(sub_w_raw)

    y_clean = np.full(n, np.nan, dtype=np.float32)
    label_code = np.full(n, LABEL_UNKNOWN_OR_DROPOUT, dtype=np.int8)
    label_code[~mains_valid] = LABEL_MASKED_ANOMALY

    # 1. Start with directly measured readings on valid Mains timestamps
    raw_on_mains = mains_valid & sub_fin
    y_clean[raw_on_mains] = sub_w_raw[raw_on_mains].astype(np.float32)
    label_code[raw_on_mains] = LABEL_DIRECT_MEASURED

    # 2. Point-level energy conservation violation check (+ edge buffer)
    point_viol = raw_on_mains & (sub_w_raw > mains_w + qc.energy_violation_tolerance_w)
    buffered_viol = point_viol.copy()
    if qc.violation_edge_buffer_bins > 0 and point_viol.any():
        v_indices = np.where(point_viol)[0]
        for shift in range(-qc.violation_edge_buffer_bins, qc.violation_edge_buffer_bins + 1):
            shifted = v_indices + shift
            ok = (shifted >= 0) & (shifted < n)
            buffered_viol[shifted[ok]] = True
        buffered_viol &= raw_on_mains

    # 3. Daily variable clock-skew diagnostic & quarantine (only high-power channels >= 50 W threshold)
    daily_diag: list[dict[str, Any]] = []
    quarantined_days: list[str] = []
    quarantine_mask = np.zeros(n, dtype=bool)
    if target_spec.on_threshold_w >= 50.0:
        daily_diag = diagnose_daily_skew(
            grid_ts,
            mains_w,
            sub_w_raw,
            channel=target_spec.channel,
            name=target_spec.name,
            interval_seconds=interval_seconds,
            qc=qc,
            tz_name=tz_name,
        )
        quarantined_days = [d["day_ist"] for d in daily_diag if d["quarantined"]]
        if quarantined_days:
            tz = ZoneInfo(tz_name)
            day_strs = pd.to_datetime(grid_ts, unit="s", utc=True).tz_convert(tz).strftime("%Y-%m-%d").to_numpy()
            quarantine_mask = raw_on_mains & np.isin(day_strs, quarantined_days)

    # Apply QC masks (skew/energy violation takes precedence over direct measurement)
    qc_masked = buffered_viol | quarantine_mask
    y_clean[qc_masked] = np.nan
    label_code[qc_masked] = LABEL_MASKED_SKEW_OR_EC

    # 4. Dual gap classification for wall-switched high-power appliances ONLY when physically verifiable
    inferred_off_count = 0
    if (
        target_spec.wall_switched
        and target_spec.inferred_off_mains_ceiling_w is not None
        and target_spec.inferred_off_mains_drop_w is not None
    ):
        min_gap_bins = max(1, qc.wall_off_min_gap_seconds // interval_seconds)
        absent = ~sub_fin  # True wherever raw submeter did not report
        # Identify contiguous absence runs
        padded = np.concatenate(([False], absent, [False]))
        edges = np.diff(padded.astype(np.int8))
        run_starts = np.where(edges == 1)[0]
        run_ends = np.where(edges == -1)[0]  # exclusive

        ceiling_w = target_spec.inferred_off_mains_ceiling_w
        drop_w = target_spec.inferred_off_mains_drop_w

        for r0, r1 in zip(run_starts, run_ends):
            if (r1 - r0) < min_gap_bins:
                continue  # Short dropout <= 120s -> leave UNKNOWN_OR_DROPOUT

            # Verify boundary condition before gap (if pre-gap sample exists)
            pre_ok = True
            if r0 > 0 and np.isfinite(sub_w_raw[r0 - 1]):
                w_before_sub = float(sub_w_raw[r0 - 1])
                if w_before_sub >= 100.0:
                    # Appliance was active right before vanishing; verify Mains actually stepped down
                    pre_lo = max(0, r0 - 5)
                    post_hi = min(n, r0 + 5)
                    pre_m_vals = mains_w[pre_lo:r0]
                    post_m_vals = mains_w[r0:post_hi]
                    pre_m_fin = pre_m_vals[np.isfinite(pre_m_vals)]
                    post_m_fin = post_m_vals[np.isfinite(post_m_vals)]
                    if len(pre_m_fin) > 0 and len(post_m_fin) > 0:
                        pre_ok = (float(np.median(pre_m_fin)) - float(np.median(post_m_fin))) >= drop_w
                    else:
                        # Mains missing at boundary -> rely only on strict low-Mains verification inside gap
                        pre_ok = True

            if not pre_ok:
                # Mains stayed high right after appliance vanished -> likely wireless dropout while ON!
                continue

            # Inside the verified gap, ONLY mark bins where Mains is valid AND strictly below ceiling_w
            gap_slice = slice(r0, r1)
            gap_mains = mains_w[gap_slice]
            verified_off_local = np.isfinite(gap_mains) & (gap_mains < ceiling_w)
            if verified_off_local.any():
                idx_off = np.arange(r0, r1)[verified_off_local]
                # Never overwrite already-flagged skew/anomaly codes
                eligible = label_code[idx_off] == LABEL_UNKNOWN_OR_DROPOUT
                idx_off = idx_off[eligible]
                y_clean[idx_off] = 0.0
                label_code[idx_off] = LABEL_INFERRED_WALL_OFF
                inferred_off_count += int(len(idx_off))

    n_mains_valid = int(mains_valid.sum())
    n_raw_on_mains = int(raw_on_mains.sum())
    n_direct = int((label_code == LABEL_DIRECT_MEASURED).sum())
    n_inferred = int((label_code == LABEL_INFERRED_WALL_OFF).sum())
    n_unknown = int((label_code == LABEL_UNKNOWN_OR_DROPOUT).sum())
    n_usable_all = n_direct + n_inferred

    stats = TargetQCStats(
        name=target_spec.name,
        channel=target_spec.channel,
        total_grid_bins=n,
        mains_valid_bins=n_mains_valid,
        raw_measured_bins_on_valid_mains=n_raw_on_mains,
        raw_measured_pct_of_valid_mains=round(100.0 * n_raw_on_mains / max(n_mains_valid, 1), 2),
        point_energy_violation_bins=int(point_viol.sum()),
        edge_buffered_violation_bins=int(buffered_viol.sum()),
        quarantined_skew_days=quarantined_days,
        quarantined_skew_bins=int(quarantine_mask.sum()),
        retained_direct_valid_bins=n_direct,
        retained_direct_pct_of_valid_mains=round(100.0 * n_direct / max(n_mains_valid, 1), 2),
        inferred_wall_off_bins=n_inferred,
        inferred_wall_off_pct_of_valid_mains=round(100.0 * n_inferred / max(n_mains_valid, 1), 2),
        unknown_or_dropout_bins=n_unknown,
        total_usable_with_inferred_off_bins=n_usable_all,
        total_usable_with_inferred_off_pct=round(100.0 * n_usable_all / max(n_mains_valid, 1), 2),
    )

    return y_clean, label_code, stats, daily_diag


def build_combined_ac_target(
    mains_w: np.ndarray,
    y_ac1: np.ndarray,
    code_ac1: np.ndarray,
    y_ac2: np.ndarray,
    code_ac2: np.ndarray,
    *,
    tolerance_w: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Construct combined AC consumption (`ac_1 + ac_2`) with strict provenance tracking.

    - `LABEL_DIRECT_MEASURED (1)`: BOTH `ac_1` and `ac_2` are directly measured valid (`code == 1`)
      AND `ac_1 + ac_2 <= mains_w + tolerance_w`.
    - `LABEL_INFERRED_WALL_OFF (2)`: BOTH components are usable (`code in {1, 2}`), at least one
      uses verified `INFERRED_WALL_OFF (2)`, AND `ac_1 + ac_2 <= mains_w + tolerance_w`.
    - Otherwise masked (`LABEL_MASKED_SKEW_OR_EC (-2)` if sum violates Mains; `LABEL_MASKED_ANOMALY (-1)`
      if Mains missing; `LABEL_UNKNOWN_OR_DROPOUT (0)` if either unit is unknown/dropout).
    """
    n = len(mains_w)
    y_comb = np.full(n, np.nan, dtype=np.float32)
    code_comb = np.full(n, LABEL_UNKNOWN_OR_DROPOUT, dtype=np.int8)

    mains_valid = np.isfinite(mains_w)
    code_comb[~mains_valid] = LABEL_MASKED_ANOMALY

    both_direct = mains_valid & (code_ac1 == LABEL_DIRECT_MEASURED) & (code_ac2 == LABEL_DIRECT_MEASURED)
    both_usable = (
        mains_valid
        & ((code_ac1 == LABEL_DIRECT_MEASURED) | (code_ac1 == LABEL_INFERRED_WALL_OFF))
        & ((code_ac2 == LABEL_DIRECT_MEASURED) | (code_ac2 == LABEL_INFERRED_WALL_OFF))
    )
    either_skew = (code_ac1 == LABEL_MASKED_SKEW_OR_EC) | (code_ac2 == LABEL_MASKED_SKEW_OR_EC)

    # Fill candidate sum where both usable
    cand_sum = np.where(both_usable, y_ac1.astype(np.float64) + y_ac2.astype(np.float64), np.nan)
    sum_viol = both_usable & (cand_sum > mains_w.astype(np.float64) + tolerance_w)

    ok_direct = both_direct & (~sum_viol)
    ok_inferred = both_usable & (~both_direct) & (~sum_viol)

    y_comb[ok_direct] = cand_sum[ok_direct].astype(np.float32)
    code_comb[ok_direct] = LABEL_DIRECT_MEASURED

    y_comb[ok_inferred] = cand_sum[ok_inferred].astype(np.float32)
    code_comb[ok_inferred] = LABEL_INFERRED_WALL_OFF

    code_comb[mains_valid & (either_skew | sum_viol)] = LABEL_MASKED_SKEW_OR_EC

    n_mains = int(mains_valid.sum())
    n_dir = int((code_comb == LABEL_DIRECT_MEASURED).sum())
    n_inf = int((code_comb == LABEL_INFERRED_WALL_OFF).sum())
    summary = {
        "name": "total_ac",
        "component_channels": [4, 5],
        "mains_valid_bins": n_mains,
        "direct_both_valid_bins": n_dir,
        "direct_both_valid_pct": round(100.0 * n_dir / max(n_mains, 1), 2),
        "usable_with_inferred_off_bins": n_dir + n_inf,
        "usable_with_inferred_off_pct": round(100.0 * (n_dir + n_inf) / max(n_mains, 1), 2),
        "sum_energy_violation_bins": int(sum_viol.sum()),
        "unknown_or_masked_bins": int(n_mains - (n_dir + n_inf)),
    }
    return y_comb, code_comb, summary
