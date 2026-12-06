"""Comprehensive unit & integration tests for HYPOTHEX Phase 2 preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    LABEL_DIRECT_MEASURED,
    LABEL_INFERRED_WALL_OFF,
    LABEL_MASKED_SKEW_OR_EC,
    LABEL_UNKNOWN_OR_DROPOUT,
    CombinedTargetSpec,
    LazySlidingWindowDataset,
    PreprocessingConfig,
    QualityControlConfig,
    ScalarFeatureScaler,
    SplitSpec,
    TargetAwareScaler,
    TargetSpec,
    WindowSpec,
    align_and_combine_mains,
    apply_target_quality_control,
    build_combined_ac_target,
    build_regular_grid,
    causal_bin_timestamps,
    causal_resample_to_grid,
    clean_channel_arrays,
    count_operating_cycles,
    diagnose_daily_skew,
    load_and_clean_channel_csv,
    load_processed_split,
    run_preprocessing_pipeline,
    slice_raw_splits,
    validate_split_boundaries,
)


# ---------------------------------------------------------------------------
# 1. Data Cleaning: MySQL NULLs, duplicates, sorting, negative & spike masking
# ---------------------------------------------------------------------------


def test_cleaning_mysql_null_negative_and_spike_masking(tmp_path: Path) -> None:
    csv_path = tmp_path / "7.csv"
    base_ts = 1371081600  # 2013-06-13 00:00:00 UTC
    rows = [
        "timestamp,W,V,A",
        f"{base_ts},50.0,230.0,0.2",
        f"{base_ts + 1},\\N,230.0,0.0",        # literal MySQL NULL -> NaN
        f"{base_ts + 2},-48.93,230.0,0.0",     # negative reading -> NaN
        f"{base_ts + 3},32767.0,230.0,0.0",    # hardware saturation spike -> NaN
        f"{base_ts + 4},113.3,230.0,0.5",      # genuine active reading -> kept
        "946684800,40.0,230.0,0.1",            # year 2000 -> out_of_year_rows
        "bad_ts,40.0,230.0,0.1",               # invalid timestamp -> invalid_timestamp_rows
    ]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    ts, w, stats = load_and_clean_channel_csv(
        csv_path,
        channel=7,
        label="laptop",
        max_watts_cap=300.0,
        chunk_size=3,
    )

    assert stats.raw_rows == 7
    assert stats.mysql_null_w_count == 1
    assert stats.invalid_timestamp_rows == 1
    assert stats.out_of_year_rows == 1
    assert stats.negative_w_masked == 1
    assert stats.saturation_spike_w_masked == 1
    assert stats.retained_unique_timestamps == 5
    assert stats.retained_valid_w_rows == 2

    # Missing/corrupted rows must remain NaN, NEVER zero-filled
    assert np.isclose(w[0], 50.0)
    assert np.isnan(w[1])
    assert np.isnan(w[2])
    assert np.isnan(w[3])
    assert np.isclose(w[4], 113.3)
    assert np.all(np.diff(ts) > 0)


def test_cleaning_duplicate_and_out_of_order_resolution() -> None:
    base_ts = 1371081600
    # Out-of-order stream with duplicates where one duplicate is a spike/NaN and another is valid
    ts_raw = np.array(
        [
            base_ts + 10,
            base_ts + 2,
            base_ts + 5,
            base_ts + 5,   # valid reading after NaN at same timestamp -> valid must win
            base_ts + 10,  # duplicate after valid reading -> first finite must win
            base_ts + 1,
        ],
        dtype=np.int64,
    )
    w_raw = np.array([100.0, 20.0, np.nan, 45.5, 9999.0, 10.0], dtype=np.float64)

    ts_c, w_c, stats = clean_channel_arrays(
        ts_raw, w_raw, channel=12, label="water_motor", max_watts_cap=2500.0
    )

    assert stats.non_monotonic_inversions_raw == 2
    assert stats.saturation_spike_w_masked == 1
    assert stats.duplicate_timestamps_removed == 2
    assert np.array_equal(ts_c, np.array([base_ts + 1, base_ts + 2, base_ts + 5, base_ts + 10]))
    assert np.allclose(w_c, np.array([10.0, 20.0, 45.5, 100.0], dtype=np.float32))


# ---------------------------------------------------------------------------
# 2. Mains Alignment & Strictly Causal Resampling
# ---------------------------------------------------------------------------


def test_mains_alignment_inner_join_and_missing_preservation() -> None:
    # Mains 1 has t=6, 12, 18, 24; Mains 2 has t=6, 12(NaN), 18, 30
    ts1 = np.array([6, 12, 18, 24], dtype=np.int64)
    w1 = np.array([500.0, 600.0, 700.0, 800.0], dtype=np.float32)
    ts2 = np.array([6, 12, 18, 30], dtype=np.int64)
    w2 = np.array([300.0, np.nan, 400.0, 900.0], dtype=np.float32)

    grid = build_regular_grid(6, 30, interval_seconds=6)
    m_tot, m1, m2, cnt, stats = align_and_combine_mains(
        ts1, w1, ts2, w2, grid_ts=grid, interval_seconds=6
    )

    assert stats.common_timestamps == 3
    assert stats.dropped_unpaired_m1 == 1
    assert stats.dropped_unpaired_m2 == 1
    assert stats.dropped_nan_in_either_mains == 1
    assert stats.aligned_valid_1s_rows == 2

    # Grid slots: [6, 12, 18, 24, 30]
    assert np.isclose(m_tot[0], 800.0)
    assert np.isnan(m_tot[1])  # Mains 2 NaN -> combined must stay NaN (NOT 600+0)
    assert np.isclose(m_tot[2], 1100.0)
    assert np.isnan(m_tot[3])  # Unpaired Mains 1 -> NaN
    assert np.isnan(m_tot[4])  # Unpaired Mains 2 -> NaN
    assert np.array_equal(cnt, np.array([1, 0, 1, 0, 0], dtype=np.int32))
    assert np.isclose(m1[0], 500.0) and np.isclose(m2[2], 400.0)


def test_causal_resampling_zero_future_leakage() -> None:
    # Verify exact (T - 6, T] -> T mapping
    ts_in = np.array([0, 1, 2, 5, 6, 7, 12], dtype=np.int64)
    bins = causal_bin_timestamps(ts_in, interval_seconds=6)
    assert np.array_equal(bins, np.array([0, 6, 6, 6, 6, 12, 12], dtype=np.int64))

    grid = build_regular_grid(6, 24, interval_seconds=6)  # [6, 12, 18, 24]
    raw_ts = np.array([1, 3, 6, 7, 9, 12, 20, 24], dtype=np.int64)
    raw_w_a = np.array([100.0, 200.0, 300.0, 10.0, 20.0, 30.0, 500.0, 700.0], dtype=np.float32)

    # Perturb ONLY future samples at t > 6 (t=7, 9, 12, 20, 24)
    raw_w_b = raw_w_a.copy()
    raw_w_b[raw_ts > 6] = 9999.0

    val_a, cnt_a = causal_resample_to_grid(raw_ts, raw_w_a, grid, interval_seconds=6)
    val_b, _ = causal_resample_to_grid(raw_ts, raw_w_b, grid, interval_seconds=6)

    # Bin T=6 aggregates strictly {1, 3, 6} -> mean = 200.0; untouched by future perturbations!
    assert np.isclose(val_a[0], 200.0)
    assert np.isclose(val_b[0], 200.0)
    assert cnt_a[0] == 3
    # Bin T=12 aggregates {7, 9, 12} -> mean = 20.0
    assert np.isclose(val_a[1], 20.0)
    # Bin T=18 has NO samples in (12, 18] -> MUST be NaN, never zero!
    assert np.isnan(val_a[2])
    assert cnt_a[2] == 0
    # Bin T=24 aggregates {20, 24} -> mean = 600.0
    assert np.isclose(val_a[3], 600.0)


# ---------------------------------------------------------------------------
# 3. Quality Control: Energy Violations, Skew Quarantine, Dual Gap Labels, Total AC
# ---------------------------------------------------------------------------


def test_quality_control_skew_and_dual_gap_separation() -> None:
    tz = ZoneInfo("Asia/Kolkata")
    t0 = int(pd.Timestamp("2013-07-01 00:00:00", tz=tz).timestamp())
    n = 600  # 1 hour at 6s
    grid_ts = t0 + np.arange(n, dtype=np.int64) * 6

    # Mains starts high (1800 W) for bins 0..100, drops to 200 W for bins 100..300 (wall OFF),
    # rises to 1900 W for bins 300..450 (wireless dropout while ON), drops to 250 W for 450..600.
    mains = np.full(n, 200.0, dtype=np.float32)
    mains[0:100] = 1800.0
    mains[300:450] = 1900.0
    mains[450:600] = 250.0

    sub = np.full(n, np.nan, dtype=np.float32)
    sub[0:100] = 1600.0
    # Inject a point energy violation at bin 50 (sub > mains + 100 W)
    sub[50] = 2200.0
    # Bins 100..299: absent for 200 bins (1200s >= 120s), Mains dropped 1600 W and stays 200 W (< 1000 W)
    # -> MUST become LABEL_INFERRED_WALL_OFF (2) with y=0.0
    # Bins 300..320: active measurement
    sub[300:320] = 1650.0
    # Bins 320..449: absent for 130 bins while Mains stays 1900 W -> MUST stay LABEL_UNKNOWN_OR_DROPOUT (0)
    # Bins 450..460: short 10-bin (60s < 120s) absence then back on
    sub[460:470] = 5.0

    ac_spec = TargetSpec(
        name="ac_1",
        channel=4,
        on_threshold_w=50.0,
        wall_switched=True,
        inferred_off_mains_ceiling_w=1000.0,
        inferred_off_mains_drop_w=1000.0,
    )
    qc = QualityControlConfig(
        energy_violation_tolerance_w=100.0,
        violation_edge_buffer_bins=2,
        wall_off_min_gap_seconds=120,
    )

    y_clean, codes, stats, _ = apply_target_quality_control(
        grid_ts, mains, sub, ac_spec, interval_seconds=6, qc=qc
    )

    # Point violation at 50 + +-2 bin buffer (48..52) must be masked (-2) with NaN
    assert np.all(codes[48:53] == LABEL_MASKED_SKEW_OR_EC)
    assert np.all(np.isnan(y_clean[48:53]))
    assert stats.point_energy_violation_bins == 1
    assert stats.edge_buffered_violation_bins == 5

    # Clean direct readings stay code=1
    assert codes[10] == LABEL_DIRECT_MEASURED
    assert np.isclose(y_clean[10], 1600.0)

    # Verified wall-switched OFF gap (100..299) gets code=2 and y=0.0 (strictly separate from code=1)
    assert np.all(codes[100:300] == LABEL_INFERRED_WALL_OFF)
    assert np.all(y_clean[100:300] == 0.0)

    # Wireless dropout while Mains stayed high (320..449) MUST NOT be inferred OFF!
    assert np.all(codes[320:450] == LABEL_UNKNOWN_OR_DROPOUT)
    assert np.all(np.isnan(y_clean[320:450]))

    # TV (wall_switched=True but inferred_off disabled) must NEVER get code=2
    tv_spec = TargetSpec(
        name="television",
        channel=10,
        on_threshold_w=20.0,
        wall_switched=True,
        inferred_off_mains_ceiling_w=None,
        inferred_off_mains_drop_w=None,
    )
    _, tv_codes, tv_stats, _ = apply_target_quality_control(
        grid_ts, mains, sub, tv_spec, interval_seconds=6, qc=qc
    )
    assert tv_stats.inferred_wall_off_bins == 0
    assert not np.any(tv_codes == LABEL_INFERRED_WALL_OFF)


def test_daily_skew_diagnosis_quarantines_drifted_day() -> None:
    tz = ZoneInfo("Asia/Kolkata")
    t0 = int(pd.Timestamp("2013-07-24 00:00:00", tz=tz).timestamp())
    n = 1000  # 100 minutes at 6s
    grid_ts = t0 + np.arange(n, dtype=np.int64) * 6

    # True AC turns on for blocks [100:200], [400:500], [700:800]
    mains = np.full(n, 250.0, dtype=np.float32)
    for a, b in ((100, 200), (400, 500), (700, 800)):
        mains[a:b] += 1600.0

    # Submeter clock is shifted by +20 bins (+120 seconds) relative to Mains -> severe violations!
    sub = np.full(n, 0.0, dtype=np.float32)
    for a, b in ((120, 220), (420, 520), (720, 820)):
        sub[a:b] = 1600.0

    qc = QualityControlConfig()
    diag = diagnose_daily_skew(
        grid_ts, mains, sub, channel=5, name="ac_2", interval_seconds=6, qc=qc
    )
    assert len(diag) == 1
    assert diag[0]["quarantined"] is True
    assert diag[0]["best_lag_s"] == -120  # sub lags mains by 120s -> negative shift aligns


def test_combined_ac_target_provenance() -> None:
    mains = np.array([2500.0, 2000.0, 1500.0, 2000.0, np.nan], dtype=np.float32)
    y1 = np.array([1200.0, 1200.0, 1000.0, np.nan, 1000.0], dtype=np.float32)
    c1 = np.array([1, 1, 1, 0, 1], dtype=np.int8)
    y2 = np.array([1100.0, 0.0, 900.0, 1200.0, 1000.0], dtype=np.float32)
    c2 = np.array([1, 2, 1, 1, 1], dtype=np.int8)

    y_comb, c_comb, summary = build_combined_ac_target(mains, y1, c1, y2, c2, tolerance_w=100.0)

    # idx 0: both direct, sum=2300 <= 2600 -> DIRECT (1)
    assert c_comb[0] == LABEL_DIRECT_MEASURED and np.isclose(y_comb[0], 2300.0)
    # idx 1: ac1 direct + ac2 inferred OFF -> INFERRED (2), sum=1200
    assert c_comb[1] == LABEL_INFERRED_WALL_OFF and np.isclose(y_comb[1], 1200.0)
    # idx 2: sum=1900 > 1500 + 100 -> MASKED_SKEW_OR_EC (-2), NaN
    assert c_comb[2] == LABEL_MASKED_SKEW_OR_EC and np.isnan(y_comb[2])
    # idx 3: ac1 unknown -> UNKNOWN (0), NaN
    assert c_comb[3] == LABEL_UNKNOWN_OR_DROPOUT and np.isnan(y_comb[3])
    # idx 4: mains missing -> NaN
    assert np.isnan(y_comb[4])
    assert summary["sum_energy_violation_bins"] == 1


# ---------------------------------------------------------------------------
# 4. Lazy Sliding Windows: Midpoint (599), Endpoint (512), Stride, Masks, Batch
# ---------------------------------------------------------------------------


def test_lazy_windowing_midpoint_endpoint_and_mask_modes() -> None:
    n = 1200
    ts = 1371081600 + np.arange(n, dtype=np.int64) * 6
    mains = np.linspace(200.0, 1400.0, n, dtype=np.float32)
    # Inject a single missing Mains bin at index 700
    mains[700] = np.nan

    # Two targets: col 0 always direct; col 1 has inferred OFF at even indices, unknown at odd
    targets = np.zeros((n, 2), dtype=np.float32)
    targets[:, 0] = 100.0
    targets[:, 1] = np.where(np.arange(n) % 2 == 0, 0.0, np.nan)
    codes = np.zeros((n, 2), dtype=np.int8)
    codes[:, 0] = LABEL_DIRECT_MEASURED
    codes[:, 1] = np.where(np.arange(n) % 2 == 0, LABEL_INFERRED_WALL_OFF, LABEL_UNKNOWN_OR_DROPOUT)

    # Paper 1 baseline S2P midpoint (L=599 -> target_offset=299)
    spec_mid = WindowSpec(name="s2p_midpoint_599", window_length=599, mode="midpoint", stride=1)
    ds_mid = LazySlidingWindowDataset(
        timestamps=ts,
        mains=mains,
        targets=targets,
        label_codes=codes,
        target_names=("fridge", "ac_1"),
        window_spec=spec_mid,
        mask_mode="direct_only",
    )
    assert ds_mid.start_indices.ndim == 1
    assert len(ds_mid) > 0

    x0, y0, m0, t0 = ds_mid[0]
    assert x0.shape == (599,)
    assert y0.shape == (2,)
    assert m0.shape == (2,)
    assert t0 == int(ts[0 + 299])
    assert not np.any(np.isnan(x0))
    # In direct_only mode, col 1 (code=2) must be masked False and y[1] must be NaN
    assert bool(m0[0]) is True
    assert bool(m0[1]) is False
    assert np.isnan(y0[1])

    # Every window in ds_mid must avoid index 700 (missing Mains)
    for s in ds_mid.start_indices:
        assert not (s <= 700 < s + 599)

    # Proposed S2Pe causal endpoint (L=512 -> target_offset=511) with inferred_off enabled
    spec_end = WindowSpec(name="s2pe_causal_512", window_length=512, mode="endpoint", stride=4)
    ds_end = LazySlidingWindowDataset(
        timestamps=ts,
        mains=mains,
        targets=targets,
        label_codes=codes,
        target_names=("fridge", "ac_1"),
        window_spec=spec_end,
        mask_mode="with_inferred_off",
    )
    sample = ds_end[0]
    s0 = int(ds_end.start_indices[0])
    assert sample.x.shape == (512,)
    assert sample.target_timestamp == int(ts[s0 + 511])
    # Causal check: target_timestamp equals the LAST input timestamp in the window (zero look-ahead)
    assert sample.target_timestamp == int(ts[s0 + 512 - 1])

    # Verify get_batch matches __getitem__ exactly
    bx, by, bm, bts = ds_end.get_batch([0, 1, 2])
    assert bx.shape == (3, 512)
    for k in range(3):
        item = ds_end[k]
        assert np.allclose(bx[k], item.x)
        assert np.array_equal(bm[k], item.validity_mask)
        assert int(bts[k]) == item.target_timestamp
        assert np.allclose(by[k], item.y, equal_nan=True)


# ---------------------------------------------------------------------------
# 5. Split Isolation, Purge Buffer, & Zero Scaler Leakage
# ---------------------------------------------------------------------------


def test_split_isolation_purge_buffer_and_no_scaler_leakage() -> None:
    t0 = 1371081600
    # Valid splits with exact 3600s purge buffers
    good_splits = {
        "train": SplitSpec("train", "a", "b", t0, t0 + 6000),
        "val": SplitSpec("val", "c", "d", t0 + 9600, t0 + 15600),
        "test": SplitSpec("test", "e", "f", t0 + 19200, t0 + 25200),
    }
    audit = validate_split_boundaries(good_splits, purge_buffer_seconds=3600)
    assert audit["train_to_val_gap_seconds"] == 3600
    assert audit["val_to_test_gap_seconds"] == 3600

    # Insufficient purge buffer (< 3600s) MUST raise ValueError
    bad_splits = {
        "train": SplitSpec("train", "a", "b", t0, t0 + 6000),
        "val": SplitSpec("val", "c", "d", t0 + 9594, t0 + 15600),  # 3594s < 3600s
        "test": SplitSpec("test", "e", "f", t0 + 19200, t0 + 25200),
    }
    with pytest.raises(ValueError, match="purge buffer"):
        validate_split_boundaries(bad_splits, purge_buffer_seconds=3600)

    # Build grid and slice splits; inject huge outliers in val & test
    grid = build_regular_grid(t0, t0 + 25200, interval_seconds=6)
    mains = np.full(len(grid), 500.0, dtype=np.float32)
    mains[grid >= good_splits["val"].start_ts] = 99999.0  # massive outlier in val/test
    fridge = np.full(len(grid), 120.0, dtype=np.float32)
    fridge[grid >= good_splits["val"].start_ts] = 88888.0

    parts = slice_raw_splits(
        grid,
        mains,
        mains * 0.5,
        mains * 0.5,
        {"fridge": fridge},
        good_splits,
        purge_buffer_seconds=3600,
    )

    # Fit scaler strictly on train; outliers in val/test MUST have zero effect
    train_codes = {"fridge": np.ones(len(parts["train"]["timestamps"]), dtype=np.int8)}
    scaler = TargetAwareScaler(method="zscore").fit(
        parts["train"]["mains"],
        {"fridge": parts["train"]["raw_targets"]["fridge"]},
        train_codes,
        split_name="train",
        train_timestamps=parts["train"]["timestamps"],
    )
    assert np.isclose(scaler.mains_scaler.mean, 500.0)
    assert np.isclose(scaler.target_scalers_direct["fridge"].mean, 120.0)

    # Guardrail: attempting to fit on val or test MUST raise ValueError
    with pytest.raises(ValueError, match="exclusively on the 'train' split"):
        TargetAwareScaler().fit(
            parts["val"]["mains"],
            {"fridge": parts["val"]["raw_targets"]["fridge"]},
            {"fridge": np.ones(len(parts["val"]["timestamps"]), dtype=np.int8)},
            split_name="val",
        )

    # Verify lazy window split isolation (>= 3600s separation across ALL windows)
    wspec = WindowSpec(name="causal_32", window_length=32, mode="endpoint")
    ds_train = LazySlidingWindowDataset(
        timestamps=parts["train"]["timestamps"],
        mains=parts["train"]["mains"],
        targets=parts["train"]["raw_targets"]["fridge"],
        label_codes=train_codes["fridge"],
        target_names=("fridge",),
        window_spec=wspec,
        split_name="train",
    )
    ds_val = LazySlidingWindowDataset(
        timestamps=parts["val"]["timestamps"],
        mains=parts["val"]["mains"],
        targets=parts["val"]["raw_targets"]["fridge"],
        label_codes=np.ones(len(parts["val"]["timestamps"]), dtype=np.int8),
        target_names=("fridge",),
        window_spec=wspec,
        split_name="val",
    )
    iso = ds_train.verify_split_isolation(ds_val, min_gap_seconds=3600)
    assert iso["isolated"] is True
    assert iso["actual_input_gap_seconds"] >= 3600

    # If a later dataset overlaps or violates purge buffer, verify_split_isolation raises AssertionError
    with pytest.raises(AssertionError, match="Split leakage detected"):
        ds_train.verify_split_isolation(ds_train, min_gap_seconds=3600)


# ---------------------------------------------------------------------------
# 6. Normalisation, Exact Inverse Transform, NaN Preservation, & Persistence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["zscore", "minmax"])
def test_scaler_exact_inverse_and_nan_mask_preservation(tmp_path: Path, method: str) -> None:
    mains_tr = np.array([200.0, 500.0, 1200.0, np.nan, 2500.0], dtype=np.float32)
    y_fridge = np.array([10.0, 120.0, 150.0, np.nan, 5.0], dtype=np.float32)
    c_fridge = np.array([1, 1, 1, 0, 1], dtype=np.int8)
    y_ac = np.array([1600.0, 0.0, 1750.0, 0.0, np.nan], dtype=np.float32)
    c_ac = np.array([1, 2, 1, 2, 0], dtype=np.int8)

    scaler = TargetAwareScaler(method=method, eps=1e-6).fit(
        mains_tr,
        {"fridge": y_fridge, "ac_1": y_ac},
        {"fridge": c_fridge, "ac_1": c_ac},
        split_name="train",
    )

    # Save and reload JSON round-trip
    scaler_path = tmp_path / "scalers.json"
    scaler.save(scaler_path)
    loaded = TargetAwareScaler.load(scaler_path)

    # Mains round-trip & NaN preservation
    m_norm = loaded.transform_mains(mains_tr)
    assert np.isnan(m_norm[3])
    m_inv = loaded.inverse_transform_mains(m_norm)
    assert np.isnan(m_inv[3])
    assert np.allclose(m_inv, mains_tr, atol=1e-3, equal_nan=True)

    # Multi-target round-trip & mask preservation under both direct_only and with_inferred_off
    y_mat = np.column_stack([y_fridge, y_ac])
    mask_dir = np.column_stack([c_fridge == 1, c_ac == 1])
    y_norm_dir = loaded.transform_targets(
        y_mat, ("fridge", "ac_1"), mask=mask_dir, mask_mode="direct_only"
    )
    assert np.all(np.isnan(y_norm_dir[~mask_dir]))
    y_inv_dir = loaded.inverse_transform_targets(
        y_norm_dir, ("fridge", "ac_1"), mask=mask_dir, mask_mode="direct_only"
    )
    assert np.all(np.isnan(y_inv_dir[~mask_dir]))
    assert np.allclose(y_inv_dir[mask_dir], y_mat[mask_dir], atol=1e-3)

    # Direct vs with_inferred_off scalers for ac_1 must differ because inferred 0.0s lower the mean
    assert loaded.target_scalers_direct["ac_1"].mean > loaded.target_scalers_with_inferred_off["ac_1"].mean


def test_count_operating_cycles_bridges_brief_glitches() -> None:
    y = np.zeros(50, dtype=np.float32)
    y[5:12] = 150.0
    y[13:18] = 150.0  # 1-bin (6s) dip <= 30s -> bridged into same cycle 1
    y[30:40] = 160.0  # 12-bin (72s) gap > 30s -> distinct cycle 2
    valid = np.ones(50, dtype=bool)
    assert count_operating_cycles(y, valid, on_threshold_w=20.0, interval_seconds=6) == 2


# ---------------------------------------------------------------------------
# 7. End-to-End Synthetic Pipeline + Experimental Target Verification
# ---------------------------------------------------------------------------


def test_end_to_end_synthetic_pipeline_and_experimental_gating(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw" / "iawe" / "electricity"
    raw_dir.mkdir(parents=True)
    proc_dir = tmp_path / "data" / "processed" / "iawe_6s"
    ckpt_dir = proc_dir / "checkpoints"
    rep_dir = tmp_path / "reports"

    labels_lines = [
        "1 mains_1",
        "2 mains_2",
        "3 fridge",
        "4 air_conditioner_1",
        "5 air_conditioner_2",
        "7 laptop_computer",
        "10 television",
        "11 water_filter",
        "12 water_motor",
    ]
    (raw_dir / "labels.dat").write_text("\n".join(labels_lines) + "\n", encoding="utf-8")

    tz = ZoneInfo("Asia/Kolkata")
    # Build 3 short splits separated by >= 3600s purge buffers:
    # Train: 00:00:00..00:29:54 (300 bins)
    # Val:   01:30:00..01:59:54 (300 bins; gap = 3606s)
    # Test:  03:00:00..03:29:54 (300 bins; gap = 3606s)
    t_base = int(pd.Timestamp("2013-06-13 00:00:00", tz=tz).timestamp())
    ts_all = t_base + np.arange(0, 3 * 3600 + 1800, 6, dtype=np.int64)

    def _write_csv(ch: int, ts: np.ndarray, w: np.ndarray) -> None:
        df = pd.DataFrame({"timestamp": ts, "W": w})
        df.to_csv(raw_dir / f"{ch}.csv", index=False)

    # Mains 1 + Mains 2 = 2200 W baseline
    _write_csv(1, ts_all, np.full(len(ts_all), 1100.0))
    _write_csv(2, ts_all, np.full(len(ts_all), 1100.0))
    _write_csv(3, ts_all, np.where((np.arange(len(ts_all)) % 20) < 10, 140.0, 2.0))
    _write_csv(4, ts_all, np.full(len(ts_all), 900.0))
    _write_csv(5, ts_all, np.full(len(ts_all), 800.0))
    _write_csv(7, ts_all, np.full(len(ts_all), 45.0))
    _write_csv(10, ts_all, np.full(len(ts_all), 72.0))
    # Ch 11 (water_filter): active across ALL 3 splits -> MUST be included!
    _write_csv(11, ts_all, np.where((np.arange(len(ts_all)) % 10) < 5, 35.0, 2.0))
    # Ch 12 (water_motor): ONLY present during train (0 val/test labels, mirroring real iAWE) -> MUST be excluded!
    train_only_mask = ts_all <= (t_base + 1794)
    _write_csv(12, ts_all[train_only_mask], np.full(int(train_only_mask.sum()), 600.0))

    splits = {
        "train": SplitSpec("train", "2013-06-13 00:00:00", "2013-06-13 00:29:54", t_base, t_base + 1794),
        "val": SplitSpec("val", "2013-06-13 01:30:00", "2013-06-13 01:59:54", t_base + 5400, t_base + 7194),
        "test": SplitSpec("test", "2013-06-13 03:00:00", "2013-06-13 03:29:54", t_base + 10800, t_base + 12594),
    }

    cfg = PreprocessingConfig(
        repo_root=tmp_path,
        dataset_name="iAWE_synth",
        dataset_version="test",
        timezone="Asia/Kolkata",
        raw_electricity_dir=raw_dir,
        processed_output_dir=proc_dir,
        checkpoint_dir=ckpt_dir,
        reports_dir=rep_dir,
        chunk_size=500,
        interval_seconds=6,
        resampling_convention="causal_right",
        mains_max_raw_gap_seconds=5,
        aggregation="mean",
        mysql_null_marker="\\N",
        plausible_year_min=2013,
        plausible_year_max=2013,
        channel_max_watts={c: 10000.0 for c in (1, 2, 3, 4, 5, 7, 10, 11, 12)},
        mains_channels=(1, 2),
        primary_targets=(
            TargetSpec("fridge", 3, 20.0),
            TargetSpec("ac_1", 4, 50.0, wall_switched=True, inferred_off_mains_ceiling_w=1000.0, inferred_off_mains_drop_w=1000.0),
            TargetSpec("ac_2", 5, 50.0, wall_switched=True, inferred_off_mains_ceiling_w=1000.0, inferred_off_mains_drop_w=1000.0),
            TargetSpec("laptop", 7, 10.0),
            TargetSpec("television", 10, 20.0, wall_switched=True),
        ),
        combined_ac=CombinedTargetSpec(True, "total_ac", (4, 5), 50.0),
        experimental_targets=(
            TargetSpec("water_filter", 11, 10.0, min_split_direct_bins=50, min_split_on_bins=10),
            TargetSpec("water_motor", 12, 50.0, min_split_direct_bins=50, min_split_on_bins=10),
        ),
        qc=QualityControlConfig(),
        purge_buffer_seconds=3600,
        splits=splits,
        windows={
            "s2p_midpoint_31": WindowSpec("s2p_midpoint_31", 31, "midpoint"),
            "s2pe_causal_32": WindowSpec("s2pe_causal_32", 32, "endpoint"),
        },
        norm_method="zscore",
        norm_eps=1e-6,
    )

    summary = run_preprocessing_pipeline(cfg, force=True, run_window_audit=True)

    # Verify experimental target gating
    assert summary["experimental_target_decisions"]["water_filter"]["included_in_processed_splits"] is True
    assert summary["experimental_target_decisions"]["water_motor"]["included_in_processed_splits"] is False
    assert "water_filter" in summary["retained_target_names"]
    assert "water_motor" not in summary["retained_target_names"]
    assert "total_ac" in summary["retained_target_names"]

    # Verify saved loader works for primary_5, combined_ac_4, and primary_plus_experimental
    ds_p5 = load_processed_split(
        proc_dir, "test", window_spec=cfg.windows["s2pe_causal_32"], target_config="primary_5", apply_normalization=True
    )
    ds_cac = load_processed_split(
        proc_dir, "test", window_spec=cfg.windows["s2pe_causal_32"], target_config="combined_ac_4", apply_normalization=False
    )
    assert ds_p5.target_names == ("fridge", "ac_1", "ac_2", "laptop", "television")
    assert ds_cac.target_names == ("fridge", "total_ac", "laptop", "television")
    assert len(ds_p5) == 300 - 32 + 1
    # Check total_ac = 900 + 800 = 1700 W
    assert np.isclose(ds_cac[0].y[1], 1700.0)
    assert (rep_dir / "preprocessing_summary.json").exists()
    assert json.loads((proc_dir / "metadata.json").read_text(encoding="utf-8"))["excluded_experimental_targets"] == ["water_motor"]
