#!/usr/bin/env python3
"""Memory-efficient, chunk-based, checkpointed EDA pipeline for the official iAWE dataset.

Reads each raw iAWE electricity CSV (`1.csv`–`12.csv`) in a single chunked pass,
caches per-channel audit checkpoints and downsampled series in `data/processed/eda_cache/`,
and exports reproducible audit summaries to:
  - `reports/iawe_channel_audit.csv`
  - `reports/iawe_eda_summary.json`

Re-running the script resumes cleanly from existing checkpoints unless `--force` is passed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ELEC_DIR = REPO_ROOT / "data" / "raw" / "iawe" / "electricity"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "processed" / "eda_cache"
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports"

IST = ZoneInfo("Asia/Kolkata")
IST_OFFSET_SEC = 19_800  # UTC+05:30 = 5.5 * 3600
CHUNK_SIZE = 500_000

# Appliance-specific ON thresholds (Watts) grounded in rated standby vs active draw
ON_THRESHOLDS_W: dict[int, float] = {
    3: 20.0,   # fridge compressor (~75-140 W active, <5 W off)
    4: 50.0,   # air conditioner 1 (blower ~120 W, compressor ~1650-1950 W)
    5: 50.0,   # air conditioner 2 (blower ~140 W, compressor ~1600-1930 W)
    6: 20.0,   # washing machine (~150-574 W active)
    7: 10.0,   # laptop computer (~20-90 W active)
    8: 50.0,   # clothes iron (~1150-1290 W active heating)
    9: 20.0,   # kitchen outlets (~100-1390 W active)
    10: 20.0,  # television (~60-80 W active)
    11: 10.0,  # water filter RO pump (~20-57 W active, 0.36 W standby)
    12: 50.0,  # water motor (~590-844 W pump; 50 W captures low-power runs too)
}

HARDWARE_MAP: dict[int, str] = {
    1: "Schneider Electric EM6400 (Mains 1)",
    2: "Schneider Electric EM6400 (Mains 2)",
    3: "jPlug Smart Plug",
    4: "jPlug Smart Plug",
    5: "jPlug Smart Plug",
    6: "jPlug Smart Plug",
    7: "jPlug Smart Plug",
    8: "jPlug Smart Plug",
    9: "jPlug Smart Plug",
    10: "jPlug Smart Plug",
    11: "jPlug Smart Plug",
    12: "Current Cost CT Sensor",
}

# Fixed representative waveform windows (IST) verified on raw data
WAVEFORM_WINDOWS_IST: dict[str, tuple[int, str, str]] = {
    "ch3_fridge": (3, "2013-06-15 08:00:00", "2013-06-15 12:00:00"),
    "ch4_ac1": (4, "2013-06-08 22:00:00", "2013-06-09 02:00:00"),
    "ch5_ac2": (5, "2013-06-08 22:00:00", "2013-06-09 02:00:00"),
    "ch10_tv": (10, "2013-07-15 19:00:00", "2013-07-15 23:00:00"),
    "ch11_filter": (11, "2013-07-15 19:00:00", "2013-07-15 23:00:00"),
    "ch12_motor": (12, "2013-05-31 07:10:00", "2013-05-31 07:35:00"),
    "skew_m2": (2, "2013-07-02 00:12:00", "2013-07-02 00:28:00"),
    "skew_ch5": (5, "2013-07-02 00:12:00", "2013-07-02 00:28:00"),
    "gap_m1": (1, "2013-06-08 21:15:00", "2013-06-09 02:00:00"),
    "gap_m2": (2, "2013-06-08 21:15:00", "2013-06-09 02:00:00"),
    "gap_ch4": (4, "2013-06-08 21:15:00", "2013-06-09 02:00:00"),
}


def log(msg: str) -> None:
    now = time.strftime("%H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def load_labels(elec_dir: Path) -> dict[int, str]:
    labels: dict[int, str] = {}
    for line in (elec_dir / "labels.dat").read_text(encoding="utf-8").splitlines():
        if line.strip():
            cid_str, name = line.strip().split(" ", 1)
            labels[int(cid_str)] = name
    return labels


def compute_cycle_durations(
    ts: np.ndarray,
    w: np.ndarray,
    threshold_w: float,
    max_bridge_gap_s: int = 30,
) -> dict[str, Any]:
    """Extract contiguous ON-cycle durations (seconds) above `threshold_w`."""
    valid = np.isfinite(w) & (w >= 0.0) & (w <= 10_000.0)
    ts_v = ts[valid]
    w_v = w[valid]
    on_mask = w_v >= threshold_w
    on_ts = ts_v[on_mask]

    if len(on_ts) == 0:
        return {"n_cycles": 0, "durations_s": []}

    splits = np.where(np.diff(on_ts) > max_bridge_gap_s)[0] + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits - 1, [len(on_ts) - 1]))
    durations = (on_ts[ends] - on_ts[starts]).astype(np.int64)
    # Keep cycles spanning at least 10 seconds to exclude 1-sample switching glitches
    valid_dur = durations[durations >= 10]
    if len(valid_dur) == 0:
        return {"n_cycles": 0, "durations_s": []}

    return {
        "n_cycles": int(len(valid_dur)),
        "min_s": int(valid_dur.min()),
        "p25_s": round(float(np.percentile(valid_dur, 25)), 1),
        "median_s": round(float(np.median(valid_dur)), 1),
        "mean_s": round(float(np.mean(valid_dur)), 1),
        "p75_s": round(float(np.percentile(valid_dur, 75)), 1),
        "p90_s": round(float(np.percentile(valid_dur, 90)), 1),
        "max_s": int(valid_dur.max()),
        "durations_s": valid_dur.tolist()[:5000],
    }


def audit_single_channel(
    cid: int,
    label: str,
    elec_dir: Path,
    cache_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Chunk-read one iAWE channel CSV once and persist its checkpoint audit & minimal arrays."""
    ckpt_json = cache_dir / f"ch_{cid:02d}_audit.json"
    ckpt_npz = cache_dir / f"ch_{cid:02d}_tw.npz"
    if not force and ckpt_json.exists() and ckpt_npz.exists():
        log(f"  [CACHE HIT] Ch{cid:02d} ({label}) loaded from {ckpt_json.name}")
        return json.loads(ckpt_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    fpath = elec_dir / f"{cid}.csv"
    with fpath.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip().split(",")
        sample_row = fh.readline().strip()

    v_col = "VLN" if "VLN" in header else ("V" if "V" in header else None)
    has_elec_feats = all(c in header for c in ("VAR", "VA", "PF", "f")) and v_col is not None

    usecols = ["timestamp", "W"]
    if has_elec_feats:
        usecols += ["VAR", "VA", "PF", "f", v_col]

    ts_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    f_parts: list[np.ndarray] = []
    sig_samples: list[pd.DataFrame] = []

    raw_rows = 0
    na_ts_count = 0
    na_w_count = 0
    na_var_count = 0
    na_v_count = 0
    chunk_idx = 0
    rng = np.random.default_rng(100 + cid)

    for chunk in pd.read_csv(
        fpath,
        usecols=usecols,
        na_values="\\N",
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        chunk_idx += 1
        raw_rows += len(chunk)

        ts_s = pd.to_numeric(chunk["timestamp"], errors="coerce")
        w_s = pd.to_numeric(chunk["W"], errors="coerce")
        na_ts_count += int(ts_s.isna().sum())
        na_w_count += int(w_s.isna().sum())

        valid_ts = ts_s.notna()
        ts_arr = ts_s[valid_ts].to_numpy(dtype=np.int64)
        w_arr = w_s[valid_ts].to_numpy(dtype=np.float64)
        ts_parts.append(ts_arr)
        w_parts.append(w_arr)

        if has_elec_feats and v_col is not None:
            v_s = pd.to_numeric(chunk[v_col], errors="coerce")
            var_s = pd.to_numeric(chunk["VAR"], errors="coerce")
            va_s = pd.to_numeric(chunk["VA"], errors="coerce")
            pf_s = pd.to_numeric(chunk["PF"], errors="coerce")
            f_s = pd.to_numeric(chunk["f"], errors="coerce")
            na_v_count += int(v_s.isna().sum())
            na_var_count += int(var_s.isna().sum())

            if cid in (1, 2):
                v_parts.append(v_s[valid_ts].to_numpy(dtype=np.float32))
                f_parts.append(f_s[valid_ts].to_numpy(dtype=np.float32))
            else:
                # Sample active-state rows for electrical signature plane (memory bounded)
                on_m = valid_ts & (w_s > 10.0) & (w_s <= 6000.0) & (v_s > 50.0) & (v_s < 400.0)
                if on_m.any():
                    sub = pd.DataFrame({
                        "W": w_s[on_m].to_numpy(dtype=np.float32),
                        "VAR": var_s[on_m].to_numpy(dtype=np.float32),
                        "VA": va_s[on_m].to_numpy(dtype=np.float32),
                        "PF": pf_s[on_m].to_numpy(dtype=np.float32),
                        "V": v_s[on_m].to_numpy(dtype=np.float32),
                        "f": f_s[on_m].to_numpy(dtype=np.float32),
                    }).dropna()
                    if len(sub) > 8000:
                        take = rng.choice(len(sub), size=8000, replace=False)
                        sub = sub.iloc[take]
                    sig_samples.append(sub)

    ts_raw = np.concatenate(ts_parts) if ts_parts else np.array([], dtype=np.int64)
    w_raw = np.concatenate(w_parts) if w_parts else np.array([], dtype=np.float64)

    non_mono_raw = int((np.diff(ts_raw) < 0).sum()) if len(ts_raw) > 1 else 0
    _, uniq_idx = np.unique(ts_raw, return_index=True)
    dup_ts = int(len(ts_raw) - len(uniq_idx))
    uniq_idx.sort()

    # Chronological deduplicated arrays
    ts_dedup = ts_raw[uniq_idx]
    w_dedup = w_raw[uniq_idx]
    order = np.argsort(ts_dedup, kind="mergesort")
    ts_clean = ts_dedup[order]
    w_clean = w_dedup[order]

    # Plausible year check (2013 UTC bounds: 1356998400 .. 1388534399)
    out_of_2013 = int(((ts_clean < 1_356_998_400) | (ts_clean > 1_388_534_399)).sum())

    # Fast integer IST day & hour binning
    ist_sec = ts_clean + IST_OFFSET_SEC
    day_ids = ist_sec // 86_400
    uniq_days, day_cnts = np.unique(day_ids, return_counts=True)
    daily_counts = {
        pd.Timestamp((int(d) * 86_400) - IST_OFFSET_SEC, unit="s", tz="UTC").tz_convert(IST).strftime("%Y-%m-%d"): int(c)
        for d, c in zip(uniq_days, day_cnts)
    }

    # Sampling interval distribution
    diffs = np.diff(ts_clean) if len(ts_clean) > 1 else np.array([], dtype=np.int64)
    span_s = int(ts_clean[-1] - ts_clean[0] + 1) if len(ts_clean) > 1 else 0
    span_cov_pct = round(100.0 * len(ts_clean) / span_s, 2) if span_s > 0 else 0.0

    dt_buckets = {
        "1s": int((diffs == 1).sum()),
        "2_5s": int(((diffs >= 2) & (diffs <= 5)).sum()),
        "6_10s": int(((diffs >= 6) & (diffs <= 10)).sum()),
        "11_60s": int(((diffs >= 11) & (diffs <= 60)).sum()),
        "gt_60s": int((diffs > 60).sum()),
    }
    gap_gt5s = int((diffs > 5).sum())
    gap_gt60s = int((diffs > 60).sum())
    gap_gt3600s = int((diffs > 3600).sum())

    if len(diffs):
        u_dt, c_dt = np.unique(diffs, return_counts=True)
        mode_dt_s = float(u_dt[np.argmax(c_dt)])
        median_dt_s = float(np.median(diffs))
        max_gap_s = float(diffs.max())
    else:
        mode_dt_s = median_dt_s = max_gap_s = 0.0

    # Active power statistics
    w_fin = w_clean[np.isfinite(w_clean)]
    w_neg = int((w_fin < 0.0).sum())
    w_gt10k = int((w_fin > 10_000.0).sum())
    w_valid = w_fin[(w_fin >= 0.0) & (w_fin <= 10_000.0)]

    w_stats = {
        "min_raw": round(float(w_fin.min()), 3) if len(w_fin) else None,
        "p01": round(float(np.percentile(w_valid, 1)), 3) if len(w_valid) else None,
        "p05": round(float(np.percentile(w_valid, 5)), 3) if len(w_valid) else None,
        "median": round(float(np.median(w_valid)), 3) if len(w_valid) else None,
        "mean": round(float(np.mean(w_valid)), 3) if len(w_valid) else None,
        "std": round(float(np.std(w_valid)), 3) if len(w_valid) else None,
        "p95": round(float(np.percentile(w_valid, 95)), 3) if len(w_valid) else None,
        "p99": round(float(np.percentile(w_valid, 99)), 3) if len(w_valid) else None,
        "max_raw": round(float(w_fin.max()), 3) if len(w_fin) else None,
        "max_valid": round(float(w_valid.max()), 3) if len(w_valid) else None,
    }

    on_thresh = ON_THRESHOLDS_W.get(cid, 10.0)
    w_on = w_valid[w_valid >= on_thresh]
    active_gt10 = int((w_valid > 10.0).sum())
    active_on = int(len(w_on))
    on_stats = {
        "threshold_W": on_thresh,
        "active_rows_gt10W": active_gt10,
        "active_pct_gt10W": round(100.0 * active_gt10 / len(w_valid), 2) if len(w_valid) else 0.0,
        "active_rows_ge_thresh": active_on,
        "active_pct_ge_thresh": round(100.0 * active_on / len(w_valid), 2) if len(w_valid) else 0.0,
        "on_median_W": round(float(np.median(w_on)), 2) if len(w_on) else 0.0,
        "on_mean_W": round(float(np.mean(w_on)), 2) if len(w_on) else 0.0,
        "on_p95_W": round(float(np.percentile(w_on, 95)), 2) if len(w_on) else 0.0,
    }

    # Hourly active profile (for appliances)
    hrs_clean = ((ist_sec % 86_400) // 3600).astype(np.int32)
    valid_mask_arr = np.isfinite(w_clean) & (w_clean >= 0.0) & (w_clean <= 10_000.0)
    hourly_logged_counts = np.bincount(hrs_clean[valid_mask_arr], minlength=24)
    hourly_on_counts = np.bincount(hrs_clean[valid_mask_arr & (w_clean >= on_thresh)], minlength=24)
    hourly_sum_w = np.bincount(hrs_clean[valid_mask_arr], weights=w_clean[valid_mask_arr], minlength=24)
    hourly_mean_w = [
        round(float(hourly_sum_w[h] / hourly_logged_counts[h]), 2) if hourly_logged_counts[h] > 0 else 0.0
        for h in range(24)
    ]

    # Cycle duration statistics (submeters only)
    cycles = compute_cycle_durations(ts_clean, w_clean, on_thresh, max_bridge_gap_s=60 if cid == 12 else 30) if cid >= 3 else {}

    # Electrical signature stats & voltage anomalies
    elec_sig: dict[str, Any] = {}
    if cid in (1, 2) and v_parts:
        v_all = np.concatenate(v_parts)[uniq_idx][order]
        f_all = np.concatenate(f_parts)[uniq_idx][order]
        v_fin = v_all[np.isfinite(v_all)]
        f_fin = f_all[np.isfinite(f_all)]
        elec_sig = {
            "v_col": v_col,
            "v_zero_or_neg": int((v_fin <= 0).sum()),
            "v_lt_180": int((v_fin < 180).sum()),
            "v_gt_260": int((v_fin > 260).sum()),
            "v_median": round(float(np.median(v_fin)), 2) if len(v_fin) else None,
            "v_p01": round(float(np.percentile(v_fin, 1)), 2) if len(v_fin) else None,
            "v_p99": round(float(np.percentile(v_fin, 99)), 2) if len(v_fin) else None,
            "v_max": round(float(v_fin.max()), 2) if len(v_fin) else None,
            "f_median": round(float(np.median(f_fin)), 3) if len(f_fin) else None,
            "f_p01": round(float(np.percentile(f_fin, 1)), 3) if len(f_fin) else None,
            "f_p99": round(float(np.percentile(f_fin, 99)), 3) if len(f_fin) else None,
        }
        # Save voltage/freq histogram arrays for Mains 1
        if cid == 1:
            np.savez_compressed(cache_dir / "mains1_vf.npz", vln=v_all, freq=f_all)
    elif sig_samples:
        sig_df = pd.concat(sig_samples, ignore_index=True)
        if len(sig_df) > 12_000:
            sig_df = sig_df.sample(n=12_000, random_state=42)
        elec_sig = {
            "v_col": v_col,
            "active_sig_n": int(len(sig_df)),
            "W_med": round(float(sig_df["W"].median()), 2),
            "VAR_med": round(float(sig_df["VAR"].median()), 2),
            "VA_med": round(float(sig_df["VA"].median()), 2),
            "PF_med": round(float(sig_df["PF"].median()), 3),
            "V_med": round(float(sig_df["V"].median()), 2),
            "f_med": round(float(sig_df["f"].median()), 3),
        }
        sig_df.to_csv(cache_dir / f"ch_{cid:02d}_sig_sample.csv.gz", index=False, compression="gzip")

    # Save minimal (ts, W) compressed numpy cache + 1-minute downsampled series for fast plotting
    min_bins = ts_clean // 60
    # Compute 1-min median via pandas on valid values only
    vm = valid_mask_arr
    if vm.any():
        s_1m = pd.Series(w_clean[vm]).groupby(min_bins[vm]).median()
        ts_1m = (s_1m.index.to_numpy(dtype=np.int64) * 60)
        w_1m = s_1m.to_numpy(dtype=np.float32)
    else:
        ts_1m = np.array([], dtype=np.int64)
        w_1m = np.array([], dtype=np.float32)

    np.savez_compressed(
        ckpt_npz,
        ts=ts_clean,
        w=w_clean.astype(np.float32),
        ts_1m=ts_1m,
        w_1m=w_1m,
    )

    start_ist = pd.Timestamp(int(ts_clean[0]), unit="s", tz="UTC").tz_convert(IST).isoformat() if len(ts_clean) else None
    end_ist = pd.Timestamp(int(ts_clean[-1]), unit="s", tz="UTC").tz_convert(IST).isoformat() if len(ts_clean) else None

    # Total logged kWh (using clipped delta-t to avoid integrating across outages)
    max_dt_int = 30.0 if cid == 12 else 5.0
    ts_v = ts_clean[valid_mask_arr]
    w_v = w_clean[valid_mask_arr]
    if len(ts_v) > 1:
        dt_int = np.empty(len(ts_v), dtype=np.float64)
        dt_int[0] = 6.0 if cid == 12 else 1.0
        dt_int[1:] = np.clip(np.diff(ts_v), 0.0, max_dt_int)
        kwh_logged = round(float(np.sum(w_v * dt_int) / 3_600_000.0), 3)
    else:
        kwh_logged = 0.0

    # Active sample reservoir for fast boxplots (up to 40,000 samples > 10 W)
    w_gt10_arr = w_valid[w_valid > 10.0]
    if len(w_gt10_arr) > 40_000:
        w_gt10_sample = rng.choice(w_gt10_arr, size=40_000, replace=False).astype(np.float32)
    else:
        w_gt10_sample = w_gt10_arr.astype(np.float32)
    np.savez_compressed(cache_dir / f"ch_{cid:02d}_active_sample.npz", w_on=w_gt10_sample)

    audit: dict[str, Any] = {
        "channel": cid,
        "label": label,
        "hardware": HARDWARE_MAP.get(cid, "Unknown"),
        "file": f"{cid}.csv",
        "size_mb": round(fpath.stat().st_size / (1024 ** 2), 2),
        "columns": header,
        "n_cols": len(header),
        "sample_row": sample_row,
        "rows_raw": int(raw_rows),
        "na_timestamp": int(na_ts_count),
        "na_w": int(na_w_count),
        "na_var": int(na_var_count),
        "na_v": int(na_v_count),
        "dup_timestamps": int(dup_ts),
        "non_monotonic_raw": int(non_mono_raw),
        "out_of_2013": int(out_of_2013),
        "unique_timestamps": int(len(ts_clean)),
        "start_ist": start_ist,
        "end_ist": end_ist,
        "active_days": int(len(uniq_days)),
        "span_coverage_pct": span_cov_pct,
        "median_dt_s": median_dt_s,
        "mode_dt_s": mode_dt_s,
        "dt_buckets": dt_buckets,
        "gap_gt5s": gap_gt5s,
        "gap_gt60s": gap_gt60s,
        "gap_gt3600s": gap_gt3600s,
        "max_gap_s": max_gap_s,
        "w_neg_count": w_neg,
        "w_gt10k_count": w_gt10k,
        "w_stats": w_stats,
        "on_stats": on_stats,
        "kwh_total_logged": kwh_logged,
        "elec_signature": elec_sig,
        "cycles": {k: v for k, v in cycles.items() if k != "durations_s"},
        "cycle_durations_sample_s": cycles.get("durations_s", [])[:2000],
        "daily_counts": daily_counts,
        "hourly_logged_counts": hourly_logged_counts.tolist(),
        "hourly_on_counts": hourly_on_counts.tolist(),
        "hourly_mean_w": hourly_mean_w,
    }

    ckpt_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    log(
        f"  [DONE] Ch{cid:02d} ({label:16s}): {raw_rows:>9,} rows | "
        f"dup={dup_ts:,} | NaN_W={na_w_count} | med_dt={median_dt_s:.0f}s | {elapsed:.1f}s"
    )
    return audit


def run_cross_channel_analysis(
    labels: dict[int, str],
    audits: dict[int, dict[str, Any]],
    cache_dir: Path,
) -> dict[str, Any]:
    """Align Mains 1+2, compute energy balance, co-occurrence, clock skew, and gap semantics."""
    log("Aligning Mains 1 (1.csv) and Mains 2 (2.csv)...")
    d1 = np.load(cache_dir / "ch_01_tw.npz")
    d2 = np.load(cache_dir / "ch_02_tw.npz")

    ts1, w1_raw = d1["ts"], d1["w"].astype(np.float64)
    ts2, w2_raw = d2["ts"], d2["w"].astype(np.float64)

    m_ts, i1, i2 = np.intersect1d(ts1, ts2, assume_unique=True, return_indices=True)
    w1 = w1_raw[i1]
    w2 = w2_raw[i2]
    valid_both = np.isfinite(w1) & np.isfinite(w2) & (w1 >= 0.0) & (w2 >= 0.0)
    m_ts = m_ts[valid_both]
    w1 = w1[valid_both]
    w2 = w2[valid_both]
    w_tot = w1 + w2

    # Save aligned Mains 1s + 1m cache
    m_min_bins = m_ts // 60
    s_m1_1m = pd.Series(w1).groupby(m_min_bins).median()
    s_m2_1m = pd.Series(w2).groupby(m_min_bins).median()
    s_mt_1m = pd.Series(w_tot).groupby(m_min_bins).median()

    # Diurnal Mains statistics (hour of day IST)
    m_hrs = ((m_ts + IST_OFFSET_SEC) % 86_400) // 3600
    diurnal_mains = {}
    for h in range(24):
        mh = w_tot[m_hrs == h]
        diurnal_mains[str(h)] = {
            "count": int(len(mh)),
            "p25": round(float(np.percentile(mh, 25)), 2) if len(mh) else 0.0,
            "median": round(float(np.median(mh)), 2) if len(mh) else 0.0,
            "mean": round(float(np.mean(mh)), 2) if len(mh) else 0.0,
            "p75": round(float(np.percentile(mh, 75)), 2) if len(mh) else 0.0,
            "p90": round(float(np.percentile(mh, 90)), 2) if len(mh) else 0.0,
        }

    # Mains histograms (pre-binned for instant notebook plotting)
    hist_edges = np.linspace(0.0, 6000.0, 121)
    h1, _ = np.histogram(np.clip(w1, 0, 6000), bins=hist_edges, density=True)
    h2, _ = np.histogram(np.clip(w2, 0, 6000), bins=hist_edges, density=True)
    ht, _ = np.histogram(np.clip(w_tot, 0, 6000), bins=hist_edges, density=True)
    np.savez_compressed(
        cache_dir / "mains_summary.npz",
        hist_edges=hist_edges,
        hist_w1=h1,
        hist_w2=h2,
        hist_wtot=ht,
        ts_1m=(s_mt_1m.index.to_numpy(dtype=np.int64) * 60),
        w1_1m=s_m1_1m.to_numpy(dtype=np.float32),
        w2_1m=s_m2_1m.to_numpy(dtype=np.float32),
        wtot_1m=s_mt_1m.to_numpy(dtype=np.float32),
    )

    dt_m_all = np.empty(len(m_ts), dtype=np.float64)
    dt_m_all[0] = 1.0
    dt_m_all[1:] = np.clip(np.diff(m_ts), 0.0, 5.0)
    mains_1_kwh_dt = round(float(np.sum(w1 * dt_m_all) / 3_600_000.0), 2)
    mains_2_kwh_dt = round(float(np.sum(w2 * dt_m_all) / 3_600_000.0), 2)
    mains_tot_kwh_dt = round(float(np.sum(w_tot * dt_m_all) / 3_600_000.0), 2)
    mains_tot_kwh_naive1s = round(float(w_tot.sum() / 3_600_000.0), 2)
    mains_integrated_hours = round(float(dt_m_all.sum() / 3600.0), 2)

    mains_summary = {
        "m1_unique_ts": int(len(ts1)),
        "m2_unique_ts": int(len(ts2)),
        "common_ts": int(len(i1)),
        "aligned_valid_rows": int(len(m_ts)),
        "dropped_for_nan_in_either": int(len(i1) - len(m_ts)),
        "observed_sample_hours_naive1s": round(len(m_ts) / 3600.0, 2),
        "integrated_online_hours_dt5s": mains_integrated_hours,
        "mean_online_dt_s": round(float(dt_m_all.mean()), 3),
        "span_coverage_pct_rows": round(100.0 * len(m_ts) / float(m_ts[-1] - m_ts[0] + 1), 2),
        "span_coverage_pct_online_dt5s": round(100.0 * float(dt_m_all.sum()) / float(m_ts[-1] - m_ts[0] + 1), 2),
        "m1_near_zero_le_0_1W": int((w1 <= 0.1).sum()),
        "m2_near_zero_le_0_1W": int((w2 <= 0.1).sum()),
        "both_near_zero_le_1W": int((w_tot <= 1.0).sum()),
        "mains_1_kwh_dt": mains_1_kwh_dt,
        "mains_2_kwh_dt": mains_2_kwh_dt,
        "mains_total_kwh_dt": mains_tot_kwh_dt,
        "mains_total_kwh_naive1s": mains_tot_kwh_naive1s,
        "total_w_stats": {
            "min": round(float(w_tot.min()), 2),
            "p05": round(float(np.percentile(w_tot, 5)), 2),
            "median": round(float(np.median(w_tot)), 2),
            "mean": round(float(np.mean(w_tot)), 2),
            "std": round(float(np.std(w_tot)), 2),
            "p95": round(float(np.percentile(w_tot, 95)), 2),
            "p99": round(float(np.percentile(w_tot, 99)), 2),
            "max": round(float(w_tot.max()), 2),
        },
        "diurnal_total_w": diurnal_mains,
    }

    # Submeter alignment against Mains
    log("Computing submeter-to-Mains overlap, energy attribution, and 1-min aligned panel...")
    t_min_m, t_max_m = int(m_ts[0]), int(m_ts[-1])
    sub_overlap: list[dict[str, Any]] = []

    # Build 1-minute panel over core window (2013-06-13 to 2013-08-05)
    t_core0 = int(pd.Timestamp("2013-06-13 00:00:00", tz=IST).timestamp())
    t_core1 = int(pd.Timestamp("2013-08-05 21:00:00", tz=IST).timestamp())

    core_ts_1m = s_mt_1m.index.to_numpy(dtype=np.int64) * 60
    c_mask = (core_ts_1m >= t_core0) & (core_ts_1m <= t_core1)
    panel_1m = pd.DataFrame(
        {"Mains_Total": s_mt_1m.to_numpy(dtype=np.float32)[c_mask]},
        index=pd.Index(core_ts_1m[c_mask], name="ts"),
    )

    # Also store representative waveform slices for Ch 6 (washing machine) & Ch 8 (iron) dynamically
    waveform_slices: dict[str, np.ndarray] = {}

    # Save Mains waveform slices
    for key, (cid_w, s_str, e_str) in WAVEFORM_WINDOWS_IST.items():
        if cid_w in (1, 2):
            src_ts = ts1 if cid_w == 1 else ts2
            src_w = w1_raw if cid_w == 1 else w2_raw
            a = int(pd.Timestamp(s_str, tz=IST).timestamp())
            b = int(pd.Timestamp(e_str, tz=IST).timestamp())
            sl = (src_ts >= a) & (src_ts <= b) & np.isfinite(src_w)
            waveform_slices[f"{key}_ts"] = src_ts[sl]
            waveform_slices[f"{key}_w"] = src_w[sl].astype(np.float32)

    gap_semantics: dict[str, Any] = {}
    clock_lag_diagnostics: dict[str, Any] = {}

    for cid in range(3, 13):
        dc = np.load(cache_dir / f"ch_{cid:02d}_tw.npz")
        ts_c = dc["ts"]
        w_c = dc["w"].astype(np.float64)
        ts_1m = dc["ts_1m"]
        w_1m = dc["w_1m"]

        valid_c = np.isfinite(w_c) & (w_c >= 0.0) & (w_c <= 10_000.0)
        ts_v = ts_c[valid_c]
        w_v = w_c[valid_c]

        in_span = int(((ts_v >= t_min_m) & (ts_v <= t_max_m)).sum())
        after_mains = int((ts_v > t_max_m).sum())

        pos = np.searchsorted(m_ts, ts_v)
        in_b = pos < len(m_ts)
        matched = np.zeros(len(ts_v), dtype=bool)
        matched[in_b] = m_ts[pos[in_b]] == ts_v[in_b]

        vm_ts = ts_v[matched]
        vm_w = w_v[matched]
        vm_tot = w_tot[pos[matched]]

        max_dt = 30.0 if cid == 12 else 5.0
        if len(vm_ts) > 1:
            dt_m = np.empty(len(vm_ts), dtype=np.float64)
            dt_m[0] = 6.0 if cid == 12 else 1.0
            dt_m[1:] = np.clip(np.diff(vm_ts), 0.0, max_dt)
            kwh_m = round(float(np.sum(vm_w * dt_m) / 3_600_000.0), 2)
        else:
            kwh_m = 0.0

        # Also compute matched energy strictly inside core window (Jun 13 - Aug 5)
        in_core_sub = (vm_ts >= t_core0) & (vm_ts <= t_core1)
        if in_core_sub.sum() > 1:
            cts = vm_ts[in_core_sub]
            cw = vm_w[in_core_sub]
            cdt = np.empty(len(cts), dtype=np.float64)
            cdt[0] = 6.0 if cid == 12 else 1.0
            cdt[1:] = np.clip(np.diff(cts), 0.0, max_dt)
            kwh_core_m = round(float(np.sum(cw * cdt) / 3_600_000.0), 2)
        else:
            kwh_core_m = 0.0

        exceeds_mains = int((vm_w > vm_tot + 5.0).sum()) if len(vm_w) else 0

        sub_overlap.append({
            "channel": cid,
            "label": labels[cid],
            "rows_in_mains_span": in_span,
            "rows_after_mains_end": after_mains,
            "rows_matched_mains": int(len(vm_ts)),
            "matched_pct_of_mains": round(100.0 * len(vm_ts) / len(m_ts), 2),
            "kwh_during_mains_matched": kwh_m,
            "kwh_during_core_jun13_aug05": kwh_core_m,
            "rows_exceeding_mains_plus5W": exceeds_mains,
            "exceeds_pct_of_matched": round(100.0 * exceeds_mains / len(vm_ts), 2) if len(vm_ts) else 0.0,
        })

        # Join 1-min median to core panel
        col_name = f"Ch{cid}: {labels[cid]}"
        cm = (ts_1m >= t_core0) & (ts_1m <= t_core1)
        if cm.any():
            panel_1m[col_name] = pd.Series(w_1m[cm], index=ts_1m[cm]).reindex(panel_1m.index)
        else:
            panel_1m[col_name] = np.nan

        # Save fixed waveform slices
        for key, (cid_w, s_str, e_str) in WAVEFORM_WINDOWS_IST.items():
            if cid_w == cid:
                a = int(pd.Timestamp(s_str, tz=IST).timestamp())
                b = int(pd.Timestamp(e_str, tz=IST).timestamp())
                sl = (ts_v >= a) & (ts_v <= b) & (w_v <= 5000.0)
                waveform_slices[f"{key}_ts"] = ts_v[sl]
                waveform_slices[f"{key}_w"] = w_v[sl].astype(np.float32)

        # Auto-select richest active window for Ch 6 (washing machine) & Ch 8 (iron)
        if cid == 6:
            on_ts = ts_v[w_v > 50.0]
            hbins, hcnts = np.unique((on_ts // 3600) * 3600, return_counts=True)
            best_h = int(hbins[np.argmax(hcnts)])
            sl = (ts_v >= best_h - 600) & (ts_v <= best_h + 4200)
            waveform_slices["ch6_wm_ts"] = ts_v[sl]
            waveform_slices["ch6_wm_w"] = w_v[sl].astype(np.float32)
        elif cid == 8:
            on_ts = ts_v[w_v > 500.0]
            hbins, hcnts = np.unique((on_ts // 1800) * 1800, return_counts=True)
            best_h = int(hbins[np.argmax(hcnts)])
            sl = (ts_v >= best_h - 300) & (ts_v <= best_h + 1800)
            waveform_slices["ch8_iron_ts"] = ts_v[sl]
            waveform_slices["ch8_iron_w"] = w_v[sl].astype(np.float32)

        # Gap semantics for Ch 4 & Ch 5
        if cid in (4, 5):
            in_m = (ts_v >= t_min_m) & (ts_v <= t_max_m)
            ts_in, w_in = ts_v[in_m], w_v[in_m]
            g_idx = np.where(np.diff(ts_in) > 120)[0]
            wall_off = 0
            dropout_on = 0
            ambiguous = 0
            for gi in g_idx:
                tb, ta = int(ts_in[gi]), int(ts_in[gi + 1])
                wb = float(w_in[gi])
                lo = np.searchsorted(m_ts, tb + 10)
                hi = np.searchsorted(m_ts, ta - 10)
                if hi - lo < 5:
                    ambiguous += 1
                    continue
                med_mid = float(np.median(w_tot[lo:hi]))
                plo = np.searchsorted(m_ts, tb - 30)
                phi = np.searchsorted(m_ts, tb)
                pre_m = float(np.median(w_tot[plo:phi])) if phi > plo else np.nan
                if wb > 500.0 and med_mid > 1500.0:
                    dropout_on += 1
                elif wb < 100.0 or (np.isfinite(pre_m) and (pre_m - med_mid > 800.0)):
                    wall_off += 1
                else:
                    ambiguous += 1
            gap_semantics[f"ch{cid}"] = {
                "total_gaps_gt120s_in_mains": int(len(g_idx)),
                "likely_wall_switched_off": wall_off,
                "likely_dropout_while_on": dropout_on,
                "ambiguous_or_mains_missing": ambiguous,
            }

        # Lag curve diagnostic for Ch 5 on representative synchronized vs drifted dates
        if cid == 5:
            lag_grid = list(range(-900, 901, 15))
            curves = {}
            for day in ("2013-06-08", "2013-07-02", "2013-07-16", "2013-07-24", "2013-08-04"):
                d0 = int(pd.Timestamp(f"{day} 00:00:00", tz=IST).timestamp())
                d1_ts = int(pd.Timestamp(f"{day} 23:59:59", tz=IST).timestamp())
                grid = np.arange(d0, d1_ts + 1, dtype=np.int64)
                # Vectorized reindex onto 1s day grid
                mg = np.full(len(grid), np.nan, dtype=np.float64)
                cg = np.full(len(grid), np.nan, dtype=np.float64)
                mm = (m_ts >= d0) & (m_ts <= d1_ts)
                cm_day = (ts_v >= d0) & (ts_v <= d1_ts)
                mg[m_ts[mm] - d0] = w_tot[mm]
                cg[ts_v[cm_day] - d0] = w_v[cm_day]

                corrs = []
                for lag in lag_grid:
                    if lag >= 0:
                        a, b = cg[: len(cg) - lag], mg[lag:]
                    else:
                        a, b = cg[-lag:], mg[: len(mg) + lag]
                    vld = np.isfinite(a) & np.isfinite(b)
                    if vld.sum() > 300 and np.std(a[vld]) > 50 and np.std(b[vld]) > 50:
                        corrs.append(round(float(np.corrcoef(a[vld], b[vld])[0, 1]), 4))
                    else:
                        corrs.append(None)
                valid_pairs = [(lag, r) for lag, r in zip(lag_grid, corrs) if r is not None]
                best_lag, best_r = max(valid_pairs, key=lambda x: x[1]) if valid_pairs else (0, None)
                lag0_r = corrs[lag_grid.index(0)]
                curves[day] = {
                    "lag0_corr": lag0_r,
                    "best_lag_s": best_lag,
                    "best_corr": best_r,
                    "corrs": corrs,
                }
            clock_lag_diagnostics["ch5_lag_grid_s"] = lag_grid
            clock_lag_diagnostics["ch5_by_day"] = curves

    # Save core 1-min panel & waveform slices for instant notebook visualisation
    panel_1m.to_csv(cache_dir / "core_panel_1min.csv.gz", compression="gzip")
    np.savez_compressed(cache_dir / "waveform_slices.npz", **waveform_slices)

    # Simultaneous appliance co-occurrence matrix on core window (Jun 13 - Aug 5)
    app_cols = [c for c in panel_1m.columns if c != "Mains_Total"]
    on_df = pd.DataFrame(index=panel_1m.index)
    for col in app_cols:
        cid_num = int(col.split(":")[0].replace("Ch", ""))
        on_df[col] = panel_1m[col].fillna(0.0) >= ON_THRESHOLDS_W.get(cid_num, 10.0)

    co_cond: dict[str, dict[str, float]] = {}
    for a in app_cols:
        denom = max(int(on_df[a].sum()), 1)
        co_cond[a] = {
            b: round(100.0 * float((on_df[a] & on_df[b]).sum()) / denom, 1)
            for b in app_cols
        }

    # Core window (Jun 13 – Aug 5) Mains & submeter energy share (consistent dt<=5s integration)
    core_m_mask = (m_ts >= t_core0) & (m_ts <= t_core1)
    core_m_ts = m_ts[core_m_mask]
    core_m_w = w_tot[core_m_mask]
    core_dt = np.empty(len(core_m_ts), dtype=np.float64)
    core_dt[0] = 1.0
    core_dt[1:] = np.clip(np.diff(core_m_ts), 0.0, 5.0)
    core_mains_kwh_dt = round(float(np.sum(core_m_w * core_dt) / 3_600_000.0), 2)

    total_sub_kwh = round(sum(r["kwh_during_mains_matched"] for r in sub_overlap), 2)
    core_sub_kwh = round(sum(r["kwh_during_core_jun13_aug05"] for r in sub_overlap), 2)
    residual_kwh_dt = round(mains_tot_kwh_dt - total_sub_kwh, 2)
    core_residual_kwh_dt = round(core_mains_kwh_dt - core_sub_kwh, 2)

    energy_balance = {
        "total_mains_kwh_dt": mains_tot_kwh_dt,
        "total_mains_kwh_naive1s": mains_tot_kwh_naive1s,
        "total_submetered_kwh_matched": total_sub_kwh,
        "submetered_share_pct_of_full_mains": round(100.0 * total_sub_kwh / mains_tot_kwh_dt, 2),
        "unmonitored_residual_kwh_full": residual_kwh_dt,
        "unmonitored_residual_pct_full": round(100.0 * residual_kwh_dt / mains_tot_kwh_dt, 2),
        "core_window_jun13_aug05_mains_kwh_dt": core_mains_kwh_dt,
        "core_window_jun13_aug05_submetered_kwh": core_sub_kwh,
        "core_window_submetered_share_pct": round(100.0 * core_sub_kwh / core_mains_kwh_dt, 2),
        "core_window_unmonitored_residual_kwh": core_residual_kwh_dt,
        "core_window_unmonitored_residual_pct": round(100.0 * core_residual_kwh_dt / core_mains_kwh_dt, 2),
    }

    # Core window hourly coverage for Mains, Ch3, Ch7
    core_days = (t_core1 - t_core0) / 86_400.0
    hourly_cov_core: dict[str, list[float]] = {}
    for cid_cov, name_cov in ((1, "Mains 1+2 (EM6400)"), (3, "Ch3: Fridge (jPlug)"), (7, "Ch7: Laptop (jPlug)")):
        ts_cov = np.load(cache_dir / f"ch_{cid_cov:02d}_tw.npz")["ts"]
        ts_cov = ts_cov[(ts_cov >= t_core0) & (ts_cov < t_core1)]
        h_cov = ((ts_cov + IST_OFFSET_SEC) % 86_400) // 3600
        cnt = np.bincount(h_cov, minlength=24)
        hourly_cov_core[name_cov] = [round(100.0 * float(c) / (core_days * 3600.0), 2) for c in cnt]

    return {
        "mains_alignment": mains_summary,
        "energy_balance": energy_balance,
        "submeter_overlap": sub_overlap,
        "gap_semantics": gap_semantics,
        "clock_lag_diagnostics": clock_lag_diagnostics,
        "co_occurrence_conditional_pct": co_cond,
        "hourly_coverage_core_pct": hourly_cov_core,
    }


def export_reports(
    audits: dict[int, dict[str, Any]],
    cross: dict[str, Any],
    reports_dir: Path,
) -> tuple[Path, Path]:
    """Write lightweight git-trackable CSV and JSON audit reports to `reports/`."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    overlap_by_ch = {r["channel"]: r for r in cross["submeter_overlap"]}

    rows = []
    for cid in sorted(audits):
        a = audits[cid]
        ov = overlap_by_ch.get(cid, {})
        cy = a.get("cycles", {})
        es = a.get("elec_signature", {})
        rows.append({
            "channel": cid,
            "label": a["label"],
            "hardware": a["hardware"],
            "size_mb": a["size_mb"],
            "n_cols": a["n_cols"],
            "columns": "|".join(a["columns"]),
            "rows_raw": a["rows_raw"],
            "na_w": a["na_w"],
            "dup_timestamps": a["dup_timestamps"],
            "non_monotonic_raw": a["non_monotonic_raw"],
            "w_neg_count": a["w_neg_count"],
            "w_gt10k_count": a["w_gt10k_count"],
            "start_ist": a["start_ist"],
            "end_ist": a["end_ist"],
            "active_days": a["active_days"],
            "span_coverage_pct": a["span_coverage_pct"],
            "median_dt_s": a["median_dt_s"],
            "mode_dt_s": a["mode_dt_s"],
            "gap_gt60s": a["gap_gt60s"],
            "gap_gt3600s": a["gap_gt3600s"],
            "max_gap_h": round(a["max_gap_s"] / 3600.0, 2),
            "w_median": a["w_stats"]["median"],
            "w_mean": a["w_stats"]["mean"],
            "w_p95": a["w_stats"]["p95"],
            "w_max_valid": a["w_stats"]["max_valid"],
            "w_max_raw": a["w_stats"]["max_raw"],
            "on_threshold_w": a["on_stats"]["threshold_W"],
            "active_pct_ge_thresh": a["on_stats"]["active_pct_ge_thresh"],
            "on_median_w": a["on_stats"]["on_median_W"],
            "pf_median_active": es.get("PF_med"),
            "var_median_active": es.get("VAR_med"),
            "n_on_cycles": cy.get("n_cycles"),
            "cycle_median_s": cy.get("median_s"),
            "cycle_p90_s": cy.get("p90_s"),
            "rows_matched_mains": ov.get("rows_matched_mains"),
            "rows_after_mains_end": ov.get("rows_after_mains_end"),
            "kwh_matched_mains": ov.get("kwh_during_mains_matched"),
            "kwh_total_logged": a["kwh_total_logged"],
            "rows_exceeding_mains_plus5W": ov.get("rows_exceeding_mains_plus5W"),
        })

    csv_path = reports_dir / "iawe_channel_audit.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # Compact summary JSON (exclude large daily_counts/cycle lists? Keep daily_counts & trimmed summary)
    summary_payload = {
        "dataset": "iAWE (Indian Dataset for Ambient Water and Energy, v1.0.0)",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mains_alignment": cross["mains_alignment"],
        "energy_balance": cross["energy_balance"],
        "submeter_overlap": cross["submeter_overlap"],
        "gap_semantics": cross["gap_semantics"],
        "clock_lag_diagnostics": {
            "ch5_by_day_summary": {
                day: {k: v for k, v in info.items() if k != "corrs"}
                for day, info in cross["clock_lag_diagnostics"].get("ch5_by_day", {}).items()
            }
        },
        "co_occurrence_conditional_pct": cross["co_occurrence_conditional_pct"],
        "channels": {
            str(cid): {
                k: v
                for k, v in audits[cid].items()
                if k not in ("daily_counts", "cycle_durations_sample_s")
            }
            for cid in sorted(audits)
        },
    }
    json_path = reports_dir / "iawe_eda_summary.json"
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Full cross-channel cache (including lag curves) for notebook plotting
    return csv_path, json_path


def run_pipeline(
    elec_dir: Path = DEFAULT_ELEC_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    force: bool = False,
) -> dict[str, Any]:
    """Execute the complete chunked, cached iAWE EDA pipeline."""
    t_start = time.perf_counter()
    if not elec_dir.exists():
        raise FileNotFoundError(
            f"Raw iAWE electricity directory not found: {elec_dir}. "
            "Run `python scripts/download_datasets.py --dataset iawe` first."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels(elec_dir)
    log(f"Starting chunked EDA audit across {len(labels)} iAWE channels (chunksize={CHUNK_SIZE:,})...")

    audits: dict[int, dict[str, Any]] = {}
    for idx, cid in enumerate(sorted(labels), start=1):
        log(f"[{idx:02d}/{len(labels):02d}] Processing Ch{cid:02d} ({labels[cid]})...")
        audits[cid] = audit_single_channel(cid, labels[cid], elec_dir, cache_dir, force=force)

    cross_cache = cache_dir / "cross_channel_analysis.json"
    if not force and cross_cache.exists() and (cache_dir / "mains_summary.npz").exists() and (cache_dir / "waveform_slices.npz").exists():
        log("[CACHE HIT] Loaded cross-channel alignment & diagnostics from cache.")
        cross = json.loads(cross_cache.read_text(encoding="utf-8"))
    else:
        cross = run_cross_channel_analysis(labels, audits, cache_dir)
        cross_cache.write_text(json.dumps(cross, indent=2), encoding="utf-8")

    csv_path, json_path = export_reports(audits, cross, reports_dir)
    total_s = time.perf_counter() - t_start
    log(f"EDA pipeline completed in {total_s:.1f}s.")
    log(f"  -> {csv_path}")
    log(f"  -> {json_path}")
    return {"audits": audits, "cross": cross, "csv_path": str(csv_path), "json_path": str(json_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chunked, checkpointed EDA audit on iAWE.")
    parser.add_argument("--elec-dir", type=Path, default=DEFAULT_ELEC_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--force", action="store_true", help="Ignore cached checkpoints and recompute.")
    args = parser.parse_args()

    run_pipeline(
        elec_dir=args.elec_dir,
        cache_dir=args.cache_dir,
        reports_dir=args.reports_dir,
        force=args.force,
    )


if __name__ == "__main__":
    main()
