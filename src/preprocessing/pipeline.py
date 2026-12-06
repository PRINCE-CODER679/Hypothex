"""End-to-end, resumable, leakage-free Phase 2 preprocessing pipeline for HYPOTHEX."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .alignment import align_and_combine_mains, build_regular_grid, causal_resample_to_grid
from .cleaning import ChannelCleaningStats, load_and_clean_channel_csv, load_channel_labels
from .config import PreprocessingConfig, WindowSpec, load_preprocessing_config
from .normalization import TargetAwareScaler
from .quality_control import (
    LABEL_DIRECT_MEASURED,
    LABEL_INFERRED_WALL_OFF,
    LABEL_MASKED_ANOMALY,
    LABEL_MASKED_SKEW_OR_EC,
    LABEL_UNKNOWN_OR_DROPOUT,
    TargetQCStats,
    apply_target_quality_control,
    build_combined_ac_target,
)
from .splits import (
    SplitData,
    compute_split_statistics,
    evaluate_experimental_targets,
    slice_raw_splits,
    validate_split_boundaries,
)
from .windowing import LazySlidingWindowDataset

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None

logger = logging.getLogger(__name__)


def _current_rss_mb() -> float | None:
    if psutil is None:
        return None
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)


def _peak_rss_mb() -> float | None:
    if psutil is None:
        return None
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None)
    if peak is None:
        peak = mi.rss
    return round(peak / (1024 * 1024), 2)


def _load_or_clean_channel(
    cfg: PreprocessingConfig,
    channel: int,
    label: str,
    *,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, ChannelCleaningStats, bool]:
    """Load cleaned channel arrays from checkpoint if available, else stream & clean CSV."""
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cfg.checkpoint_dir / f"ch_{channel:02d}_clean.npz"
    stats_path = cfg.checkpoint_dir / f"ch_{channel:02d}_clean_stats.json"

    if not force and npz_path.exists() and stats_path.exists():
        data = np.load(npz_path)
        stats_dict = json.loads(stats_path.read_text(encoding="utf-8"))
        return data["ts"], data["w"], ChannelCleaningStats(**stats_dict), True

    csv_path = cfg.raw_electricity_dir / f"{channel}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Expected raw channel CSV not found: {csv_path}")

    max_cap = cfg.channel_max_watts.get(channel, 10_000.0)
    ts, w, stats = load_and_clean_channel_csv(
        csv_path,
        channel=channel,
        label=label,
        max_watts_cap=max_cap,
        chunk_size=cfg.chunk_size,
        mysql_null_marker=cfg.mysql_null_marker,
        plausible_year_min=cfg.plausible_year_min,
        plausible_year_max=cfg.plausible_year_max,
    )
    np.savez_compressed(npz_path, ts=ts, w=w)
    stats_path.write_text(json.dumps(stats.to_dict(), indent=2), encoding="utf-8")
    return ts, w, stats, False


def _aggregate_qc_stats_across_splits(
    per_split_qc: dict[str, dict[str, TargetQCStats]],
    target_names: list[str],
) -> dict[str, dict[str, Any]]:
    """Roll up per-split TargetQCStats into overall before/after QC totals."""
    agg: dict[str, dict[str, Any]] = {}
    for tname in target_names:
        parts = [per_split_qc[s][tname] for s in ("train", "val", "test") if tname in per_split_qc[s]]
        if not parts:
            continue
        total_grid = sum(p.total_grid_bins for p in parts)
        mains_valid = sum(p.mains_valid_bins for p in parts)
        raw_meas = sum(p.raw_measured_bins_on_valid_mains for p in parts)
        pt_viol = sum(p.point_energy_violation_bins for p in parts)
        buf_viol = sum(p.edge_buffered_violation_bins for p in parts)
        q_days: list[str] = []
        for p in parts:
            q_days.extend(p.quarantined_skew_days)
        q_bins = sum(p.quarantined_skew_bins for p in parts)
        ret_dir = sum(p.retained_direct_valid_bins for p in parts)
        inf_off = sum(p.inferred_wall_off_bins for p in parts)
        unk = sum(p.unknown_or_dropout_bins for p in parts)
        usable = ret_dir + inf_off
        agg[tname] = {
            "channel": parts[0].channel,
            "total_split_grid_bins": total_grid,
            "mains_valid_bins": mains_valid,
            "raw_measured_bins_on_valid_mains": raw_meas,
            "raw_measured_pct_of_valid_mains": round(100.0 * raw_meas / max(mains_valid, 1), 2),
            "point_energy_violation_bins": pt_viol,
            "edge_buffered_violation_bins": buf_viol,
            "quarantined_skew_days": sorted(set(q_days)),
            "quarantined_skew_bins": q_bins,
            "retained_direct_valid_bins": ret_dir,
            "retained_direct_pct_of_valid_mains": round(100.0 * ret_dir / max(mains_valid, 1), 2),
            "inferred_wall_off_bins": inf_off,
            "inferred_wall_off_pct_of_valid_mains": round(100.0 * inf_off / max(mains_valid, 1), 2),
            "unknown_or_dropout_bins": unk,
            "total_usable_with_inferred_off_bins": usable,
            "total_usable_with_inferred_off_pct": round(100.0 * usable / max(mains_valid, 1), 2),
            "per_split": {s: per_split_qc[s][tname].to_dict() for s in ("train", "val", "test")},
        }
    return agg


def run_preprocessing_pipeline(
    cfg: PreprocessingConfig,
    *,
    force: bool = False,
    run_window_audit: bool = True,
) -> dict[str, Any]:
    """Execute the complete Phase 2 preprocessing pipeline and return the structured summary."""
    t_start = time.perf_counter()
    stage_timings: dict[str, float] = {}
    rss_snapshots_mb: dict[str, float | None] = {"start": _current_rss_mb()}

    cfg.processed_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 1: Chunked ingestion & cleaning with per-channel checkpoints
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    labels = load_channel_labels(cfg.raw_electricity_dir)
    cleaned_channels: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    cleaning_stats: dict[str, dict[str, Any]] = {}
    checkpoint_hits: list[int] = []

    logger.info("Stage 1: Cleaning %d channels from %s", len(cfg.all_monitored_channels), cfg.raw_electricity_dir)
    for ch in cfg.all_monitored_channels:
        lbl = labels.get(ch, f"channel_{ch}")
        ts_c, w_c, st, from_ckpt = _load_or_clean_channel(cfg, ch, lbl, force=force)
        cleaned_channels[ch] = (ts_c, w_c)
        cleaning_stats[str(ch)] = st.to_dict()
        if from_ckpt:
            checkpoint_hits.append(ch)
        logger.info(
            "  Ch %2d (%-16s): raw=%9d | valid_unique=%9d | neg=%d | spike=%d | dup=%d | inv=%d %s",
            ch,
            lbl,
            st.raw_rows,
            st.retained_valid_w_rows,
            st.negative_w_masked,
            st.saturation_spike_w_masked,
            st.duplicate_timestamps_removed,
            st.non_monotonic_inversions_raw,
            "[checkpoint]" if from_ckpt else "[fresh]",
        )
    stage_timings["stage1_clean_channels_s"] = round(time.perf_counter() - t0, 3)
    rss_snapshots_mb["after_stage1_clean"] = _current_rss_mb()

    # ------------------------------------------------------------------
    # Stage 2: Mains alignment & strictly causal 6s resampling
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    grid_ts = build_regular_grid(
        cfg.splits["train"].start_ts,
        cfg.splits["test"].end_ts,
        cfg.interval_seconds,
    )
    m1_ch, m2_ch = cfg.mains_channels
    ts1, w1 = cleaned_channels[m1_ch]
    ts2, w2 = cleaned_channels[m2_ch]

    mains_grid, m1_grid, m2_grid, _m_cnt, mains_stats = align_and_combine_mains(
        ts1,
        w1,
        ts2,
        w2,
        grid_ts=grid_ts,
        interval_seconds=cfg.interval_seconds,
        aggregation=cfg.aggregation,
    )
    logger.info(
        "Stage 2: Aligned Mains (Ch %d + Ch %d) -> %d valid %ds bins (%.2f%%)",
        m1_ch,
        m2_ch,
        mains_stats.grid_valid_mains_bins,
        cfg.interval_seconds,
        mains_stats.grid_valid_pct,
    )

    all_target_specs = cfg.primary_targets + cfg.experimental_targets
    raw_resampled_targets: dict[str, np.ndarray] = {}
    for spec in all_target_specs:
        ts_t, w_t = cleaned_channels[spec.channel]
        val_grid, _ = causal_resample_to_grid(
            ts_t,
            w_t,
            grid_ts,
            cfg.interval_seconds,
            aggregation=cfg.aggregation,
        )
        raw_resampled_targets[spec.name] = val_grid

    # Release raw 1s arrays early to keep peak RAM low
    cleaned_channels.clear()
    stage_timings["stage2_align_and_resample_s"] = round(time.perf_counter() - t0, 3)
    rss_snapshots_mb["after_stage2_resample"] = _current_rss_mb()

    # ------------------------------------------------------------------
    # Stage 3: Strict chronological splitting BEFORE QC and scalers
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    purge_audit = validate_split_boundaries(cfg.splits, purge_buffer_seconds=cfg.purge_buffer_seconds)
    raw_splits = slice_raw_splits(
        grid_ts,
        mains_grid,
        m1_grid,
        m2_grid,
        raw_resampled_targets,
        cfg.splits,
        purge_buffer_seconds=cfg.purge_buffer_seconds,
    )
    stage_timings["stage3_chronological_split_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Stage 4: Per-split quality control, skew diagnostics, & combined AC
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    splits_qc: dict[str, SplitData] = {}
    per_split_qc_stats: dict[str, dict[str, TargetQCStats]] = {}
    combined_ac_qc_by_split: dict[str, dict[str, Any]] = {}
    all_daily_skew_rows: list[dict[str, Any]] = []

    for sname in ("train", "val", "test"):
        part = raw_splits[sname]
        ts_s = part["timestamps"]
        m_s = part["mains"]
        y_dict: dict[str, np.ndarray] = {}
        c_dict: dict[str, np.ndarray] = {}
        qc_dict: dict[str, TargetQCStats] = {}

        for spec in all_target_specs:
            y_cln, codes, qst, daily_rows = apply_target_quality_control(
                ts_s,
                m_s,
                part["raw_targets"][spec.name],
                spec,
                interval_seconds=cfg.interval_seconds,
                qc=cfg.qc,
                tz_name=cfg.timezone,
            )
            y_dict[spec.name] = y_cln
            c_dict[spec.name] = codes
            qc_dict[spec.name] = qst
            for row in daily_rows:
                row_with_split = {"split": sname, **row}
                all_daily_skew_rows.append(row_with_split)

        if cfg.combined_ac.enabled:
            y_cac, code_cac, cac_summary = build_combined_ac_target(
                m_s,
                y_dict["ac_1"],
                c_dict["ac_1"],
                y_dict["ac_2"],
                c_dict["ac_2"],
                tolerance_w=cfg.qc.energy_violation_tolerance_w,
            )
            y_dict[cfg.combined_ac.name] = y_cac
            c_dict[cfg.combined_ac.name] = code_cac
            combined_ac_qc_by_split[sname] = cac_summary

        splits_qc[sname] = SplitData(
            name=sname,
            spec=part["spec"],
            timestamps=ts_s,
            mains=m_s,
            mains_1=part["mains_1"],
            mains_2=part["mains_2"],
            targets=y_dict,
            label_codes=c_dict,
        )
        per_split_qc_stats[sname] = qc_dict

    stage_timings["stage4_quality_control_s"] = round(time.perf_counter() - t0, 3)
    rss_snapshots_mb["after_stage4_qc"] = _current_rss_mb()

    # ------------------------------------------------------------------
    # Stage 5: Split coverage statistics & experimental target gating
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    target_thresholds: dict[str, float] = {spec.name: spec.on_threshold_w for spec in all_target_specs}
    if cfg.combined_ac.enabled:
        target_thresholds[cfg.combined_ac.name] = cfg.combined_ac.on_threshold_w

    split_stats: dict[str, dict[str, Any]] = {
        sname: compute_split_statistics(
            splits_qc[sname],
            target_thresholds=target_thresholds,
            interval_seconds=cfg.interval_seconds,
        )
        for sname in ("train", "val", "test")
    }

    experimental_decisions = evaluate_experimental_targets(split_stats, cfg.experimental_targets)
    included_experimental = [
        name for name, dec in experimental_decisions.items() if dec["included_in_processed_splits"]
    ]
    excluded_experimental = [
        name for name, dec in experimental_decisions.items() if not dec["included_in_processed_splits"]
    ]
    logger.info(
        "Stage 5: Experimental targets -> included=%s | excluded=%s",
        included_experimental,
        excluded_experimental,
    )

    primary_names = [spec.name for spec in cfg.primary_targets]
    retained_target_names = list(primary_names)
    if cfg.combined_ac.enabled:
        retained_target_names.append(cfg.combined_ac.name)
    retained_target_names.extend(included_experimental)

    target_configurations: dict[str, list[str]] = {
        "primary_5": list(primary_names),
    }
    if cfg.combined_ac.enabled:
        target_configurations["combined_ac_4"] = [
            "fridge",
            cfg.combined_ac.name,
            "laptop",
            "television",
        ]
    if included_experimental:
        target_configurations["primary_plus_experimental"] = list(primary_names) + list(included_experimental)

    # ------------------------------------------------------------------
    # Stage 6: Training-only normalisation (TargetAwareScaler)
    # ------------------------------------------------------------------
    train_split = splits_qc["train"]
    scaler = TargetAwareScaler(method=cfg.norm_method, eps=cfg.norm_eps).fit(
        mains_train=train_split.mains,
        targets_train={name: train_split.targets[name] for name in retained_target_names},
        label_codes_train={name: train_split.label_codes[name] for name in retained_target_names},
        split_name="train",
        train_timestamps=train_split.timestamps,
    )
    scalers_path = cfg.processed_output_dir / "scalers.json"
    scaler.save(scalers_path)

    # Verify exact inverse-transform fidelity on training split
    sample_m = train_split.mains[:1000]
    m_rt = scaler.inverse_transform_mains(scaler.transform_mains(sample_m))
    fin_m = np.isfinite(sample_m)
    if fin_m.any():
        max_rt_err = float(np.max(np.abs(sample_m[fin_m] - m_rt[fin_m])))
        if max_rt_err > 1e-2:
            raise AssertionError(f"Mains inverse-transform fidelity check failed: max_err={max_rt_err}")

    stage_timings["stage5_6_stats_and_scaler_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Stage 7: Save processed split NPZs & metadata.json
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    saved_split_files: dict[str, dict[str, Any]] = {}
    for sname in ("train", "val", "test"):
        sp = splits_qc[sname]
        y_mat = np.column_stack([sp.targets[name] for name in retained_target_names]).astype(np.float32)
        c_mat = np.column_stack([sp.label_codes[name] for name in retained_target_names]).astype(np.int8)
        out_npz = cfg.processed_output_dir / f"{sname}.npz"
        np.savez_compressed(
            out_npz,
            timestamps=sp.timestamps.astype(np.int64),
            mains=sp.mains.astype(np.float32),
            mains_1=sp.mains_1.astype(np.float32),
            mains_2=sp.mains_2.astype(np.float32),
            targets=y_mat,
            label_codes=c_mat,
            target_names=np.array(retained_target_names, dtype="U32"),
        )
        saved_split_files[sname] = {
            "path": str(out_npz.relative_to(cfg.repo_root)).replace("\\", "/"),
            "size_mb": round(out_npz.stat().st_size / (1024 * 1024), 3),
            "num_bins": int(len(sp.timestamps)),
            "targets_shape": list(y_mat.shape),
        }

    metadata = {
        "dataset": cfg.dataset_name,
        "version": cfg.dataset_version,
        "timezone": cfg.timezone,
        "interval_seconds": cfg.interval_seconds,
        "resampling_convention": "causal_right_(T-dt,T]->T",
        "label_code_legend": {
            str(LABEL_UNKNOWN_OR_DROPOUT): "UNKNOWN_OR_DROPOUT (missing submeter reading; never zero-filled)",
            str(LABEL_DIRECT_MEASURED): "DIRECT_MEASURED (verified submeter ground truth)",
            str(LABEL_INFERRED_WALL_OFF): "INFERRED_WALL_OFF (high-power wall-switched OFF verified via Mains; kept separate)",
            str(LABEL_MASKED_ANOMALY): "MASKED_ANOMALY (missing Mains or cleaned hardware glitch)",
            str(LABEL_MASKED_SKEW_OR_EC): "MASKED_SKEW_OR_EC (energy conservation violation or quarantined skew day)",
        },
        "retained_target_names": retained_target_names,
        "target_configurations": target_configurations,
        "excluded_experimental_targets": excluded_experimental,
        "experimental_target_decisions": experimental_decisions,
        "purge_buffer_audit": purge_audit,
        "splits": saved_split_files,
        "scalers_file": str(scalers_path.relative_to(cfg.repo_root)).replace("\\", "/"),
        "window_configurations": {
            wname: {
                "window_length": w.window_length,
                "mode": w.mode,
                "target_offset": w.target_offset,
                "stride": w.stride,
                "require_complete_mains": w.require_complete_mains,
            }
            for wname, w in cfg.windows.items()
        },
    }
    metadata_path = cfg.processed_output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    stage_timings["stage7_save_processed_npz_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Stage 8: Lazy sliding window audit & split-isolation verification
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    windowing_audit: dict[str, Any] = {}
    isolation_checks: list[dict[str, Any]] = []

    if run_window_audit:
        audit_target_configs = ["primary_5"]
        if "combined_ac_4" in target_configurations:
            audit_target_configs.append("combined_ac_4")
        if "primary_plus_experimental" in target_configurations:
            audit_target_configs.append("primary_plus_experimental")

        for tcfg_name in audit_target_configs:
            t_subset = target_configurations[tcfg_name]
            windowing_audit[tcfg_name] = {}
            for mask_mode in ("direct_only", "with_inferred_off"):
                windowing_audit[tcfg_name][mask_mode] = {}
                for wname, wspec in cfg.windows.items():
                    ds_by_split: dict[str, LazySlidingWindowDataset] = {}
                    w_summary: dict[str, Any] = {}
                    for sname in ("train", "val", "test"):
                        sp = splits_qc[sname]
                        y_sub = np.column_stack([sp.targets[n] for n in t_subset]).astype(np.float32)
                        c_sub = np.column_stack([sp.label_codes[n] for n in t_subset]).astype(np.int8)
                        ds = LazySlidingWindowDataset(
                            timestamps=sp.timestamps,
                            mains=sp.mains,
                            targets=y_sub,
                            label_codes=c_sub,
                            target_names=t_subset,
                            window_spec=wspec,
                            interval_seconds=cfg.interval_seconds,
                            mask_mode=mask_mode,
                            require_any_valid_target=True,
                            scaler=scaler,
                            apply_normalization=False,
                            split_name=sname,
                        )
                        ds_by_split[sname] = ds
                        w_summary[sname] = ds.summary()

                    # Verify zero overlap and >= purge_buffer_seconds separation across ALL windows
                    iso_tv = ds_by_split["train"].verify_split_isolation(
                        ds_by_split["val"], min_gap_seconds=cfg.purge_buffer_seconds
                    )
                    iso_vt = ds_by_split["val"].verify_split_isolation(
                        ds_by_split["test"], min_gap_seconds=cfg.purge_buffer_seconds
                    )
                    if tcfg_name == "primary_5" and mask_mode == "direct_only":
                        isolation_checks.append({"window_config": wname, **iso_tv})
                        isolation_checks.append({"window_config": wname, **iso_vt})

                    windowing_audit[tcfg_name][mask_mode][wname] = w_summary

    stage_timings["stage8_window_audit_s"] = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # Stage 9: Export git-trackable reports & record resource profile
    # ------------------------------------------------------------------
    skew_csv_path = cfg.reports_dir / "preprocessing_daily_skew.csv"
    if all_daily_skew_rows:
        pd.DataFrame(all_daily_skew_rows).to_csv(skew_csv_path, index=False, encoding="utf-8")

    total_elapsed_s = round(time.perf_counter() - t_start, 3)
    rss_snapshots_mb["end"] = _current_rss_mb()
    peak_rss = _peak_rss_mb()

    qc_overall = _aggregate_qc_stats_across_splits(
        per_split_qc_stats,
        [spec.name for spec in all_target_specs],
    )

    summary = {
        "dataset": cfg.dataset_name,
        "version": cfg.dataset_version,
        "timezone": cfg.timezone,
        "resampling": {
            "interval_seconds": cfg.interval_seconds,
            "convention": "causal_right_(T-dt,T]->T",
            "aggregation": cfg.aggregation,
        },
        "cleaning_stats": cleaning_stats,
        "checkpoint_hits": checkpoint_hits,
        "mains_alignment": mains_stats.to_dict(),
        "purge_buffer_audit": purge_audit,
        "quality_control_overall": qc_overall,
        "combined_ac_qc_by_split": combined_ac_qc_by_split,
        "experimental_target_decisions": experimental_decisions,
        "retained_target_names": retained_target_names,
        "target_configurations": target_configurations,
        "split_statistics": split_stats,
        "scalers": scaler.to_dict(),
        "processed_files": saved_split_files,
        "windowing_audit": windowing_audit,
        "split_isolation_verification": isolation_checks,
        "daily_skew_csv": str(skew_csv_path.relative_to(cfg.repo_root)).replace("\\", "/"),
        "performance": {
            "total_elapsed_seconds": total_elapsed_s,
            "stage_timings_seconds": stage_timings,
            "peak_process_rss_mb": peak_rss,
            "process_rss_snapshots_mb": rss_snapshots_mb,
        },
    }

    summary_path = cfg.reports_dir / "preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Preprocessing complete in %.2fs (peak RSS: %s MB; end RSS: %s MB). Summary -> %s",
        total_elapsed_s,
        peak_rss,
        rss_snapshots_mb["end"],
        summary_path,
    )
    return summary


def load_processed_split(
    processed_dir: Path,
    split_name: str,
    *,
    window_spec: WindowSpec,
    target_config: str = "primary_5",
    mask_mode: str = "direct_only",
    apply_normalization: bool = False,
    require_any_valid_target: bool = True,
) -> LazySlidingWindowDataset:
    """Load a saved Phase 2 processed split as a `LazySlidingWindowDataset`."""
    meta = json.loads((processed_dir / "metadata.json").read_text(encoding="utf-8"))
    if target_config not in meta["target_configurations"]:
        raise KeyError(
            f"Unknown target_config {target_config!r}; available: {list(meta['target_configurations'])}"
        )

    all_names: list[str] = list(meta["retained_target_names"])
    chosen_names: list[str] = list(meta["target_configurations"][target_config])
    col_indices = [all_names.index(name) for name in chosen_names]

    npz = np.load(processed_dir / f"{split_name}.npz")
    scaler = TargetAwareScaler.load(processed_dir / "scalers.json")

    return LazySlidingWindowDataset(
        timestamps=npz["timestamps"],
        mains=npz["mains"],
        targets=npz["targets"][:, col_indices],
        label_codes=npz["label_codes"][:, col_indices],
        target_names=chosen_names,
        window_spec=window_spec,
        interval_seconds=int(meta["interval_seconds"]),
        mask_mode=mask_mode,
        require_any_valid_target=require_any_valid_target,
        scaler=scaler,
        apply_normalization=apply_normalization,
        split_name=split_name,
    )


def run_from_config_file(
    config_path: Path,
    *,
    force: bool = False,
    run_window_audit: bool = True,
) -> dict[str, Any]:
    """Convenience entry point taking a YAML configuration path."""
    cfg = load_preprocessing_config(config_path)
    return run_preprocessing_pipeline(cfg, force=force, run_window_audit=run_window_audit)
