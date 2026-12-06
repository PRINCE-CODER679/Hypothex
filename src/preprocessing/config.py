"""Typed configuration loading and validation for HYPOTHEX preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yaml


@dataclass(frozen=True)
class TargetSpec:
    """Configuration for an individual appliance target channel."""

    name: str
    channel: int
    on_threshold_w: float
    wall_switched: bool = False
    inferred_off_mains_ceiling_w: float | None = None
    inferred_off_mains_drop_w: float | None = None
    min_split_direct_bins: int = 0
    min_split_on_bins: int = 0


@dataclass(frozen=True)
class CombinedTargetSpec:
    """Configuration for a composite target formed by summing multiple submeters."""

    enabled: bool
    name: str
    component_channels: tuple[int, ...]
    on_threshold_w: float


@dataclass(frozen=True)
class SplitSpec:
    """Chronological split boundaries (inclusive UTC epoch seconds aligned to grid)."""

    name: str
    start_ist: str
    end_ist: str
    start_ts: int
    end_ts: int


@dataclass(frozen=True)
class WindowSpec:
    """Configuration for sliding window generation."""

    name: str
    window_length: int
    mode: str  # "midpoint" or "endpoint"
    stride: int = 1
    require_complete_mains: bool = True

    def __post_init__(self) -> None:
        if self.window_length < 2:
            raise ValueError(f"window_length must be >= 2, got {self.window_length}")
        if self.mode not in ("midpoint", "endpoint"):
            raise ValueError(f"mode must be 'midpoint' or 'endpoint', got {self.mode!r}")
        if self.mode == "midpoint" and self.window_length % 2 == 0:
            raise ValueError(
                f"midpoint window_length should be odd for an exact centre index, got {self.window_length}"
            )
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")

    @property
    def target_offset(self) -> int:
        """Relative index inside `[0, window_length - 1]` of the predicted target timestamp."""
        if self.mode == "midpoint":
            return self.window_length // 2
        return self.window_length - 1


@dataclass(frozen=True)
class QualityControlConfig:
    """Thresholds governing energy-consistency masking, skew quarantine, and gap inference."""

    energy_violation_tolerance_w: float = 100.0
    violation_edge_buffer_bins: int = 2
    skew_day_violation_pct_threshold: float = 5.0
    skew_day_min_violation_bins: int = 20
    skew_day_min_lag_seconds: int = 30
    skew_max_search_lag_seconds: int = 720
    wall_off_min_gap_seconds: int = 120


@dataclass(frozen=True)
class PreprocessingConfig:
    """Top-level validated configuration for Phase 2 preprocessing."""

    repo_root: Path
    dataset_name: str
    dataset_version: str
    timezone: str
    raw_electricity_dir: Path
    processed_output_dir: Path
    checkpoint_dir: Path
    reports_dir: Path
    chunk_size: int
    interval_seconds: int
    resampling_convention: str
    mains_max_raw_gap_seconds: int
    aggregation: str
    mysql_null_marker: str
    plausible_year_min: int
    plausible_year_max: int
    channel_max_watts: dict[int, float]
    mains_channels: tuple[int, int]
    primary_targets: tuple[TargetSpec, ...]
    combined_ac: CombinedTargetSpec
    experimental_targets: tuple[TargetSpec, ...]
    qc: QualityControlConfig
    purge_buffer_seconds: int
    splits: dict[str, SplitSpec]
    windows: dict[str, WindowSpec]
    norm_method: str
    norm_eps: float
    clip_inverse_non_negative: bool = False

    @property
    def all_monitored_channels(self) -> list[int]:
        channels = list(self.mains_channels)
        channels.extend(t.channel for t in self.primary_targets)
        channels.extend(t.channel for t in self.experimental_targets)
        return sorted(set(channels))


def _resolve(root: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (root / p).resolve()


def load_preprocessing_config(config_path: Path, repo_root: Path | None = None) -> PreprocessingConfig:
    """Load and validate a YAML preprocessing configuration file."""
    cfg_path = config_path.resolve()
    root = repo_root.resolve() if repo_root is not None else cfg_path.parent.parent
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    ds = raw["dataset"]
    rs = raw["resampling"]
    cl = raw["cleaning"]
    tg = raw["targets"]
    qc_raw = raw["quality_control"]
    sp_raw = raw["splits"]
    win_raw = raw["windowing"]["configurations"]
    nm = raw["normalization"]

    tz = ZoneInfo(ds["timezone"])
    interval_s = int(rs["primary_interval_seconds"])
    if rs.get("convention") != "causal_right":
        raise ValueError(f"Only strictly causal 'causal_right' resampling is permitted, got {rs.get('convention')!r}")

    purge_s = int(sp_raw["purge_buffer_seconds"])
    if purge_s < 3600:
        raise ValueError(f"purge_buffer_seconds must be >= 3600 (1 hour), got {purge_s}")

    splits: dict[str, SplitSpec] = {}
    for sname in ("train", "val", "test"):
        s_cfg = sp_raw[sname]
        t0 = int(pd.Timestamp(s_cfg["start_ist"], tz=tz).timestamp())
        t1 = int(pd.Timestamp(s_cfg["end_ist"], tz=tz).timestamp())
        if t1 <= t0:
            raise ValueError(f"Split {sname!r} has end <= start ({t0} .. {t1})")
        splits[sname] = SplitSpec(
            name=sname,
            start_ist=s_cfg["start_ist"],
            end_ist=s_cfg["end_ist"],
            start_ts=t0,
            end_ts=t1,
        )

    # Validate chronological order and >= 1-hour purge buffers between splits
    if splits["val"].start_ts - splits["train"].end_ts < purge_s:
        raise ValueError(
            f"Train->Val gap ({splits['val'].start_ts - splits['train'].end_ts}s) < purge buffer ({purge_s}s)"
        )
    if splits["test"].start_ts - splits["val"].end_ts < purge_s:
        raise ValueError(
            f"Val->Test gap ({splits['test'].start_ts - splits['val'].end_ts}s) < purge buffer ({purge_s}s)"
        )

    primary_targets = tuple(
        TargetSpec(
            name=t["name"],
            channel=int(t["channel"]),
            on_threshold_w=float(t["on_threshold_w"]),
            wall_switched=bool(t.get("wall_switched", False)),
            inferred_off_mains_ceiling_w=(
                float(t["inferred_off_mains_ceiling_w"])
                if t.get("inferred_off_mains_ceiling_w") is not None
                else None
            ),
            inferred_off_mains_drop_w=(
                float(t["inferred_off_mains_drop_w"])
                if t.get("inferred_off_mains_drop_w") is not None
                else None
            ),
        )
        for t in tg["primary"]
    )

    exp_targets = tuple(
        TargetSpec(
            name=t["name"],
            channel=int(t["channel"]),
            on_threshold_w=float(t["on_threshold_w"]),
            wall_switched=bool(t.get("wall_switched", False)),
            min_split_direct_bins=int(t.get("min_split_direct_bins", 0)),
            min_split_on_bins=int(t.get("min_split_on_bins", 0)),
        )
        for t in tg.get("experimental", [])
    )

    cac_raw = tg["combined_ac"]
    combined_ac = CombinedTargetSpec(
        enabled=bool(cac_raw.get("enabled", True)),
        name=str(cac_raw["name"]),
        component_channels=tuple(int(c) for c in cac_raw["component_channels"]),
        on_threshold_w=float(cac_raw["on_threshold_w"]),
    )

    windows = {
        wname: WindowSpec(
            name=wname,
            window_length=int(wcfg["window_length"]),
            mode=str(wcfg["mode"]),
            stride=int(wcfg.get("stride", 1)),
            require_complete_mains=bool(wcfg.get("require_complete_mains", True)),
        )
        for wname, wcfg in win_raw.items()
    }

    qc = QualityControlConfig(
        energy_violation_tolerance_w=float(qc_raw["energy_violation_tolerance_w"]),
        violation_edge_buffer_bins=int(qc_raw["violation_edge_buffer_bins"]),
        skew_day_violation_pct_threshold=float(qc_raw["skew_day_violation_pct_threshold"]),
        skew_day_min_violation_bins=int(qc_raw["skew_day_min_violation_bins"]),
        skew_day_min_lag_seconds=int(qc_raw["skew_day_min_lag_seconds"]),
        skew_max_search_lag_seconds=int(qc_raw["skew_max_search_lag_seconds"]),
        wall_off_min_gap_seconds=int(qc_raw["wall_off_min_gap_seconds"]),
    )

    return PreprocessingConfig(
        repo_root=root,
        dataset_name=str(ds["name"]),
        dataset_version=str(ds["version"]),
        timezone=str(ds["timezone"]),
        raw_electricity_dir=_resolve(root, ds["raw_electricity_dir"]),
        processed_output_dir=_resolve(root, ds["processed_output_dir"]),
        checkpoint_dir=_resolve(root, ds["checkpoint_dir"]),
        reports_dir=_resolve(root, ds["reports_dir"]),
        chunk_size=int(ds["chunk_size"]),
        interval_seconds=interval_s,
        resampling_convention=str(rs["convention"]),
        mains_max_raw_gap_seconds=int(rs["mains_max_raw_gap_seconds"]),
        aggregation=str(rs.get("aggregation", "mean")),
        mysql_null_marker=str(cl["mysql_null_marker"]),
        plausible_year_min=int(cl["plausible_year_min"]),
        plausible_year_max=int(cl["plausible_year_max"]),
        channel_max_watts={int(k): float(v) for k, v in cl["channel_max_watts"].items()},
        mains_channels=(int(tg["mains_channels"][0]), int(tg["mains_channels"][1])),
        primary_targets=primary_targets,
        combined_ac=combined_ac,
        experimental_targets=exp_targets,
        qc=qc,
        purge_buffer_seconds=purge_s,
        splits=splits,
        windows=windows,
        norm_method=str(nm["method"]),
        norm_eps=float(nm["eps"]),
        clip_inverse_non_negative=bool(nm.get("clip_inverse_non_negative", False)),
    )
