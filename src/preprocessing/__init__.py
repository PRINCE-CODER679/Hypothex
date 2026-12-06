"""HYPOTHEX Phase 2 — Reproducible, leakage-free NILM preprocessing package."""

from .alignment import (
    MainsAlignmentStats,
    align_and_combine_mains,
    build_regular_grid,
    causal_bin_timestamps,
    causal_resample_to_grid,
)
from .cleaning import (
    ChannelCleaningStats,
    clean_channel_arrays,
    load_and_clean_channel_csv,
    load_channel_labels,
)
from .config import (
    CombinedTargetSpec,
    PreprocessingConfig,
    QualityControlConfig,
    SplitSpec,
    TargetSpec,
    WindowSpec,
    load_preprocessing_config,
)
from .normalization import ScalarFeatureScaler, TargetAwareScaler
from .pipeline import load_processed_split, run_from_config_file, run_preprocessing_pipeline
from .quality_control import (
    LABEL_DIRECT_MEASURED,
    LABEL_INFERRED_WALL_OFF,
    LABEL_MASKED_ANOMALY,
    LABEL_MASKED_SKEW_OR_EC,
    LABEL_UNKNOWN_OR_DROPOUT,
    TargetQCStats,
    apply_target_quality_control,
    build_combined_ac_target,
    diagnose_daily_skew,
)
from .splits import (
    SplitData,
    compute_split_statistics,
    count_operating_cycles,
    evaluate_experimental_targets,
    slice_raw_splits,
    validate_split_boundaries,
)
from .windowing import LazySlidingWindowDataset, WindowSample

__all__ = [
    "ChannelCleaningStats",
    "CombinedTargetSpec",
    "LABEL_DIRECT_MEASURED",
    "LABEL_INFERRED_WALL_OFF",
    "LABEL_MASKED_ANOMALY",
    "LABEL_MASKED_SKEW_OR_EC",
    "LABEL_UNKNOWN_OR_DROPOUT",
    "LazySlidingWindowDataset",
    "MainsAlignmentStats",
    "PreprocessingConfig",
    "QualityControlConfig",
    "ScalarFeatureScaler",
    "SplitData",
    "SplitSpec",
    "TargetAwareScaler",
    "TargetQCStats",
    "TargetSpec",
    "WindowSample",
    "WindowSpec",
    "align_and_combine_mains",
    "apply_target_quality_control",
    "build_combined_ac_target",
    "build_regular_grid",
    "causal_bin_timestamps",
    "causal_resample_to_grid",
    "clean_channel_arrays",
    "compute_split_statistics",
    "count_operating_cycles",
    "diagnose_daily_skew",
    "evaluate_experimental_targets",
    "load_and_clean_channel_csv",
    "load_channel_labels",
    "load_preprocessing_config",
    "load_processed_split",
    "run_from_config_file",
    "run_preprocessing_pipeline",
    "slice_raw_splits",
    "validate_split_boundaries",
]
