"""CLI entry point to run HYPOTHEX Phase 2 preprocessing on the iAWE dataset."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.pipeline import run_from_config_file


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HYPOTHEX Phase 2 leakage-free iAWE preprocessing pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "iawe_preprocessing.yaml",
        help="Path to YAML preprocessing configuration file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-clean all raw CSV channels from scratch instead of resuming from checkpoints.",
    )
    parser.add_argument(
        "--skip-window-audit",
        action="store_true",
        help="Skip enumerating sliding window counts across all ablation configurations.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    summary = run_from_config_file(
        args.config,
        force=args.force,
        run_window_audit=not args.skip_window_audit,
    )
    perf = summary["performance"]
    logging.info(
        "Done. Elapsed: %.2fs | Peak RSS: %s MB | End RSS: %s MB",
        perf["total_elapsed_seconds"],
        perf.get("peak_process_rss_mb"),
        perf["process_rss_snapshots_mb"].get("end"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
