"""Unit tests for chunked iAWE EDA pipeline helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "run_eda_iawe.py"
SPEC = importlib.util.spec_from_file_location("run_eda_iawe", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
eda = importlib.util.module_from_spec(SPEC)
sys.modules["run_eda_iawe"] = eda
SPEC.loader.exec_module(eda)


def test_compute_cycle_durations_identifies_contiguous_runs() -> None:
    # Two ON bursts: 0..60s (dur=60) and 200..320s (dur=120), plus 1s glitch at 500s
    ts = np.concatenate([
        np.arange(0, 61, dtype=np.int64),
        np.arange(200, 321, dtype=np.int64),
        np.array([500], dtype=np.int64),
    ])
    w = np.full(len(ts), 150.0, dtype=np.float64)
    res = eda.compute_cycle_durations(ts, w, threshold_w=50.0, max_bridge_gap_s=30)
    assert res["n_cycles"] == 2
    assert res["min_s"] == 60
    assert res["max_s"] == 120


def test_audit_single_channel_handles_mysql_nulls_and_duplicates(tmp_path: Path) -> None:
    elec = tmp_path / "elec"
    cache = tmp_path / "cache"
    elec.mkdir()
    cache.mkdir()
    # Channel 1 with \N null marker, duplicate timestamp, negative value, and normal rows
    csv_text = "\n".join([
        "timestamp,W,VAR,VA,f,VLN,PF,A",
        "1370000000,100.0,10.0,100.5,50.0,230.0,0.99,0.44",
        "1370000000,100.0,10.0,100.5,50.0,230.0,0.99,0.44",
        "1370000001,\\N,\\N,\\N,50.0,231.0,\\N,\\N",
        "1370000002,120.0,12.0,120.6,50.0,230.5,0.99,0.52",
    ]) + "\n"
    (elec / "1.csv").write_text(csv_text, encoding="utf-8")

    audit = eda.audit_single_channel(1, "mains", elec, cache, force=True)
    assert audit["rows_raw"] == 4
    assert audit["na_w"] == 1
    assert audit["dup_timestamps"] == 1
    assert audit["unique_timestamps"] == 3
    assert (cache / "ch_01_audit.json").exists()
    assert (cache / "ch_01_tw.npz").exists()

    # Second call should hit cache cleanly
    cached = eda.audit_single_channel(1, "mains", elec, cache, force=False)
    assert cached["unique_timestamps"] == 3
