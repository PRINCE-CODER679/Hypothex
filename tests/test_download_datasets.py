"""Tests for reproducible dataset acquisition utilities."""

from __future__ import annotations

import importlib.util
import io
import tarfile
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "download_datasets.py"
SPEC = importlib.util.spec_from_file_location("download_datasets", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
download_datasets = importlib.util.module_from_spec(SPEC)
import sys

sys.modules["download_datasets"] = download_datasets
SPEC.loader.exec_module(download_datasets)


def test_compute_sha256_matches_known_digest(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"hypothex-iawe-test")
    digest = download_datasets.compute_sha256(sample)
    assert len(digest) == 64
    assert digest == download_datasets.compute_sha256(sample)


def test_safe_extract_tar_gz_extracts_valid_members(tmp_path: Path) -> None:
    archive = tmp_path / "ok.tar.gz"
    out_dir = tmp_path / "extracted"
    payload = b"timestamp,W\n1370000000,120.5\n"

    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo(name="electricity/1.csv")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))

    files = download_datasets.safe_extract_tar_gz(archive, out_dir)
    assert files == ["electricity/1.csv"]
    assert (out_dir / "electricity" / "1.csv").read_bytes() == payload


def test_safe_extract_tar_gz_blocks_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "bad.tar.gz"
    out_dir = tmp_path / "extracted"
    payload = b"evil"

    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))

    with pytest.raises(RuntimeError, match="Unsafe tar member path rejected"):
        download_datasets.safe_extract_tar_gz(archive, out_dir)


def test_dataset_catalog_contains_all_four_benchmarks() -> None:
    assert set(download_datasets.DATASET_CATALOG.keys()) == {"iawe", "ukdale", "refit", "iedl"}
    for key, entry in download_datasets.DATASET_CATALOG.items():
        assert entry["name"], f"Missing name for {key}"
        assert entry["license"], f"Missing license for {key}"
        assert entry["doi"], f"Missing DOI for {key}"

