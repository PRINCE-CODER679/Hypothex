#!/usr/bin/env python3
"""Reproducible dataset acquisition and audit utility for HYPOTHEX.

Prioritises downloading the official iAWE electricity dataset (`electricity.tar.gz`),
verifies file integrity, safely extracts raw CSV channels, and records provenance
metadata in ``data/raw/iawe/manifest.json``.

Also provides verified metadata, licensing, and download instructions/endpoints for
UK-DALE, REFIT, and IEDL without fabricating unavailable sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "raw"

IAWE_ZENODO_RECORD = "https://zenodo.org/api/records/24361973/files"
IAWE_SHAREPOINT_FOLDER = (
    "https://iitgnacin-my.sharepoint.com/:f:/g/personal/"
    "nipun_batra_iitgn_ac_in/EhclhgzmUnlNimV7U95G6PYB4oU4auA9Z0iScwaq217ZIw?e=PHfMT2"
)

# Expected byte sizes verified from official IITGN SharePoint / iAWE Zenodo v1.0.0 listings
IAWE_KNOWN_FILES: dict[str, dict[str, Any]] = {
    "electricity.tar.gz": {
        "expected_size": 438_575_772,
        "description": "Official iAWE electricity archive (raw meter CSVs and labels.txt)",
    },
    "iawe.h5": {
        "expected_size": 427_836_094,
        "description": "Legacy NILMTK HDF5 export of iAWE electricity",
    },
}

DATASET_CATALOG: dict[str, dict[str, Any]] = {
    "iawe": {
        "name": "iAWE (Indian Dataset for Ambient Water and Energy)",
        "license": "CC BY 4.0",
        "doi": "10.5281/zenodo.24361973",
        "homepage": "https://iawe.github.io/",
        "zenodo_electricity_url": f"{IAWE_ZENODO_RECORD}/electricity.tar.gz/content",
        "sharepoint_folder_url": IAWE_SHAREPOINT_FOLDER,
        "sampling": "Irregular / nominal 1 s (jPlug appliance plugs) & 1 s / 60 s metadata (EM6400 mains); raw CSVs preserve native Unix timestamps",
        "households": 1,
        "duration": "73 days primary field study (May–Aug 2013, some electricity readings into Sep 2013)",
    },
    "ukdale": {
        "name": "UK-DALE (UK Domestic Appliance-Level Electricity, 2017 release)",
        "license": "CC BY 4.0",
        "doi": "10.5286/ukerc.edc.000004",
        "homepage": "https://jack-kelly.com/data/",
        "disaggregated_zip_url": (
            "https://data.ukedc.rl.ac.uk/simplebrowse/edc/efficiency/residential/"
            "EnergyConsumption/Domestic/UK-DALE-2017/UK-DALE-FULL-disaggregated/ukdale.zip"
        ),
        "disaggregated_h5_url": (
            "https://data.ukedc.rl.ac.uk/simplebrowse/edc/efficiency/residential/"
            "EnergyConsumption/Domestic/UK-DALE-2017/UK-DALE-FULL-disaggregated/ukdale.h5.tgz"
        ),
        "sampling": "6 s appliances & whole-house; 1 s mains (houses 1, 2, 5); 16 kHz raw I/V FLAC (houses 1, 2, 5)",
        "households": 5,
        "duration": "Up to 4.3 years (House 1: Nov 2012–Apr 2017; Houses 2–5: ~1.5–8 months)",
    },
    "refit": {
        "name": "REFIT: Electrical Load Measurements (Cleaned)",
        "license": "CC BY 4.0",
        "doi": "10.15129/9ab14b0e-19ac-4279-938f-27f643078cec",
        "homepage": "https://pureportal.strath.ac.uk/en/datasets/9ab14b0e-19ac-4279-938f-27f643078cec",
        "sampling": "8 s aggregate and individual appliance monitors (up to 9 IAMs per home)",
        "households": 20,
        "duration": "Oct 2013–Jun 2015 (~2 years)",
        "access_note": (
            "University of Strathclyde PurePortal file downloads may be protected by a Cloudflare "
            "browser challenge; download CLEAN_REFIT_081116.7z via a web browser if automated "
            "requests receive HTTP 403."
        ),
    },
    "iedl": {
        "name": "IEDL: Indian Energy Dataset with Low frequency for NILM",
        "license": "Article CC BY 4.0 (Energy Reports, Vol. 8, pp. 701–709, 2022); dataset files not publicly hosted",
        "doi": "10.1016/j.egyr.2022.05.133",
        "homepage": "https://www.sciencedirect.com/science/article/pii/S2352484722009830",
        "sampling": "Low-frequency (reported in literature summaries as 1-minute interval)",
        "access_note": (
            "No public direct download repository (Zenodo/GitHub/Mendeley/DataCite) was found "
            "for the IEDL data files; access requires contacting the authors directly."
        ),
    },
}


@dataclass
class DownloadRecord:
    """Provenance record for a downloaded dataset artifact."""

    filename: str
    source_url: str
    source_type: str
    size_bytes: int
    sha256: str
    downloaded_at_utc: str


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it entirely into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stream_download(
    session: requests.Session,
    url: str,
    dest_path: Path,
    headers: dict[str, str] | None = None,
    expected_size: int | None = None,
    timeout: int = 30,
) -> int:
    """Stream a file to ``dest_path`` via a temporary ``.part`` file and return byte size."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if part_path.exists():
        part_path.unlink()

    with session.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "text/html" in content_type.lower():
            raise RuntimeError(f"Expected binary archive from {url}, got HTML ({content_type}).")

        total = int(resp.headers.get("Content-Length") or expected_size or 0)
        written = 0
        with part_path.open("wb") as out_file, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest_path.name,
        ) as progress:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    out_file.write(chunk)
                    written += len(chunk)
                    progress.update(len(chunk))

    if expected_size is not None and written != expected_size:
        part_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Size mismatch for {dest_path.name}: got {written:,} bytes, expected {expected_size:,} bytes."
        )

    part_path.replace(dest_path)
    return written


def resolve_sharepoint_iawe_files(session: requests.Session) -> dict[str, dict[str, Any]]:
    """Resolve anonymous OneDrive/SharePoint download links from the official iAWE share folder."""
    resp = session.get(IAWE_SHAREPOINT_FOLDER, allow_redirects=True, timeout=30)
    resp.raise_for_status()

    ctx_idx = resp.text.find("_spPageContextInfo=")
    if ctx_idx == -1:
        raise RuntimeError("Could not locate SharePoint page context in public share response.")

    match = re.search(
        r'"driveInfo"\s*:\s*(\{.*?\})\s*,\s*"vanityUrls"',
        resp.text[ctx_idx : ctx_idx + 12000],
        re.DOTALL,
    )
    if not match:
        raise RuntimeError("Could not locate driveInfo in public SharePoint folder metadata.")

    drive_info = json.loads(match.group(1))
    drive_url = drive_info[".driveUrl"]
    raw_token = drive_info[".driveAccessToken"]
    bearer_token = raw_token.split("access_token=", 1)[1] if "access_token=" in raw_token else raw_token

    folder_api = f"{drive_url}/root:/{quote('Google Drive/Dataset/iawe')}:/children"
    api_resp = session.get(
        folder_api,
        headers={"Authorization": f"Bearer {bearer_token}", "Accept": "application/json"},
        timeout=30,
    )
    api_resp.raise_for_status()

    items: dict[str, dict[str, Any]] = {}
    for item in api_resp.json().get("value", []):
        name = item.get("name")
        if name:
            items[name] = {
                "size": item.get("size"),
                "download_url": item.get("@content.downloadUrl"),
            }
    return items


def safe_extract_tar_gz(archive_path: Path, extract_dir: Path) -> list[str]:
    """Safely extract a ``.tar.gz`` archive, preventing path-traversal outside ``extract_dir``."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    target_root = extract_dir.resolve()
    extracted: list[str] = []

    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            dest = (target_root / member.name).resolve()
            if not dest.is_relative_to(target_root):
                raise RuntimeError(f"Unsafe tar member path rejected: {member.name}")
        tar.extractall(path=target_root, members=members, filter="data")
        extracted = [m.name for m in members if m.isfile()]
    return extracted


def download_iawe(
    output_dir: Path,
    source: str = "auto",
    include_h5: bool = False,
    extract: bool = True,
    verify_only: bool = False,
) -> Path:
    """Download, verify, and optionally extract the official iAWE electricity dataset."""
    iawe_dir = output_dir / "iawe"
    iawe_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = iawe_dir / "manifest.json"

    target_files = ["electricity.tar.gz"]
    if include_h5:
        target_files.append("iawe.h5")

    session = requests.Session()
    session.headers.update({"User-Agent": "HYPOTHEX-DatasetAudit/1.0"})

    sp_items: dict[str, dict[str, Any]] | None = None
    records: list[DownloadRecord] = []

    for fname in target_files:
        dest = iawe_dir / fname
        expected_size = IAWE_KNOWN_FILES[fname]["expected_size"]

        if dest.exists() and dest.stat().st_size == expected_size:
            print(f"[OK] Verified existing {fname} ({expected_size:,} bytes)")
            sha = compute_sha256(dest)
            records.append(
                DownloadRecord(
                    filename=fname,
                    source_url="cached_local",
                    source_type="local",
                    size_bytes=expected_size,
                    sha256=sha,
                    downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
                )
            )
            continue

        if verify_only:
            raise FileNotFoundError(
                f"Expected {dest} ({expected_size:,} bytes) not found or incomplete."
            )

        downloaded = False
        last_error: Exception | None = None

        if source in ("auto", "zenodo"):
            zenodo_url = f"{IAWE_ZENODO_RECORD}/{fname}/content"
            try:
                print(f"Attempting official Zenodo v1.0.0 download: {zenodo_url}")
                size = stream_download(
                    session,
                    zenodo_url,
                    dest,
                    headers={"User-Agent": "iAWE-Quickstart/1.0"},
                    expected_size=expected_size,
                    timeout=30,
                )
                records.append(
                    DownloadRecord(
                        filename=fname,
                        source_url=zenodo_url,
                        source_type="zenodo_v1.0.0",
                        size_bytes=size,
                        sha256=compute_sha256(dest),
                        downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
                    )
                )
                downloaded = True
            except Exception as exc:
                last_error = exc
                print(f"[WARN] Zenodo download failed ({exc}).")
                if source == "zenodo":
                    raise

        if not downloaded and source in ("auto", "sharepoint"):
            print("Resolving official IITGN SharePoint iAWE archive...")
            if sp_items is None:
                sp_items = resolve_sharepoint_iawe_files(session)
            if fname not in sp_items or not sp_items[fname].get("download_url"):
                raise RuntimeError(f"{fname} not found in official SharePoint folder.")
            sp_url = sp_items[fname]["download_url"]
            sp_size = sp_items[fname]["size"]
            size = stream_download(
                session,
                sp_url,
                dest,
                expected_size=sp_size,
                timeout=60,
            )
            records.append(
                DownloadRecord(
                    filename=fname,
                    source_url=IAWE_SHAREPOINT_FOLDER,
                    source_type="iitgn_sharepoint_official",
                    size_bytes=size,
                    sha256=compute_sha256(dest),
                    downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
                )
            )
            downloaded = True

        if not downloaded and last_error is not None:
            raise last_error

    extracted_files: list[str] = []
    archive_path = iawe_dir / "electricity.tar.gz"
    if extract and archive_path.exists():
        print(f"Extracting {archive_path.name} into {iawe_dir} ...")
        t0 = time.perf_counter()
        extracted_files = safe_extract_tar_gz(archive_path, iawe_dir)
        dt = time.perf_counter() - t0
        print(f"[OK] Extracted {len(extracted_files)} files in {dt:.1f}s")

    manifest = {
        "dataset": "iAWE",
        "license": "CC BY 4.0",
        "doi": "10.5281/zenodo.24361973",
        "records": [asdict(r) for r in records],
        "extracted_files": sorted(extracted_files),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Wrote provenance manifest: {manifest_path}")
    return manifest_path


def print_catalog_info(dataset_key: str) -> None:
    """Print verified availability, license, and sampling summary for reference datasets."""
    keys = list(DATASET_CATALOG.keys()) if dataset_key == "all" else [dataset_key]
    for k in keys:
        info = DATASET_CATALOG[k]
        print("=" * 72)
        print(f"{k.upper()}: {info['name']}")
        for field, val in info.items():
            if field != "name":
                print(f"  {field}: {val}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download iAWE electricity dataset and audit NILM reference datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=["iawe", "ukdale", "refit", "iedl", "all"],
        default="iawe",
        help="Target dataset ('iawe' downloads & verifies official data; others print verified metadata).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory where raw datasets are stored (default: data/raw).",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "zenodo", "sharepoint"],
        default="auto",
        help="Preferred source for iAWE download (default: auto = Zenodo with official IITGN SharePoint fallback).",
    )
    parser.add_argument(
        "--include-h5",
        action="store_true",
        help="Also download legacy iawe.h5 alongside electricity.tar.gz.",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Skip extracting electricity.tar.gz after downloading.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify already-downloaded iAWE files without downloading.",
    )
    parser.add_argument(
        "--info-only",
        action="store_true",
        help="Print verified dataset catalog information without downloading.",
    )
    args = parser.parse_args()

    if args.info_only:
        print_catalog_info(args.dataset)
        return

    if args.dataset in ("iawe", "all"):
        download_iawe(
            output_dir=args.output_dir,
            source=args.source,
            include_h5=args.include_h5,
            extract=not args.no_extract,
            verify_only=args.verify_only,
        )

    if args.dataset in ("ukdale", "refit", "iedl", "all"):
        other = "all" if args.dataset == "all" else args.dataset
        print_catalog_info(other)


if __name__ == "__main__":
    main()

