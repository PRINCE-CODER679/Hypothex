# HYPOTHEX

**Research-driven electricity consumption intelligence and Non-Intrusive Load Monitoring (NILM) for Indian households.**

HYPOTHEX investigates whether a shared **1D CNN – GRU – Attention** architecture with **multi-target Sequence-to-Point endpoint regression (S2Pe)** and **cross-dataset transfer learning** can improve appliance-level load disaggregation on Indian household electricity data while keeping streaming inference practical.

> **Current Project Status:**
> - [x] **Phase 1A:** Conceptual literature review & architecture hypothesis ([RESEARCH_ANALYSIS.md](RESEARCH_ANALYSIS.md))
> - [x] **Phase 1B:** Multi-dataset audit (`iAWE`, `UK-DALE`, `REFIT`, `IEDL`), official `iAWE` acquisition, chunked EDA pipeline, executed notebook, and empirical visualisations ([DATASET_ANALYSIS.md](DATASET_ANALYSIS.md))
> - [x] **Phase 2:** Leakage-free preprocessing pipeline, causal 6 s alignment, QC masking, chronological splits, lazy windowing, and unit verification ([PREPROCESSING_REPORT.md](PREPROCESSING_REPORT.md))
> - [ ] **Phase 3:** Baseline reproduction (Paper 1 S2P CNN), ablations (`CNN`, `GRU`, `CNN-GRU`, `CNN-GRU-Attention`), and transfer learning evaluation — *awaiting review of Phase 2 preprocessing*
> - [ ] **Phase 4:** Energy analytics, anomaly detection, and RAG-assisted dashboard application

No model training or accuracy claims have been made yet.

---

## Repository Structure

```text
Hypothex/
├── RESEARCH_ANALYSIS.md         # Literature review (3 core papers), hypothesis & candidate architecture
├── DATASET_ANALYSIS.md          # Multi-dataset audit, empirical iAWE EDA findings & preprocessing plan
├── PREPROCESSING_REPORT.md      # Phase 2 cleaning, alignment, QC, split, windowing & scaler audit
├── README.md                    # Project overview and reproducibility guide
├── configs/
│   └── iawe_preprocessing.yaml  # Reproducible Phase 2 preprocessing & windowing specification
├── requirements.txt             # Data analysis, preprocessing, notebook, and testing dependencies
├── .gitignore                   # Excludes .venv, raw/processed datasets, checkpoints, secrets & caches
├── data/
│   ├── raw/                     # Downloaded archives & extracted CSVs (gitignored)
│   └── processed/               # Intermediate EDA caches & processed 6s splits (gitignored)
├── notebooks/
│   └── 01_eda_iawe.ipynb        # Executed EDA notebook backed by chunked/cached audit artifacts
├── scripts/
│   ├── download_datasets.py     # Reproducible iAWE downloader (Zenodo + IITGN SharePoint) & dataset audit
│   ├── run_eda_iawe.py          # Single-pass chunked CSV audit & checkpointed caching pipeline
│   └── run_preprocessing.py     # Phase 2 CLI runner generating processed splits, scalers & audit reports
├── src/
│   ├── preprocessing/           # Phase 2: cleaning, causal alignment, QC, splits, scalers & lazy windowing
│   ├── models/                  # Phase 3: S2P baselines & CNN-GRU-Attention architectures
│   ├── training/                # Phase 3: training & transfer-learning loops
│   └── evaluation/              # Phase 3: MAE, RMSE, ON/OFF F1, energy error & latency metrics
├── experiments/                 # Experiment configs and run tracking (large artifacts gitignored)
├── reports/
│   ├── iawe_channel_audit.csv   # Per-channel empirical audit table (all 12 iAWE channels)
│   ├── iawe_eda_summary.json    # Machine-readable alignment, energy balance & diagnostic summary
│   ├── preprocessing_summary.json   # Phase 2 cleaning, QC, split, windowing, scaler & runtime summary
│   ├── preprocessing_daily_skew.csv # Per-day Ch 4, Ch 5 & Ch 12 clock-skew and violation diagnostics
│   └── figures/                 # Real-data EDA figures (01–09) generated from official iAWE CSVs
├── checkpoints/                 # Trained model weights (gitignored)
└── tests/
    ├── test_download_datasets.py
    ├── test_eda_iawe.py
    └── test_preprocessing.py
```

---

## Quickstart & Reproducibility (Phase 1B — Dataset Acquisition & EDA)

### 1. Create an isolated Python 3.12 virtual environment

```powershell
# Using uv (recommended) or standard python -m venv
uv venv .venv --python 3.12 --seed
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download and verify the official iAWE electricity dataset

```powershell
python scripts/download_datasets.py --dataset iawe
```

This streams `electricity.tar.gz` (`438,575,772` bytes), verifies file integrity, records SHA-256 provenance in `data/raw/iawe/manifest.json`, and safely extracts `1.csv`–`12.csv` plus `labels.dat` into `data/raw/iawe/electricity/`. Use `--info-only --dataset all` to view verified licensing and access metadata for `iAWE`, `UK-DALE`, `REFIT`, and `IEDL`.

### 3. Run the chunked, checkpointed EDA audit pipeline

```powershell
python scripts/run_eda_iawe.py
```

Streams all 12 CSVs (`~1.48 GB`, `19.65M` rows) once in `500,000`-row chunks, stores resumable checkpoints in `data/processed/eda_cache/`, and exports `reports/iawe_channel_audit.csv` and `reports/iawe_eda_summary.json`.

### 4. Execute or inspect the EDA notebook

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_iawe.ipynb
```

Or open `notebooks/01_eda_iawe.ipynb` interactively in JupyterLab (`jupyter lab`). All 9 figures are saved to `reports/figures/`.

### 5. Run the Phase 2 leakage-free preprocessing pipeline

```powershell
python scripts/run_preprocessing.py --config configs/iawe_preprocessing.yaml
```

Cleans all monitored channels in `500,000`-row chunks (checkpointed under `data/processed/iawe_6s/checkpoints/`), aligns `Ch 1 + Ch 2` onto a strictly causal `6 s` grid (`(T - 6, T] -> T`), applies per-split QC & clock-skew quarantine, fits training-only scalers, writes `data/processed/iawe_6s/{train,val,test}.npz` + `scalers.json` + `metadata.json` (`13.84 MB` total, gitignored), and exports `reports/preprocessing_summary.json` and `reports/preprocessing_daily_skew.csv`.

### 6. Run automated tests

```powershell
pytest tests/ -v
```

---

## Key Empirical Findings (Summary)

Full tables, visualisations, and preprocessing specifications are documented in [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md):

- **All 12 iAWE channels verified:** `Ch 1–2` EM6400 Mains (`4,391,059` rows each; `4,391,011` aligned valid rows after `"\\N"` NULL filtering), `Ch 3–11` jPlugs (`fridge`, 2 `air conditioners`, `washing machine`, `laptop`, `iron`, `kitchen outlets`, `TV`, `water filter`), and `Ch 12` `water motor` (`6 s` Current Cost sensor omitted from NILMTK metadata).
- **EM6400 polling jitter:** `23.0%` of Mains intervals span `2–5 s` (`mean = 1.356 s`), meaning actual online coverage is `93.61%` and `dt`-integrated Mains energy is **`1,356.60 kWh`** (vs. `1,005.97 kWh` if naively summed at `1 s`).
- **Core-window energy balance (`Jun 13 – Aug 5`):** Submeters explain **`46.73%`** (`414.60 / 887.23 kWh`), leaving **`53.27%`** unmonitored residual (`fans`, `lights`, `geysers`, `kitchen loads`, `inverter losses`). The two ACs represent **`75.6%`** of core submetered energy.
- **Critical data-quality findings:** Variable jPlug clock skew on `Ch 5` (up to `~10.3 min` drift on `Jul 24`, `9,885` rows `> Mains + 5 W`), dual gap semantics in wall-switched jPlugs (`Ch 4`: `87%` wall-switched OFF vs. `10%` wireless dropouts while AC ON), and `Ch 12` duplicates (`997`) + `32,767 W` spikes.
- **Phase 2 design choices:** **`6 s` unified sampling grid** (`8 s` secondary variant for REFIT transfer), **`512` sample (`51.2 min`)** causal S2Pe window (`599` samples for Paper 1 midpoint baseline), and **Tier 1 targets** (`fridge`, `AC 1`, `AC 2`, `laptop`, `TV`).

---

## Dataset Attribution & Licenses

- **iAWE (CC BY 4.0):** N. Batra, M. Gulati, A. Singh, and M. B. Srivastava, *"It's Different: Insights into Home Energy Consumption in India,"* BuildSys 2013 (`10.1145/2528282.2528293`) and Official Archive v1.0.0 (`10.5281/zenodo.24361973`).
- **UK-DALE (CC BY 4.0):** J. Kelly and W. Knottenbelt, *Scientific Data* 2:150007, 2015 (`10.5286/ukerc.edc.000004`).
- **REFIT (CC BY 4.0):** D. Murray et al., *Scientific Data* 3:160122, 2016 (`10.15129/9ab14b0e-19ac-4279-938f-27f643078cec`).
- **IEDL (Article CC BY 4.0; dataset not publicly hosted):** D. R. Chavan, D. S. More, and A. M. Khot, *Energy Reports* 8:701–709, 2022 (`10.1016/j.egyr.2022.05.133`).
