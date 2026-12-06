# HYPOTHEX

**Consumer-oriented Electricity Consumption Intelligence System for Indian households (initial focus: Maharashtra, India).**

HYPOTHEX helps ordinary households understand where their electricity units (`kWh`) and monthly bill rupees (`₹`) are going through a **dual-engine intelligence architecture** paired with a **strictly decoupled Maharashtra Tariff Engine (MERC / MSEDCL / Mumbai utilities)**:

1. **Engine 1 — Advanced NILM Engine (Hardware-Enabled Path):** High-frequency (`6 s`) aggregate active-power disaggregation investigating a proposed `1D CNN → GRU → Attention → Multi-Target S2Pe` architecture (grounded in Papers 1–3) for households with compatible monitoring hardware.
2. **Engine 2 — Low-Frequency Household Consumption Estimator (Primary Consumer Path):** Hardware-free monthly/daily appliance energy estimation from electricity bills, cumulative meter readings, meter photos, and household profiles, evaluating independent candidate algorithms (**Physics Fallback**, **Neighbourhood KNN**, **Feature-Guided NMF**, and **Transferable Tensor Factorisation [TTF]**, grounded in Papers 4–6).

> **Current Project Status:**
> - [x] **Phase 1A:** Initial NILM literature review (Papers 1–3)
> - [x] **Phase 1B:** Multi-dataset audit (`iAWE`, `UK-DALE`, `REFIT`, `IEDL`), official `iAWE` acquisition, chunked EDA pipeline, executed notebook, and 9 real-data figures ([DATASET_ANALYSIS.md](DATASET_ANALYSIS.md))
> - [x] **Phase 2A (Engine 1):** Leakage-free `6 s` preprocessing pipeline (`src/preprocessing/`), causal alignment, QC & skew quarantine, chronological splits with `3,606 s` purge buffers, training-only scalers, and lazy sliding windows ([PREPROCESSING_REPORT.md](PREPROCESSING_REPORT.md), commit `b29bdf8`, `19/19` tests passing)
> - [x] **Phase 2B (Research Expansion & Dual-Engine Design):** Six-paper primary-source verification, Maharashtra-first dataset feasibility investigation (`2024–2026` audit), read-only `iAWE` monthly reuse audit, MERC/MSEDCL tariff architecture, cold-start & evaluation planning
> - [ ] **Phase 3A:** Engine 1 NILM baseline reproduction (`Paper 1 S2P CNN`) & `S2Pe` ablations
> - [ ] **Phase 3B–3C:** Engine 2 dataset pipeline (`Prayas eMARC`, `IDEAL`, `REFIT`, `PRECON`) & independent KNN / NMF / STF / TTF benchmarking
> - [ ] **Phase 4–5:** Decoupled Maharashtra Tariff Engine, bill/meter-photo ingestion, RAG explainability, and consumer dashboard

**No ML models (CNN, GRU, Attention, KNN, NMF, or TTF) have been trained yet, and no model accuracy results are claimed.**

---

## Core Documentation Index

| Document | Purpose |
| --- | --- |
| [RESEARCH_ANALYSIS.md](RESEARCH_ANALYSIS.md) | Consolidated primary-source verification of **all 6 research papers** (Papers 1–3 for Engine 1; Papers 4–6 for Engine 2) |
| [PRODUCT_ARCHITECTURE.md](PRODUCT_ARCHITECTURE.md) | End-to-end dual-engine architecture, consumer input channels, and decoupled Maharashtra Tariff Engine (MERC/MSEDCL/BEST/AEML/TPC-D) |
| [HOUSEHOLD_ESTIMATOR_RESEARCH.md](HOUSEHOLD_ESTIMATOR_RESEARCH.md) | Mathematical & methodological deep-dive into Papers 4 (KNN), 5 (NMF), and 6 (TTF) |
| [DATASET_FEASIBILITY_REPORT.md](DATASET_FEASIBILITY_REPORT.md) | Maharashtra-first dataset audit (`2024–2026` findings), 15-dataset comparison matrix, and empirical read-only `iAWE` daily/monthly reuse audit |
| [HOUSEHOLD_ESTIMATOR_PLAN.md](HOUSEHOLD_ESTIMATOR_PLAN.md) | Engine 2 cold-start feasibility (`0/1/3/6/12` bills & daily), Physics Fallback estimator, tariff separation contract, and fair evaluation plan |
| [DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md) | Revised multi-phase implementation plan, exit gates, and risk register |
| [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md) | Completed Phase 1B `iAWE` EDA & multi-dataset NILM coverage audit |
| [PREPROCESSING_REPORT.md](PREPROCESSING_REPORT.md) | Completed Phase 2A Engine 1 preprocessing audit (`b29bdf8`) |

---

## Repository Structure

```text
Hypothex/
├── README.md                        # Project overview, dual-engine status & documentation index
├── RESEARCH_ANALYSIS.md             # Consolidated analysis of all 6 foundational research papers
├── PRODUCT_ARCHITECTURE.md          # Complete dual-engine & Maharashtra tariff system architecture
├── HOUSEHOLD_ESTIMATOR_RESEARCH.md  # Detailed mathematical analysis of Papers 4, 5 & 6 (KNN, NMF, TTF)
├── DATASET_FEASIBILITY_REPORT.md    # Maharashtra-first dataset audit, comparison matrix & iAWE reuse study
├── HOUSEHOLD_ESTIMATOR_PLAN.md      # Engine 2 cold-start, physics fallback & evaluation specification
├── DEVELOPMENT_ROADMAP.md           # Revised multi-phase implementation roadmap & risk register
├── DATASET_ANALYSIS.md              # Completed Engine 1 iAWE EDA findings
├── PREPROCESSING_REPORT.md          # Completed Engine 1 Phase 2 preprocessing verification report
├── configs/
│   └── iawe_preprocessing.yaml      # Reproducible Engine 1 preprocessing & windowing specification
├── requirements.txt                 # Data analysis, preprocessing, notebook, and testing dependencies
├── .gitignore                       # Excludes .venv, raw/processed datasets, checkpoints, secrets & caches
├── data/
│   ├── raw/                         # Downloaded archives & extracted CSVs (gitignored)
│   └── processed/                   # Intermediate EDA caches & processed 6s splits (gitignored)
├── notebooks/
│   └── 01_eda_iawe.ipynb            # Executed Engine 1 EDA notebook backed by cached audit artifacts
├── scripts/
│   ├── download_datasets.py         # Reproducible iAWE downloader & dataset metadata audit
│   ├── run_eda_iawe.py              # Single-pass chunked CSV audit & checkpointed caching pipeline
│   └── run_preprocessing.py         # Engine 1 CLI runner generating processed splits, scalers & reports
├── src/
│   ├── preprocessing/               # Completed Engine 1 cleaning, causal alignment, QC, splits & lazy windows
│   ├── models/                      # Planned Phase 3A: S2P baselines & CNN-GRU-Attention models
│   ├── training/                    # Planned Phase 3A: training & transfer-learning loops
│   └── evaluation/                  # Planned Phase 3A: MAE, RMSE, ON/OFF F1, energy error & latency metrics
├── experiments/                     # Experiment configs and run tracking (large artifacts gitignored)
├── reports/
│   ├── iawe_channel_audit.csv       # Per-channel empirical audit table (all 12 iAWE channels)
│   ├── iawe_eda_summary.json        # Machine-readable alignment, energy balance & diagnostic summary
│   ├── preprocessing_summary.json   # Engine 1 cleaning, QC, split, windowing, scaler & runtime summary
│   ├── preprocessing_daily_skew.csv # Per-day Ch 4, Ch 5 & Ch 12 clock-skew and violation diagnostics
│   └── figures/                     # Real-data EDA figures (01–09) generated from official iAWE CSVs
├── checkpoints/                     # Trained model weights (gitignored)
└── tests/
    ├── test_download_datasets.py
    ├── test_eda_iawe.py
    └── test_preprocessing.py
```

---

## Reproducing Completed Engine 1 Pipelines & Tests

### 1. Create an isolated Python 3.12 virtual environment
```powershell
uv venv .venv --python 3.12 --seed
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download iAWE, run EDA, and run Engine 1 preprocessing
```powershell
python scripts/download_datasets.py --dataset iawe
python scripts/run_eda_iawe.py
python scripts/run_preprocessing.py --config configs/iawe_preprocessing.yaml
```

### 3. Run automated verification suite (`19/19` tests)
```powershell
pytest tests/ -v
```

---

## Dataset Attribution & Licenses

- **iAWE (CC BY 4.0):** Batra et al., *BuildSys* 2013 (`10.5281/zenodo.24361973`).
- **Prayas eMARC (Open Research / Harvard Dataverse):** Prayas (Energy Group), *Household energy consumption data: Processed data* (`10.7910/DVN/YJ5SP1`).
- **IDEAL (CC BY 4.0):** Pullinger et al., *Scientific Data* 8:146, 2021 (`10.7488/ds/2836`).
- **REFIT (CC BY 4.0):** Murray, Stankovic & Stankovic, *Scientific Data* 4:160122, 2017 (`10.15129/9ab14b0e-19ac-4279-938f-27f643078cec`).
- **UK-DALE (CC BY 4.0):** Kelly & Knottenbelt, *Scientific Data* 2:150007, 2015 (`10.5286/ukerc.edc.000004`).
- **ENERTALK (CC BY 4.0):** Shin et al., *Scientific Data* 6:193, 2019 (`10.1038/s41597-019-0212-5`).
- **PRECON (Academic DUA):** Nadeem & Arshad, *ACM e-Energy '19* (LUMS Energy Informatics Group).
- **Pecan Street Dataport (University Free = Non-Commercial Academic / Paid Commercial):** Pecan Street Inc. (`pecanstreet.org`).
- **CEEW IRES 2020 & Mathura–Bareilly:** Agrawal et al., Harvard Dataverse (`10.7910/DVN/U8NYUP`, `10.7910/DVN/GOCHJH`).
- **RESIDE-AC (CC0):** Tejaswini et al., *Energy Informatics* 5(S4), 2022 (`10.6084/m9.figshare.16869439`).
- **IEDL (Paper CC BY 4.0; raw data author-gated):** Chavan, More & Khot, *Energy Reports* 8:701–709, 2022 (`10.1016/j.egyr.2022.05.133`).
