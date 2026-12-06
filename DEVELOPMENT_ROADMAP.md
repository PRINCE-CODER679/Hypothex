# HYPOTHEX — Revised Multi-Phase Development Roadmap (`DEVELOPMENT_ROADMAP.md`)

> **Geographical Launch Focus:** Maharashtra, India (MSEDCL statewide + Mumbai parallel licensees BEST, AEML, TPC-D).  
> **Strategic Shift:** Expanded from a single high-frequency NILM research prototype into a **dual-engine consumer Electricity Consumption Intelligence System** combining **Engine 1 (Advanced NILM)** and **Engine 2 (Low-Frequency Household Consumption Estimator)** with a strictly decoupled **Maharashtra Tariff Engine**.

---

## 1. Completed Milestones (Verified in Git History)

| Phase | Scope & Deliverables | Status | Verification Proof |
| --- | --- | --- | --- |
| **Phase 1A** | Initial NILM literature review (Papers 1–3) & architecture hypothesis | **Completed** | Commit `3ff2da1` |
| **Phase 1B** | Multi-dataset audit (`iAWE`, `UK-DALE`, `REFIT`, `IEDL`), official `iAWE` acquisition, chunked EDA pipeline, executed notebook, 9 empirical visualisations | **Completed** | Commit `7b02cc8`, `DATASET_ANALYSIS.md`, `notebooks/01_eda_iawe.ipynb` |
| **Phase 2A** | Engine 1 leakage-free preprocessing (`src/preprocessing/`), causal `6 s` alignment, QC & non-stationary skew quarantine, chronological splits with `3,606 s` purge buffers, training-only scalers, lazy sliding windows (`L=256/512/599/1024`) | **Completed** | Commit `b29bdf8`, `PREPROCESSING_REPORT.md`, **`19/19` tests passing** (`pytest tests/ -v`) |
| **Phase 2B (Current)** | Research expansion across Papers 1–6, Maharashtra-first dataset feasibility investigation, read-only `iAWE` monthly reuse audit, MERC/MSEDCL tariff architecture, dual-engine product & evaluation planning | **Completed (Awaiting Review)** | `RESEARCH_ANALYSIS.md`, `PRODUCT_ARCHITECTURE.md`, `HOUSEHOLD_ESTIMATOR_RESEARCH.md`, `DATASET_FEASIBILITY_REPORT.md`, `HOUSEHOLD_ESTIMATOR_PLAN.md`, `DEVELOPMENT_ROADMAP.md` |

---

## 2. Planned Implementation Roadmap

### Phase 3A — Engine 1 (Advanced NILM) Baselines & Ablations *(Ready to Start Immediately)*
- **Objective:** Evaluate the proposed `1D CNN → GRU → Attention → Multi-Target S2Pe` hypothesis rigorously on existing `data/processed/iawe_6s/` and open transfer datasets (`UK-DALE`, `REFIT`).
- **Deliverables:**
  - `src/models/`: Paper 1 `S2P Midpoint CNN (L=599)`, `S2Pe CNN (L=512)`, `S2Pe GRU`, `S2Pe CNN–GRU`, `S2Pe CNN–GRU–Attention`.
  - `src/training/` & `src/evaluation/`: Masked multi-target loss (strictly respecting `label_code == 1` vs `code == 2` evaluation stratification!), MAE (W), RMSE (W), ON/OFF F1, integrated energy error (kWh), latency & model size.
  - Controlled transfer-learning study (`UK-DALE`/`REFIT` -> `iAWE`) for compatible targets (`fridge`, `television`, `laptop`) + negative-transfer checks.
- **Exit Gate:** Reproducible ablation report showing whether S2Pe CNN–GRU–Attention outperforms simpler baselines under matched `6 s` preprocessing.

### Phase 3B — Engine 2 Data Acquisition & Monthly/Daily Benchmark Pipeline *(Recommended Next Consumer Priority)*
- **Objective:** Build a clean, leakage-free, household-separated data pipeline (`src/estimator_data/`) for low-frequency monthly and daily household consumption benchmarking.
- **Deliverables:**
  1. **License & schema verification + ingestion of Prayas eMARC (`doi:10.7910/DVN/YJ5SP1`)** — primary real Maharashtra (`Pune`, `Aurangabad`) multi-season dataset (handling 1-appliance-per-home structural sparsity and GPRS missingness thresholds).
  2. **Ingestion of CC BY 4.0 multi-home benchmarks (`IDEAL` `10.7488/ds/2836` & `REFIT`)** — fully commercial-safe development & testing cohorts.
  3. **Formal access requests:** Submit LUMS academic DUA for **PRECON** (42 South Asian homes, 12 months, AC/fridge/UPS) and (if academic affiliation applies) Pecan Street Dataport University Free tier (`75` homes) strictly for Papers 4–6 reproducibility verification.
  4. **Demographic/Efficiency Prior Tables:** Parse open **CEEW IRES 2020** (`10.7910/DVN/U8NYUP`) Maharashtra subset + published **BEE–CLASP 2024** efficiency specs strictly into read-only prior lookup tables for the Physics Fallback estimator.
  5. **Read-only `iAWE` July 2013 probe adapter** (without altering `data/processed/iawe_6s/`).
- **Exit Gate:** Verified household-split monthly/daily tensors, full EDA report on `eMARC` missingness/coverage, and unit tests proving zero cross-household leakage.

### Phase 3C — Engine 2 Independent Algorithm Benchmarking, Cold-Start & Calibration
- **Objective:** Implement and benchmark all six Engine 2 candidates independently under [HOUSEHOLD_ESTIMATOR_PLAN.md](HOUSEHOLD_ESTIMATOR_PLAN.md).
- **Deliverables:**
  - `src/estimator/`: `SimpleAverageBaseline`, `PhysicsFallbackEstimator`, `NeighbourhoodKNN` (Paper 4), `FeatureGuidedNMF` (Paper 5), `StandardTensorFactorisation`, `TransferableTensorFactorisation` (Paper 6).
  - Cold-start ablation curves (`n = 0, 1, 3, 6, 12` bills + 14–30 day daily meter deltas).
  - Split conformal / empirical uncertainty calibration (PICP & MPIW) + automated negative-transfer detector (`PRECON`/`IDEAL` → `eMARC`).
- **Exit Gate:** Verified benchmark report demonstrating calibrated predictions, positive transfer (or safe fallback), and zero violation of non-negativity/ownership/unknown-residual invariants.

### Phase 4 — Decoupled Maharashtra Tariff Engine & Consumer Input Ingestion
- **Objective:** Build deterministic billing calculation and low-friction consumer input ingestion completely decoupled from ML weights.
- **Deliverables:**
  - `src/tariff/`: Versioned MERC tariff registry (`MSEDCL LT-I(B)` & `LT-I(A)`, `BEST`, `AEML`, `TPC-D`), telescopic slab calculator, fixed & wheeling charges, monthly FAC schedule, 16% Electricity Duty, ToD support for Engine 1, and dual rupee attribution (average share + marginal slab savings).
  - Bill parser / OCR prototype for standard Maharashtra utility bills (including extracting the printed 6–12 month consumption history bar chart with mandatory user confirmation) + cumulative meter-reading / meter-photo validator.
- **Exit Gate:** 100% deterministic unit-test parity against real published MSEDCL/MERC sample bills across all slabs (`0–100`, `101–300`, `301–500`, `>500` kWh).

### Phase 5 — Consumer Product, Explainability & Opt-In Maharashtra Reference Panel
- **Objective:** Deliver the consumer-facing web/mobile intelligence platform and close the 2024–2026 Maharashtra data gap ethically.
- **Deliverables:**
  - Backend orchestration API routing households seamlessly to Engine 1 (if smart meter linked) or Engine 2 (default bill/meter-photo/profile workflow).
  - Anomaly detection & bill-spike explanations grounded strictly in deterministic Engine 1/2 + Tariff outputs (RAG retrieves verified BEE efficiency guides and MERC tariff rules; LLM never fabricates numbers).
  - Consumer dashboard displaying explicit **`Measured` vs. `Estimated` vs. `Physics Prior`** badges, confidence intervals, and `Unknown / Unmonitored` share.
  - **Long-term Data Strategy:** Launch a privacy-preserving, consent-based **2026+ Maharashtra Reference Panel** (partnering with Pune/Mumbai/Nagpur volunteer households or institutions with low-cost smart plugs on ACs, fridges, and geysers) to collect modern inverter-AC and BLDC-fan ground truth.

---

## 3. Unresolved Questions & Risk Register

| Risk / Unresolved Question | Severity | Impact | Planned Mitigation |
| --- | --- | --- | --- |
| **No public 2024–2026 Maharashtra appliance dataset** | **High** | Modern inverter ACs & BLDC fans differ from 2018–2020 `eMARC` appliances | Use `eMARC` (2018–2020) as primary empirical anchor now, update Physics Fallback with 2024 BEE star-rating curves, and plan an opt-in 2026+ Maharashtra reference cohort. |
| **`eMARC` 1-appliance-per-home structural sparsity** | **High** | Limits multi-appliance co-occurrence supervision per home in Maharashtra | Leverage masked loss in NMF/TTF, validate dense multi-appliance modeling on `PRECON`/`IDEAL`/`REFIT`, and verify exact `eMARC` file schemas in Phase 3B before modeling. |
| **Commercial licensing constraints on `Dataport` & `PRECON`** | **High** | Academic-only weights cannot be shipped directly into a commercial product | Keep strict artifact provenance tags separating `CC BY 4.0` / `CC0` production-eligible datasets (`eMARC`, `IDEAL`, `REFIT`, `iAWE`) from academic-only reproducibility benchmarks (`Dataport`). |
| **Negative cross-region transfer (`UK/US -> Maharashtra`)** | **Medium–High** | Blindly transferring US central HVAC or UK heating patterns could worsen accuracy | Restrict $\mathbf{A}^{\text{src}}$ transfer to physically compatible categories and enforce the automated validation negative-transfer gate (`Section 5.5` of `HOUSEHOLD_ESTIMATOR_PLAN.md`). |
| **1-bill cold-start ambiguity & noisy user profiles** | **Medium** | Self-reported appliance hours can over- or under-estimate real usage by >30% | Extract 6–12 month history printed on MSEDCL bills whenever available, encourage 14–30 day meter-photo check-ins, and display honest confidence intervals + over-allocation warnings. |
| **Monthly FAC & MERC tariff mid-year revisions** | **Medium** | Outdated hardcoded tariffs erode consumer trust in rupee estimates | Maintain versioned tariff configs (`configs/tariffs/`) decoupled from ML models, preferring the user's bill-printed FAC when a bill is uploaded. |
