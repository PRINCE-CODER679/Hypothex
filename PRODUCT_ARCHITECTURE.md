# HYPOTHEX — Dual-Engine Product & System Architecture (`PRODUCT_ARCHITECTURE.md`)

> **Product Vision:** Consumer-oriented **Electricity Consumption Intelligence System** helping ordinary households—starting in **Maharashtra, India**—understand where their electricity units (`kWh`) and rupees (`₹`) are going, whether or not they own smart-metering hardware.  
> **Implementation Boundary:** Engine 1 data acquisition, EDA, and leakage-free `6 s` preprocessing (`src/preprocessing/`, commit `b29bdf8`, `19/19` tests passing) are **completed**. All ML model training, Engine 2 pipelines, Tariff Engine code, backend APIs, and frontend UI described below are **proposed architecture specifications** (not yet implemented).

---

## 1. Architectural Principles

1. **Consumer-First Accessibility (Zero 6-Second Manual Burden):** Ordinary Maharashtra households will *never* be asked to type 6-second power readings. **Engine 2 (Low-Frequency Household Consumption Estimator)** is the primary consumer engine; **Engine 1 (Advanced NILM Engine)** serves hardware-equipped smart-meter / IoT monitor households seamlessly in parallel.
2. **Strict Separation of Consumption Estimation (`W` / `kWh`) from Tariff Calculation (`₹`):** Neither Engine 1 nor Engine 2 ever ingests or hardcodes electricity prices. ML models predict physical consumption exclusively; a versioned, deterministic **Maharashtra Tariff & Billing Engine** converts `kWh` into rupees (`₹`) using official MERC-regulated provider rules.
3. **Radical Provenance Transparency (`Measured` vs. `Estimated` vs. `Physics Prior`):** Every number surfaced to a consumer carries an explicit provenance tag and uncertainty interval. Estimated or physics-fallback breakdowns are never presented as measured appliance consumption.
4. **Physical Plausibility & Honest Residual Handling:** Predictions enforce non-negativity ($\ge 0$), honour declared appliance ownership (zero kWh for unowned appliances), and preserve an explicit **`Unknown / Unmonitored`** category instead of distorting appliance estimates to force an exact match with the total bill.

---

## 2. End-to-End Dual-Engine System Architecture

```mermaid
flowchart TD
    subgraph Inputs["1. Household Input Channels (Proposed & Completed)"]
        I1["Hardware Stream: 6s Timestamped Aggregate Active Power (W)"]
        I2["Monthly Electricity Bill Upload (PDF/Image OCR + Parser)"]
        I3["Manual Cumulative Meter Reading & Daily/Weekly Meter Photos"]
        I4["Historical Monthly Bills (1, 3, 6, or 12 Months)"]
        I5["Household Profile: Occupants, Rooms, Area, City, Appliance Inventory, Qty, Rating, Star Rating, Usage"]
    end

    subgraph E1["2A. Engine 1 — Advanced NILM Engine (Hardware Users)"]
        E1P["COMPLETED: Causal 6s Preprocessing, QC Masking, Train Scalers & Lazy Windows (src/preprocessing/)"]
        E1M["PROPOSED: Experimental 1D CNN -> GRU -> Attention -> Multi-Target S2Pe Endpoint Model"]
        E1I["PROPOSED: Interval Integration (W -> kWh) + Explicit Unknown Residual"]
        I1 --> E1P --> E1M --> E1I
    end

    subgraph E2["2B. Engine 2 — Low-Frequency Household Consumption Estimator (Primary Consumer Engine)"]
        E2R["PROPOSED: Input Validator, Daily/Monthly Normaliser & Cold-Start Router"]
        E2F["PROPOSED: Physics-Based Fallback Estimator (0-Bill / Cold-Start Prior)"]
        E2K["PROPOSED: Candidate A — Neighbourhood KNN (Paper 4)"]
        E2N["PROPOSED: Candidate B — Feature-Guided NMF (Paper 5)"]
        E2T["PROPOSED: Candidate C — Transferable Tensor Factorisation / TTF (Paper 6)"]
        E2C["PROPOSED: Ownership Mask, Non-Negativity, Uncertainty Calibration & Unknown Residual"]
        I2 --> E2R
        I3 --> E2R
        I4 --> E2R
        I5 --> E2R
        E2R --> E2F --> E2C
        E2R --> E2K --> E2C
        E2R --> E2N --> E2C
        E2R --> E2T --> E2C
    end

    subgraph Tariff["3. Decoupled Maharashtra Tariff & Billing Engine (PROPOSED)"]
        T1["Provider Selector: MSEDCL (Default) / BEST / Adani (AEML) / Tata Power (TPC-D)"]
        T2["Versioned MERC Tariff Schedule (Telescopic Slabs, Fixed, Wheeling, Monthly FAC, 16% ED, ToD)"]
        T3["Bill Reconciliation + Average & Marginal Slab Cost Attribution (INR)"]
        E1I --> T3
        E2C --> T3
        T1 --> T2 --> T3
    end

    subgraph App["4. Consumer Intelligence & Explainability Layer (PROPOSED)"]
        A1["Appliance Breakdown Dashboard (kWh, INR, Confidence Interval, Provenance Badge)"]
        A2["Anomaly Flags & Bill-Spike Diagnostics (vs. Household History & Climate)"]
        A3["Grounded LLM / RAG Advisor (Deterministic Numbers Only + BEE Efficiency Guidance)"]
        T3 --> A1 --> A2 --> A3
    end
```

---

## 3. Engine 1 — Advanced NILM Engine (Hardware-Enabled Path)

- **Target Users:** Households with compatible IoT energy monitors / smart CT clamps / utility HAN gateways automatically streaming aggregate household active power (`W`).
- **Completed Foundation (Phase 1B & Phase 2 — Commit `b29bdf8`):**
  - Verified ingestion & cleaning of official `iAWE` (`src/preprocessing/cleaning.py`).
  - Exact `Ch 1 + Ch 2` alignment and strictly causal `(T - 6, T] -> T` `6 s` resampling (`src/preprocessing/alignment.py`).
  - Per-split quality-control masking, non-stationary clock-skew quarantine, and explicit `int8` provenance codes (`src/preprocessing/quality_control.py`).
  - Leakage-free chronological splits with `3,606 s` purge buffers, training-only `TargetAwareScaler`, and lazy `LazySlidingWindowDataset` (`src/preprocessing/splits.py`, `normalization.py`, `windowing.py`).
- **Proposed Experimental Modeling (Phase 3A — Not Yet Started):**
  - Benchmark ladder: Paper 1 `S2P Midpoint CNN (L=599)` → `S2Pe CNN (L=512)` → `S2Pe GRU` → `S2Pe CNN–GRU` → proposed `S2Pe CNN–GRU–Attention`, plus UK-DALE / REFIT cross-dataset transfer ablations.
- **Output Contract:** Timestamped per-appliance active power $\hat{P}_k(t) \ge 0$ (`W`), time-integrated energy $\hat{E}_k = \sum_t \hat{P}_k(t)\Delta t / 3{,}600{,}000$ (`kWh`), unknown residual $\hat{E}_{\text{unknown}}$, and provenance label `ESTIMATED_HIGH_FREQ_NILM`.

---

## 4. Engine 2 — Low-Frequency Household Consumption Estimator (Primary Consumer Path)

- **Target Users:** Ordinary Maharashtra households without smart submetering hardware.
- **Supported Proposed Input Channels:**
  1. **Monthly Electricity Bill Upload:** Utility bill PDF or photograph (e.g., MSEDCL / BEST / AEML / TPC-D bill) parsed into deterministic fields: billing start/end dates, billed units (`kWh`), sanctioned load / phase, provider, tariff category, fixed/wheeling/FAC/ED line items, and historical 6–12 month bar-chart consumption printed on standard Maharashtra bills! *(Key Maharashtra insight: standard MSEDCL monthly bills print a 6-to-12-month historical consumption chart directly on a single bill—meaning **uploading ONE Maharashtra bill can often unlock 6–12 months of historical aggregate `kWh` immediately** if accurately extracted and user-confirmed!)*
  2. **Manual Cumulative Meter Reading:** User enters meter kWh reading + date/time; consecutive readings compute interval delta $\Delta E = R_{t_2} - R_{t_1}$ (guarded against meter rollover/reset and typos).
  3. **Daily or Weekly Meter Photographs:** Mobile photo capture with OCR reading extraction and mandatory human-in-the-loop confirmation before updating cumulative history.
  4. **Historical Monthly Consumption:** Manual entry or CSV import of past monthly kWh totals.
  5. **Structured Household Profile:**
     - Dwelling & demographics: city/district (mapped to Maharashtra climate sub-zone: Coastal Konkan/Mumbai, Western Plateau/Pune, Vidarbha/Marathwada hot-dry), occupants, rooms, floor area (`sq. ft.`).
     - Appliance inventory: category, quantity, rated wattage (`W`) or tonnage (`TR`), BEE star rating (`1–5` star, inverter vs. fixed-speed), approximate daily usage duration & seasonal months active.
- **Independent Algorithm Portfolio (Evaluated Separately First):**
  - **Physics-Based Fallback Estimator** (profile-only / zero-bill / sparse cold-start prior)
  - **Neighbourhood KNN** (Paper 4 — similarity over energy features + household profile)
  - **Feature-Guided NMF** (Paper 5 — non-negative latent matrix reconstruction + static features)
  - **Transferable Tensor Factorisation (TTF)** (Paper 6 — cross-region transferable appliance factors $\mathbf{A}$ adapted to Maharashtra reference homes)
- **Output Contract:** Per-appliance monthly/daily kWh estimate $\hat{E}_{h,a,m} \ge 0$, calibrated confidence interval $[\hat{E}^{\text{low}}_{h,a,m}, \hat{E}^{\text{high}}_{h,a,m}]$, explicit `Unknown / Unmonitored` residual kWh, active algorithm ID, and provenance badge (`PHYSICS_PRIOR`, `KNN_ESTIMATE`, `NMF_ESTIMATE`, or `TTF_ESTIMATE` — never labeled `MEASURED`).

---

## 5. Decoupled Maharashtra Tariff & Billing Engine (Proposed)

### 5.1 Why Consumption and Pricing Must Be Strictly Decoupled

1. **Regulatory Volatility:** Maharashtra Electricity Regulatory Commission (MERC) issues Multi-Year Tariff (MYT) orders, annual revisions, review orders, and **monthly Fuel Adjustment Charge (FAC)** updates. Embedding prices in ML models would invalidate trained weights every month.
2. **Non-Linear Telescopic Slab Distortion:** Under Maharashtra's telescopic slab billing, the same `100 kWh` AC load costs **₹396** in the `0–100` slab but **₹1,753** (plus wheeling & duty) above `500 kWh`. ML models must learn physical load physics (`kWh`), while the tariff engine applies exact billing arithmetic.

### 5.2 Verified Official Maharashtra Tariff Structure (MERC / MSEDCL 5th Control Period)

Based on MERC's MYT framework for MSEDCL (**Case No. 217 of 2024**, reviewed/finalized under **Case No. 75 of 2025**) and parallel Mumbai licensees regulated by MERC:

| Component | MSEDCL LT-I(B) Residential (Verified MYT Reference) | Mumbai Parallel Licensees (BEST / AEML / TPC-D) | Architectural Handling in Tariff Engine |
| --- | --- | --- | --- |
| **Energy Slabs (Telescopic)** | `0–100` kWh: **₹3.96/kWh**<br>`101–300` kWh: **₹10.80/kWh**<br>`301–500` kWh: **₹15.03/kWh**<br>`>500` kWh: **₹17.53/kWh** *(LT-I(A) BPL subsidized separately)* | Separate MERC-approved telescopic tables (e.g., BEST `₹3.84–₹13.07`, TPC-D `₹4.70–₹12.64`, AEML competitive schedule) | Versioned JSON/YAML tariff tables keyed by `(provider_id, tariff_category, effective_from, effective_to)` |
| **Fixed / Demand Charge** | Single-phase: **₹130/month** *(minor municipal variation ~₹10)*<br>Three-phase: **₹435/month** | Provider-specific fixed monthly slab / sanctioned-load charges | Parameterized by `phase_type`, `sanctioned_load_kw`, `billing_days` (prorated cleanly for non-30-day cycles) |
| **Wheeling Charge** | **₹1.60/kWh** (LT network uniform charge) | Provider-specific MERC LT wheeling rate | Applied per unit consumed across total billed kWh |
| **Fuel Adjustment Charge (FAC)** | **Dynamic monthly variable (`₹/kWh`)** (positive surcharge or negative credit per MERC approval) | Utility-specific monthly FAC filings | Stored as time-indexed `(provider_id, yyyy-mm) -> fac_rate`; defaults to user's bill-extracted FAC when uploaded |
| **Electricity Duty (ED) & Levies** | **16%** statutory duty under Maharashtra Electricity Duty Act on `(Energy + Fixed + Wheeling)` (subject to BPL/state exemptions) + applicable statutory cess/ToSE | Same Maharashtra state statutory duty framework | Explicit rule formula per tariff order; always reconciled against user's uploaded bill total to expose any unmodeled arrears/penalties |
| **Time-of-Day (ToD) Readiness** | Emerging MERC 5th Control Period ToD incentives (midday solar-hour rebate `15–25%`; evening peak surcharge `+20%` where applicable) | Applicable to eligible residential smart-meter tiers | Optional input hook: **Engine 1** (6 s timestamped) can compute exact ToD cost; **Engine 2** (monthly-only) applies flat telescopic slabs without fabricating hourly ToD splits |

### 5.3 Appliance Rupee Attribution Policy (Two Transparent Views)

Because telescopic slabs are non-linear, the Tariff Engine computes **two transparent rupee views** for every appliance estimate $\hat{E}_a$:

1. **Proportional (Average-Rate) Bill Share:**
   $$\text{Cost}^{\text{avg}}_a = \left(\text{Variable Bill Total}\right) \times \frac{\hat{E}_a}{E^{\text{total}}}$$
   Sums cleanly across appliances + `Unknown / Unmonitored` to equal the variable energy bill (Fixed Charges displayed separately as a shared connection cost, never falsely blamed on one appliance!).
2. **Marginal ("What-If Savings") Slab Impact:**
   $$\text{Savings}^{\text{marginal}}_a(\Delta) = \text{Bill}\!\left(E^{\text{total}}\right) - \text{Bill}\!\left(E^{\text{total}} - \Delta\right)$$
   Accurately tells a Maharashtra household consuming `420 kWh` that reducing AC consumption by `80 kWh` saves money at the **top `301–500` slab rate (`₹15.03 + ₹1.60 wheeling + FAC + 16% ED`)**, not the low `0–100` slab rate!

---

## 6. Component Readiness Matrix (Completed vs. Proposed)

| System Layer | Component | Current Status | Repository Artifact |
| --- | --- | --- | --- |
| **Engine 1 Data** | iAWE downloader, EDA pipeline, executed notebook, 9 figures | **Completed** | `scripts/download_datasets.py`, `scripts/run_eda_iawe.py`, `notebooks/01_eda_iawe.ipynb`, `DATASET_ANALYSIS.md` |
| **Engine 1 Preprocessing** | Causal 6 s alignment, QC/skew quarantine, splits, train scalers, lazy windowing | **Completed (`b29bdf8`)** | `src/preprocessing/*`, `configs/iawe_preprocessing.yaml`, `scripts/run_preprocessing.py`, `tests/test_preprocessing.py` (`19/19` passing) |
| **Engine 1 Models** | Paper 1 S2P CNN baseline, S2Pe CNN/GRU/CNN–GRU–Attention, transfer | **Proposed (Phase 3A)** | `src/models/`, `src/training/`, `src/evaluation/` (placeholders only) |
| **Engine 2 Data** | Prayas eMARC, IDEAL/REFIT, PRECON/Dataport ingestion & monthly tensor builder | **Proposed (Phase 3B)** | Planned under `src/estimator_data/` |
| **Engine 2 Models** | Physics Fallback, KNN, NMF, STF, TTF & cold-start / calibration harness | **Proposed (Phase 3C)** | Planned under `src/estimator/` |
| **Tariff Engine** | Versioned MSEDCL / MERC / Mumbai provider slab & marginal-cost engine | **Proposed (Phase 4)** | Planned under `src/tariff/` & `configs/tariffs/` |
| **Product Layer** | Bill OCR/parser, meter-photo ingestion, API, RAG advisor, consumer UI | **Proposed (Phase 5)** | Not yet started |
