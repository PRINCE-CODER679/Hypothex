# HYPOTHEX — Phase 2 Preprocessing & Dataset Preparation Report

**Dataset:** Official iAWE Electricity Dataset (`v1.0.0`, Delhi, India, `Asia/Kolkata` / IST)  
**Pipeline Entry Point:** [`scripts/run_preprocessing.py`](scripts/run_preprocessing.py)  
**Configuration:** [`configs/iawe_preprocessing.yaml`](configs/iawe_preprocessing.yaml)  
**Machine-Readable Audit:** [`reports/preprocessing_summary.json`](reports/preprocessing_summary.json) & [`reports/preprocessing_daily_skew.csv`](reports/preprocessing_daily_skew.csv)  
**Status:** Phase 2 completed and verified (`19/19` unit tests passing); no model training has been executed yet.

---

## 1. Executive Summary

Phase 2 implements a modular, memory-efficient, and leakage-free preprocessing package under [`src/preprocessing/`](src/preprocessing/) that transforms the raw `1.48 GB` iAWE CSV archive into compact, chronologically isolated, quality-controlled `6 s` datasets (`train.npz`, `val.npz`, `test.npz` totaling **`13.84 MB`** on disk) with lazy index-based sliding window generation and training-only normalisation.

Key engineering and scientific safeguards verified on real iAWE measurements:

1. **Zero future leakage during resampling:** Raw 1 s / irregular readings are aggregated onto an exact `6 s` UTC grid using strictly causal right-closed, right-labeled bins `(T - 6, T] -> T`. Missing Mains intervals (`28,712` bins, `3.70%`) remain `NaN` and are never zero-filled.
2. **Strict chronological split isolation:** Splitting occurs *before* quality-control masking and normalisation, enforcing **`3,606 s` (`> 1 hour`) purge buffers** between `train -> val` and `val -> test`. Automated window-boundary assertions verify zero overlap across all 4 window configurations (`256`, `512`, `599`, `1024`).
3. **Explicit label provenance separation (`int8` `label_codes`):** Directly measured ground truth (`code = 1`) is strictly separated from Mains-verified wall-switched OFF (`code = 2`), unverified dropouts (`code = 0`), anomalies (`code = -1`), and energy-conservation/clock-skew masks (`code = -2`). Mains-derived OFF labels are never silently conflated with direct measurements during evaluation.
4. **Empirical skew quarantine without arbitrary global shifts:** Per-day lag and energy-conservation diagnostics across `Ch 4`, `Ch 5`, and `Ch 12` confirm that jPlug clock drift varies dynamically by day (`-6 s` on normal days vs. `-618 s` to `+720 s` on drifted days). Six severely corrupted channel-days (`2` on `ac_1`, `4` on `ac_2`) are quarantined alongside point-level `±2`-bin edge masking rather than applying a misleading global shift.
5. **Data-driven experimental target gating:** `water_filter` (`Ch 11`) meets coverage thresholds across all three splits (`train`, `val`, `test`) and is retained as an optional experimental target (`primary_plus_experimental`). `water_motor` (`Ch 12`) stopped logging on `2013-07-05` (`0` validation bins, `0` test bins) and is therefore **excluded** from the main chronological splits.
6. **Lazy windowing eliminates RAM blowup:** Storing only 1D valid window start indices consumes **`3.31 MB`** for `434,308` training `s2pe_causal_512` windows instead of **`848.26 MB`** for a dense `float32` tensor (a **>250x** memory reduction; **`1,563.34 MB` -> `3.05 MB`** at `L = 1024`).

---

## 2. Pipeline Architecture & Module Map

| Module | Path | Responsibility |
| --- | --- | --- |
| Configuration | [`src/preprocessing/config.py`](src/preprocessing/config.py) | Typed dataclasses & strict YAML validation (enforces `causal_right` resampling and `>= 3600 s` purge buffers) |
| Data Cleaning | [`src/preprocessing/cleaning.py`](src/preprocessing/cleaning.py) | Chunked (`500,000`-row) C-level CSV streaming (`timestamp`, `W` only), MySQL `"\N"` NULL handling, sorting, deduplication preferring finite readings, negative & spike masking |
| Mains Alignment | [`src/preprocessing/alignment.py`](src/preprocessing/alignment.py) | Exact inner join of `Ch 1` + `Ch 2`, strictly causal `(T - 6, T] -> T` binning, missing-interval `NaN` preservation |
| Quality Control | [`src/preprocessing/quality_control.py`](src/preprocessing/quality_control.py) | Per-day clock-skew diagnostics, energy-conservation violation & `±2`-bin edge masking, dual gap classification (`code = 2` vs `code = 0`), `total_ac` provenance composition |
| Splitting & Stats | [`src/preprocessing/splits.py`](src/preprocessing/splits.py) | Chronological slicing before QC/scaling, purge-buffer assertions, per-split coverage/ON-cycle statistics, experimental target gating |
| Normalisation | [`src/preprocessing/normalization.py`](src/preprocessing/normalization.py) | Training-only `TargetAwareScaler` (`zscore` / `minmax`), separate `direct_only` & `with_inferred_off` scalers, exact `inverse_transform` back to Watts with `NaN` preservation |
| Lazy Windowing | [`src/preprocessing/windowing.py`](src/preprocessing/windowing.py) | `LazySlidingWindowDataset` returning `(X, Y, validity_mask, target_timestamp)`, vectorized prefix-sum filtering, batched slicing, split-isolation verification |
| Orchestrator | [`src/preprocessing/pipeline.py`](src/preprocessing/pipeline.py) | Resumable per-channel checkpoints, full pipeline orchestration, JSON/CSV report generation, `load_processed_split()` loader |
| CLI Entry Point | [`scripts/run_preprocessing.py`](scripts/run_preprocessing.py) | Reproducible command-line runner with `--config`, `--force`, and `--skip-window-audit` flags |

---

## 3. Data Cleaning Audit (All Monitored Channels)

All 9 monitored channels (`Ch 1–5, 7, 10–12`) were streamed directly from `data/raw/iawe/electricity/` in `500,000`-row chunks. Negative values (`W < 0`) and hardware saturation spikes (`W > channel_max_watts`) are masked to `NaN` *prior* to timestamp deduplication so that a clean reading at a duplicate timestamp is preferred over a corrupted duplicate.

| Ch | Channel Name | Raw Rows | MySQL `"\N"` NULLs | Raw Inversions | Duplicates Removed | Negative `W` Masked | Spikes Masked (`> Cap`) | Cap (`W`) | Retained Valid Rows | Raw Range (`W`) | Clean Range (`W`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `mains` (Phase 1) | 4,391,059 | 20 | 0 | 0 | 0 | 0 | 10,000 | 4,391,039 | 0.00 – 4,233.19 | 0.00 – 4,233.19 |
| 2 | `mains` (Phase 2) | 4,391,059 | 48 | 0 | 0 | 0 | 0 | 10,000 | 4,391,011 | 0.00 – 6,390.87 | 0.00 – 6,390.87 |
| 3 | `fridge` | 4,538,844 | 0 | 0 | 0 | 0 | 0 | 1,500 | 4,538,844 | 0.00 – 879.31 | 0.00 – 879.31 |
| 4 | `ac_1` | 640,250 | 0 | 0 | 0 | 0 | 0 | 3,000 | 640,250 | 0.00 – 2,060.26 | 0.00 – 2,060.26 |
| 5 | `ac_2` | 516,704 | 0 | 0 | 0 | 0 | **5** | 3,000 | 516,699 | 0.00 – 5,207.12 | 0.00 – 2,746.56 |
| 7 | `laptop` | 2,550,997 | 0 | 0 | 0 | **3** | 0 | 300 | 2,550,994 | -48.93 – 113.26 | 0.00 – 113.26 |
| 10 | `television` | 428,937 | 0 | 0 | 0 | 0 | 0 | 500 | 428,937 | 0.00 – 79.62 | 0.00 – 79.62 |
| 11 | `water_filter` | 1,694,622 | 0 | 0 | 0 | 0 | 0 | 300 | 1,694,622 | 0.00 – 57.23 | 0.00 – 57.23 |
| 12 | `water_motor` *(audited; excluded from split)* | 448,809 | 0 | **63** | **997** | 0 | **4** | 2,500 | 447,808 | 0.00 – 32,767.00 | 0.00 – 1,095.00 |

- **Zero out-of-year or invalid timestamp rows** occurred across all 9 channels (`plausible_year = 2013`).
- **Genuine operating signatures preserved:** Fridge compressor startup inrush (`879.31 W` < `1,500 W` cap) and rated AC operating peaks (`2,060 W` on `Ch 4`; `2,747 W` on `Ch 5` after masking the `5` corrupted spikes between `3,244 W` and `5,207 W`) remain fully intact.
- **Unmonitored / excluded channels:** Channels 6 (`washing machine`), 8 (`iron`), and 9 (`kitchen outlets`) were excluded following the Phase 1B EDA audit due to sparse/zero usable operating cycles. Appliances absent from iAWE (ceiling fans, lighting, water heater/geyser, microwave, induction cooktop, kettle) are explicitly **not** claimed.

---

## 4. Aggregate Mains Alignment & Causal 6-Second Resampling

- **Exact inner join (`Ch 1` + `Ch 2`):** Both EM6400 mains streams share `4,391,059` identical Unix-second timestamps (`0` unpaired rows in either meter). Exactly **`48` timestamps** where either meter reported MySQL `"\N"` (`20` in `Ch 1`, `48` in `Ch 2`, overlapping on `20` timestamps) are omitted from the combined sum rather than zero-filled, yielding **`4,391,011` valid 1 s combined Mains rows**.
- **Strictly causal resampling convention (`(T - 6, T] -> T`):** Every raw timestamp `t` maps to `T = ((t + 5) // 6) * 6`, averaging all valid samples inside `(T - 6, T]`. Bin `T` never incorporates any sample at `t > T`, guaranteeing zero future look-ahead for causal S2Pe endpoint models.
- **Regular grid coverage (`2013-06-13 00:00:00` to `2013-08-05 21:03:18` IST):**
  - Total 6 s grid bins (full core span including the two 1 h purge buffers): **`775,834`**
  - Valid combined Mains bins: **`747,122` (`96.30%`)**
  - Missing Mains bins preserved as `NaN`: **`28,712` (`3.70%`)** (never zero-filled)
  - Combined 6 s Mains statistics: mean **`713.06 W`**, median **`415.75 W`**, p95 **`2,550.68 W`**, max **`8,628.07 W`**.

---

## 5. Timestamp Skew Investigation, Quality Control & Label Provenance

### 5.1 Explicit `int8` Provenance / Quality Codes

Every target timestamp stores an explicit `int8` code alongside its `float32` Watt value (`NaN` whenever `code <= 0`):

| Code | Constant | Stored `Y` | Meaning |
| ---: | --- | --- | --- |
| `1` | `LABEL_DIRECT_MEASURED` | Measured `W` | Directly measured submeter reading passing all energy-conservation & skew checks (default strict ground truth) |
| `2` | `LABEL_INFERRED_WALL_OFF` | `0.0 W` | High-power wall-switched appliance (`ac_1`, `ac_2`, `total_ac` only) verified OFF via `>= 120 s` absence, `>= 1,000 W` Mains drop at boundary (when previously ON), and `Mains < 1,000 W` |
| `0` | `LABEL_UNKNOWN_OR_DROPOUT` | `NaN` | Missing submeter reading where OFF cannot be physically verified (e.g., short dropouts, wireless loss while Mains high, or low-power TV) |
| `-1` | `LABEL_MASKED_ANOMALY` | `NaN` | Missing aggregate Mains bin or cleaned hardware glitch |
| `-2` | `LABEL_MASKED_SKEW_OR_EC` | `NaN` | Masked due to energy-conservation violation (`sub > Mains + 100 W`), `±2`-bin transition buffer, or quarantined clock-skew day |

### 5.2 Variable Clock-Skew Diagnostics (No Arbitrary Global Shift)

Per-day cross-correlation lag search (`±720 s`) and energy-conservation auditing (full 121-row table in [`reports/preprocessing_daily_skew.csv`](reports/preprocessing_daily_skew.csv)) confirmed that jPlug clock skew is **non-stationary**:

- On normal days, `Ch 5 (ac_2)` aligns at `best_lag_s = 0 s` or `-6 s` (a single 6 s bin) with `r_lag0 = 0.60–0.98` and `< 1.5%` edge-transition violations.
- On drifted days, lag jumps erratically in both directions (`-618 s` to `+720 s`), proving that an arbitrary global shift would corrupt well-aligned days.
- Six severely drifted channel-days exceeded quarantine criteria (`>= 5%` violations with `>= 20` bins and `|lag| >= 30 s`, or `>= 10%` physical impossibility rate) and were quarantined as `LABEL_MASKED_SKEW_OR_EC (-2)`:

| Split | Target | Day (IST) | Matched Bins | Violation Bins (`> Mains + 100 W`) | Violation Rate | `r` at Lag 0 | Optimal Lag (`s`) | `r` at Best Lag | Quarantine Rule Triggered |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | `ac_1` (`Ch 4`) | `2013-07-01` | 1,926 | 184 | 9.55% | 0.0426 | +720 | 0.0524 | `severe_lag_and_violation` |
| `val` | `ac_1` (`Ch 4`) | `2013-07-24` | 930 | 73 | 7.85% | 0.2868 | -420 | 0.4961 | `severe_lag_and_violation` |
| `train` | `ac_2` (`Ch 5`) | `2013-07-02` | 4,615 | 684 | 14.82% | 0.4002 | 0 | 0.4002 | `severe_energy_violation_rate` *(partial-night drift)* |
| `train` | `ac_2` (`Ch 5`) | `2013-07-16` | 1,600 | 283 | 17.69% | 0.2901 | +534 | 0.4156 | `severe_lag_and_violation` |
| `val` | `ac_2` (`Ch 5`) | `2013-07-22` | 606 | 173 | 28.55% | 0.3785 | -36 | 0.5413 | `severe_lag_and_violation` |
| `val` | `ac_2` (`Ch 5`) | `2013-07-24` | 1,064 | 259 | 24.34% | -0.2236 | -618 | 0.5538 | `severe_lag_and_violation` |

> **Transparency note on moderate-violation days:** Two additional `ac_2` days — `2013-07-17` (`train`: `173/1,853 = 9.34%`, `best_lag = 0 s`) and `2013-08-04` (`test`: `92/1,081 = 8.51%`, `best_lag = -6 s`) — fell just below the `10%` unshifted day-quarantine threshold. Every individual violating bin plus its `±2`-bin (`±12 s`) edge buffer was masked (`code = -2`), removing transient clock-jitter artifacts while retaining the remaining well-aligned portions of those days.

### 5.3 Target Coverage Before vs. After Quality-Control Masking

Computed across all `745,922` valid Mains 6 s bins inside `train + val + test` (excluding the `1,200` purge-buffer bins):

| Target (Ch) | Raw Measured Bins (`%` of Valid Mains) | Point EC Violations | Edge-Buffered Masked | Quarantined Skew Bins (Days) | Retained Direct Valid `code=1` (`%`) | Inferred Wall-OFF `code=2` (`%`) | Unknown / Dropout `code=0` | Total Usable `code∈{1,2}` (`%`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fridge` (`Ch 3`) | 703,292 (94.28%) | 0 | 0 | 0 (0) | **703,292 (94.28%)** | 0 (0.00%) | 42,630 | 703,292 (94.28%) |
| `ac_1` (`Ch 4`) | 57,150 (7.66%) | 386 | 574 | 2,856 (2) | **54,015 (7.24%)** | 594,761 (79.74%) | 94,011 | 648,776 (86.98%) |
| `ac_2` (`Ch 5`) | 73,798 (9.89%) | 2,372 | 4,267 | 7,885 (4) | **63,384 (8.50%)** | 372,998 (50.00%) | 299,126 | 436,382 (58.50%) |
| `laptop` (`Ch 7`) | 367,745 (49.30%) | 0 | 0 | 0 (0) | **367,745 (49.30%)** | 0 (0.00%) | 378,177 | 367,745 (49.30%) |
| `television` (`Ch 10`) | 70,654 (9.47%) | 0 | 0 | 0 (0) | **70,654 (9.47%)** | 0 (0.00%) *(disabled)* | 675,268 | 70,654 (9.47%) |
| `total_ac` (`Ch 4+5`) | — | 274 *(sum)* | — | *(inherited)* | **26,516 (3.55%)** | 370,669 (49.69%) | 335,668 | 397,185 (53.25%) |
| `water_filter` (`Ch 11`, exp.) | 297,011 (39.82%) | 0 | 0 | 0 (0) | **297,011 (39.82%)** | 0 (0.00%) | 448,911 | 297,011 (39.82%) |
| `water_motor` (`Ch 12`, excl.) | 282,491 (37.87%) | 25 | 46 | 0 (0) | **282,445 (37.87%)** *(train only)* | 0 (0.00%) | 463,431 | 282,445 (37.87%) |

**Critical empirical caveats for Phase 3 modeling:**

1. **Wall-switched zero-OFF observation (`ac_1`, `ac_2`, `television`):** Because wall-switched jPlugs lose power when switched off, **`100.0%`** of directly measured (`code = 1`) bins for `ac_1`, `ac_2`, `total_ac`, and `television` are active ON readings (`ac_1` train min `277.5 W`, `ac_2` train min `109.5 W`, `television` train min `53.4 W`).
   - For **`ac_1`**, **`ac_2`**, and **`total_ac`**, Phase 3 training should use `mask_mode="with_inferred_off"` (`code in {1, 2}`) so models observe physically verified `0 W` OFF periods alongside active runs, while Phase 3 **evaluation** must report **active-state MAE/RMSE strictly on `code == 1`** separately from **verified-OFF false-positive power on `code == 2`**.
   - For **`television` (`~74 W`, `std = 2.14 W`)**, Mains-verified OFF inference is intentionally disabled because a `74 W` drop lies within unmonitored background noise (`200–400 W`). Consequently, iAWE `television` contains **no verified OFF labels** and cannot support standalone ON/OFF classification claims on iAWE without cross-dataset transfer (e.g., UK-DALE/REFIT) or explicit active-state-only reporting.
2. **Combined AC (`total_ac = Ch 4 + Ch 5`) semantics:** Because individual `ac_1` / `ac_2` OFF inference conservatively requires `Mains < 1,000 W` without cross-conditioning on the other AC submeter, `total_ac` has `code = 1` during **simultaneous dual-AC operation** (`26,516` bins across all splits; train mean `3,151.76 W`), `code = 2` during **verified dual-AC OFF** (`0 W`; `370,669` bins), and `code = 0` (masked) during single-AC-only periods. Both `primary_5` (separate `ac_1`, `ac_2`) and `combined_ac_4` (`total_ac`) configurations are saved for comparative evaluation in Phase 3.

---

## 6. Chronological Splits, Purge Buffers & Experimental Target Gating

### 6.1 Split Boundaries & Aggregate Mains Coverage

| Split | Start (IST) | End (IST) | Duration (Days) | Total 6 s Grid Bins | Valid Mains Bins (`%`) | Missing Mains (`NaN`) | Mains Mean / Median / p95 / Max (`W`) | Purge Gap After Split |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| **Train** | `2013-06-13 00:00:00` | `2013-07-18 23:59:54` | 36.00 | 518,400 | 495,301 (`95.54%`) | 23,099 | `753.04 / 422.70 / 2,587.63 / 8,628.07` | **`3,606 s`** (`>= 3,600 s`) |
| **Val** | `2013-07-19 01:00:00` | `2013-07-26 23:59:54` | 7.96 | 114,600 | 113,307 (`98.87%`) | 1,293 | `573.81 / 380.52 / 2,369.66 / 4,681.50` | **`3,606 s`** (`>= 3,600 s`) |
| **Test** | `2013-07-27 01:00:00` | `2013-08-05 21:03:18` | 9.84 | 141,634 | 137,314 (`96.95%`) | 4,320 | `686.50 / 413.91 / 2,570.65 / 6,228.52` | — |

### 6.2 Per-Split Target Coverage & Operating Cycles

Operating cycles count contiguous active runs (`y >= on_threshold_w` on `code == 1` readings), bridging brief `<= 30 s` telemetry glitches so single appliance runs are not artificially fragmented.

| Target (ON Threshold) | Train: Direct Bins (`%`) / ON Bins / Cycles | Val: Direct Bins (`%`) / ON Bins / Cycles | Test: Direct Bins (`%`) / ON Bins / Cycles | Train / Val / Test Usable `code∈{1,2}` (`%`) | Status |
| --- | --- | --- | --- | --- | --- |
| `fridge` (`>= 20 W`) | `465,524 (93.99%)` / `296,830` / `1,087` | `106,175 (93.71%)` / `62,188` / `79` | `131,593 (95.83%)` / `107,071` / `53` | `93.99% / 93.71% / 95.83%` | **Primary** |
| `ac_1` (`>= 50 W`) | `36,755 (7.42%)` / `36,755` / `45` | `5,600 (4.94%)` / `5,600` / `6` | `11,660 (8.49%)` / `11,660` / `13` | `90.04% / 61.37% / 97.05%` | **Primary** |
| `ac_2` (`>= 50 W`) | `48,808 (9.85%)` / `48,808` / `132` | `4,215 (3.72%)` / `4,215` / `16` | `10,361 (7.55%)` / `10,361` / `37` | `62.93% / 48.54% / 50.76%` | **Primary** |
| `laptop` (`>= 10 W`) | `256,225 (51.73%)` / `235,839` / `159` | `44,136 (38.95%)` / `32,303` / `41` | `67,384 (49.07%)` / `56,362` / `57` | `51.73% / 38.95% / 49.07%` | **Primary** |
| `television` (`>= 20 W`) | `37,536 (7.58%)` / `37,536` / `137` | `14,979 (13.22%)` / `14,979` / `45` | `18,139 (13.21%)` / `18,139` / `47` | `7.58% / 13.22% / 13.21%` | **Primary (ON-only caveat)** |
| `total_ac` (`>= 50 W`) | `17,457 (3.52%)` / `17,457` / `36` | `2,479 (2.19%)` / `2,479` / `6` | `6,580 (4.79%)` / `6,580` / `25` | `56.11% / 45.89% / 49.00%` | **Combined AC Config** |
| `water_filter` (`>= 10 W`) | `77,636 (15.67%)` / `866` / `116` | `101,321 (89.42%)` / `906` / `131` | `118,054 (85.97%)` / `1,117` / `164` | `15.67% / 89.42% / 85.97%` | **Included (Experimental)** |
| `water_motor` (`>= 50 W`) | `282,445 (57.02%)` / `1,413` / `32` | **`0 (0.00%)`** / **`0`** / **`0`** | **`0 (0.00%)`** / **`0`** / **`0`** | `57.02% / 0.00% / 0.00%` | **Excluded (`0` val/test)** |

### 6.3 Experimental Target Verification Decision

Inclusion criteria (`configs/iawe_preprocessing.yaml`): `>= 1,000` direct valid bins AND `>= 100` active ON bins in **each** of `train`, `val`, and `test`.

- **`water_filter` (`Ch 11`) — INCLUDED** (available under target config `primary_plus_experimental`): Started logging on `2013-07-12`, achieving `77,636 / 101,321 / 118,054` direct bins and `116 / 131 / 164` active RO-pump cycles across `train / val / test`. Note its strong class imbalance (`~0.9–1.1%` active duty cycle, `~52–57 W` pump bursts vs. `0.36 W` standby), requiring masked loss and active-event metrics.
- **`water_motor` (`Ch 12`) — EXCLUDED** from the main chronological splits: Stopped logging on `2013-07-05`, leaving **`0` validation samples and `0` test samples**. Including it in the main split would render validation and test evaluation impossible. (Its full cleaning and `train`-split audit statistics remain recorded in `reports/preprocessing_summary.json` should a separate early-window `Jun 13 – Jul 5` sub-study be desired later.)

---

## 7. Lazy Sliding Window Generation & Split Isolation Proof

`LazySlidingWindowDataset` precomputes a 1D index of valid window starts using vectorized prefix sums over missing Mains bins (ensuring zero `NaN`s in any input window `X` and zero grid discontinuities), returning `(X, Y, validity_mask, target_timestamp)` on demand without materialising dense 3D window tensors in RAM.

### 7.1 Valid Window Counts — `primary_5` (`fridge, ac_1, ac_2, laptop, television`)

| Window Configuration | Mode (Target Offset) | Mask Mode | Train Windows | Val Windows | Test Windows | Train Lazy Index RAM vs. Dense `float32` | Verified Split Gaps (`T->V` / `V->T`) |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `s2p_midpoint_599` (`59.9 min`) | `midpoint` (`+299`) | `direct_only` | 428,446 | 95,383 | 123,517 | `3.27 MB` vs. `979.00 MB` | `3,606 s` / `3,606 s` |
| `s2pe_causal_512` (`51.2 min`) | `endpoint` (`+511`) | `direct_only` | 434,308 | 97,382 | 124,556 | `3.31 MB` vs. `848.26 MB` | `3,606 s` / `3,606 s` |
| `ablation_causal_256` (`25.6 min`) | `endpoint` (`+255`) | `direct_only` | 455,424 | 103,475 | 128,887 | `3.48 MB` vs. `444.75 MB` | `3,606 s` / `3,606 s` |
| `ablation_causal_1024` (`102.4 min`) | `endpoint` (`+1023`) | `direct_only` | 400,215 | 87,363 | 117,393 | `3.05 MB` vs. `1,563.34 MB` | `3,606 s` / `3,606 s` |
| `s2p_midpoint_599` (`59.9 min`) | `midpoint` (`+299`) | `with_inferred_off` | 437,190 | 96,526 | 126,244 | `3.34 MB` vs. `998.98 MB` | `3,606 s` / `3,606 s` |
| `s2pe_causal_512` (`51.2 min`) | `endpoint` (`+511`) | `with_inferred_off` | 443,825 | 98,543 | 127,628 | `3.39 MB` vs. `866.85 MB` | `3,606 s` / `3,606 s` |
| `ablation_causal_256` (`25.6 min`) | `endpoint` (`+255`) | `with_inferred_off` | 465,279 | 104,676 | 132,023 | `3.55 MB` vs. `454.37 MB` | `3,606 s` / `3,606 s` |
| `ablation_causal_1024` (`102.4 min`) | `endpoint` (`+1023`) | `with_inferred_off` | 409,395 | 88,480 | 119,810 | `3.12 MB` vs. `1,599.20 MB` | `3,606 s` / `3,606 s` |

### 7.2 Valid Window Counts — `combined_ac_4` (`fridge, total_ac, laptop, television`)

| Window Configuration | Mask Mode | Train Windows (`total_ac` valid) | Val Windows (`total_ac` valid) | Test Windows (`total_ac` valid) |
| --- | --- | ---: | ---: | ---: |
| `s2p_midpoint_599` | `direct_only` | 427,592 (`15,017`) | 95,213 (`1,789`) | 123,502 (`6,580`) |
| `s2pe_causal_512` | `direct_only` | 433,508 (`14,717`) | 97,212 (`1,952`) | 124,541 (`6,520`) |
| `s2p_midpoint_599` | `with_inferred_off` | 432,825 (`248,912`) | 95,758 (`41,150`) | 124,927 (`61,109`) |
| `s2pe_causal_512` | `with_inferred_off` | 439,172 (`252,368`) | 97,741 (`41,848`) | 125,921 (`61,798`) |

Full per-target label counts for `primary_5`, `combined_ac_4`, and `primary_plus_experimental` across all 4 window lengths are stored in [`reports/preprocessing_summary.json`](reports/preprocessing_summary.json).

---

## 8. Training-Only Normalisation (`TargetAwareScaler`)

All Z-score scalers (`(x - mean) / max(std, 1e-6)`) were fitted **exclusively on the `train` split** (`1371061800` – `1374172194` UTC) and persisted to `data/processed/iawe_6s/scalers.json` (gitignored alongside processed splits; full parameters mirrored in `reports/preprocessing_summary.json`). Masked / `NaN` entries remain `NaN` through both `transform` and `inverse_transform`.

| Channel / Target | `direct_only` Mean (`W`) | `direct_only` Std (`W`) | `direct_only` `N` (Train) | `with_inferred_off` Mean (`W`) | `with_inferred_off` Std (`W`) | `with_inferred_off` `N` (Train) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Aggregate Mains (`Ch 1+2`)** | **753.04** | **910.71** | 495,301 | *(same)* | *(same)* | 495,301 |
| `fridge` (`Ch 3`) | 59.34 | 46.94 | 465,524 | 59.34 | 46.94 | 465,524 |
| `ac_1` (`Ch 4`) | 1,717.87 | 257.83 | 36,755 | **141.58** | **478.17** | 445,977 |
| `ac_2` (`Ch 5`) | 1,303.83 | 673.79 | 48,808 | **204.18** | **543.71** | 311,675 |
| `laptop` (`Ch 7`) | 35.21 | 16.36 | 256,225 | 35.21 | 16.36 | 256,225 |
| `television` (`Ch 10`) | 73.88 | 2.14 | 37,536 | 73.88 | 2.14 | 37,536 |
| `total_ac` (`Ch 4+5`) | 3,151.76 | 620.94 | 17,457 | **202.97** | **779.67** | 277,904 |
| `water_filter` (`Ch 11`) | 0.87 | 4.82 | 77,636 | 0.87 | 4.82 | 77,636 |

---

## 9. Runtime, Memory Profile & Verification

### 9.1 End-to-End Execution Profile (`scripts/run_preprocessing.py`)

Measured on Windows 11 / Python 3.12.14 (`.venv`) processing 9 raw iAWE CSV channels (`1` checkpoint hit on `Ch 1`, `8` channels freshly streamed & cleaned):

| Stage | Elapsed Time (`s`) | Process RSS Snapshot (`MB`) |
| --- | ---: | ---: |
| Startup | — | `66.20 MB` |
| Stage 1: Chunked CSV cleaning & checkpointing (9 channels) | `33.67 s` | `292.20 MB` |
| Stage 2: Mains alignment & causal 6 s resampling | `2.02 s` | `215.41 MB` *(after freeing 1 s arrays)* |
| Stage 3: Chronological split slicing & purge checks | `0.04 s` | — |
| Stage 4: Per-split QC, skew diagnostics & combined AC | `43.82 s` | `313.94 MB` |
| Stages 5–6: Coverage stats, experimental gating & train scaler fit | `0.36 s` | — |
| Stage 7: Save compressed split NPZs & metadata (`13.84 MB` total) | `2.19 s` | — |
| Stage 8: Full lazy window audit & split-isolation verification (24 configs) | `4.03 s` | `346.70 MB` |
| **Total Wall-Clock Runtime / Peak OS Working Set (RSS)** | **`86.15 s`** | **Peak RSS: `869.80 MB`** |

### 9.2 Automated Verification Suite (`pytest tests/ -v`)

All **`19/19`** automated tests pass (`2.79 s`), including `13` dedicated Phase 2 tests in [`tests/test_preprocessing.py`](tests/test_preprocessing.py) verifying:

1. MySQL `"\N"` NULL handling, negative-power masking, hardware saturation spike masking, and out-of-year timestamp filtering.
2. Out-of-order sorting and deterministic duplicate resolution preferring finite readings over corrupted duplicates.
3. Exact inner-join Mains combination (`W1 + W2`) and `NaN` preservation when either meter is missing.
4. Strict causality proof for `(T - 6, T] -> T` resampling (mutating future samples at `t > T` leaves bin `T` bit-for-bit identical).
5. Point-level energy-conservation masking, `±2`-bin edge buffers, daily clock-skew quarantine, dual gap separation (`code = 2` vs `code = 0`), TV inferred-OFF prohibition, and `total_ac` provenance rules.
6. Lazy sliding window indexing for both `midpoint` (`L = 599`, offset `+299`) and `endpoint` (`L = 512`, offset `+511`), NaN-Mains skipping, `direct_only` vs `with_inferred_off` masking, and `get_batch()` parity.
7. Chronological split isolation, `>= 3600 s` purge-buffer enforcement, and zero scaler leakage (outliers placed in `val`/`test` have zero effect on training-fitted scalers; fitting on `val`/`test` raises `ValueError`).
8. Exact `zscore` and `minmax` inverse transformation back to Watts, `NaN` mask preservation, JSON round-trip persistence, and end-to-end synthetic pipeline execution including `water_motor` exclusion.

---

## 10. Known Limitations & Readiness for Phase 3

1. **Single Indian household scope:** Processed splits originate strictly from one Delhi residence (`iAWE`). Phase 3 experiments on these splits measure *intra-home temporal generalisation* only; cross-household generalisation claims require external multi-home transfer datasets (`UK-DALE`, `REFIT`).
2. **High unmonitored residual (`~53%`):** Unmonitored fans, lighting, geysers, and kitchen loads create realistic Indian household background noise that challenges low-power targets (`laptop`, `television`, `water_filter`).
3. **Wall-switched TV OFF absence:** `television` (`Ch 10`) has zero directly measured OFF bins and disabled Mains OFF inference; Phase 3 evaluation must treat TV transparently rather than fabricating OFF labels.
4. **Combined AC single-unit masking:** Under `combined_ac_4`, periods where only one AC runs remain cautiously masked (`code = 0`) to prevent cross-channel label assumptions; Phase 3 should compare `primary_5` (per-unit ACs) against `combined_ac_4` directly.

**Phase 3 is ready to begin upon review:** Use `load_processed_split("data/processed/iawe_6s", split_name, window_spec=..., target_config=..., mask_mode=..., apply_normalization=True)` to feed Paper 1 S2P (`L = 599`, midpoint) and proposed S2Pe (`L = 512`, causal endpoint) baselines cleanly.
