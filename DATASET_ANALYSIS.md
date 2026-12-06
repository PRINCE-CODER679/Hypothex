# HYPOTHEX — Dataset Selection & Exploratory Data Analysis (`DATASET_ANALYSIS.md`)

> **Phase:** Phase 1B — Dataset Audit, Official iAWE Acquisition, and Exploratory Data Analysis (EDA)  
> **Upstream Design Context:** [RESEARCH_ANALYSIS.md](RESEARCH_ANALYSIS.md)  
> **Reproducible Artifacts:** [scripts/download_datasets.py](scripts/download_datasets.py) · [scripts/run_eda_iawe.py](scripts/run_eda_iawe.py) · [notebooks/01_eda_iawe.ipynb](notebooks/01_eda_iawe.ipynb) · [reports/iawe_channel_audit.csv](reports/iawe_channel_audit.csv) · [reports/iawe_eda_summary.json](reports/iawe_eda_summary.json)

All statistics, tables, anomalies, and visualisations reported in this document were computed directly from the official extracted iAWE electricity files (`data/raw/iawe/electricity/1.csv`–`12.csv` and `labels.dat`) and verified official metadata repositories for UK-DALE, REFIT, and IEDL. No model training has been started, and no metrics have been fabricated.

---

## 1. Multi-Dataset Availability, Licensing & Coverage Audit

Before committing to preprocessing and transfer-learning designs, we audited all four candidate NILM datasets listed in `RESEARCH_ANALYSIS.md`: **iAWE**, **UK-DALE**, **REFIT**, and **IEDL**.

| Dataset | Geography & Homes | Verified Availability & Acquisition Status | License & Citation | Temporal Span | Native Sampling Rate | Verified Role in HYPOTHEX |
| --- | --- | --- | --- | --- | --- | --- |
| **iAWE** (v1.0.0) | India (New Delhi), **1 home** (3-storey) | **Downloaded & verified locally.** Official Zenodo record (`10.5281/zenodo.24361973`) returned HTTP 403/timeouts to automated clients on this network; official authors' IITGN SharePoint archive (`iawe.github.io` 2023–2026 distribution) served `electricity.tar.gz` (`438,575,772` bytes; SHA-256 `70fb99369a658d4817427de24dfc1be81889e49dd743f2aa08349793f45145f6`). | **CC BY 4.0** (Batra et al., *BuildSys* 2013; Zenodo DOI `10.5281/zenodo.24361973`) | Mains: **74 days** (May 24 – Aug 5, 2013); submeters extend to Sep 18, 2013 | EM6400 Mains: `1 s` mode (`1.356 s` mean online); jPlugs: `1 s` (event-absent when wall-OFF); `Ch 12`: `6 s` | **Primary Indian target dataset** for EDA, Indian domain adaptation/fine-tuning, and held-out Indian evaluation |
| **UK-DALE** (2017 release) | UK (London / Southern England), **5 homes** | **Publicly accessible (HTTP 200 verified)** on UKERC Energy Data Centre (`ukdale.zip` ~3.5 GB & `ukdale.h5.tgz`, DOI `10.5286/ukerc.edc.000004`). Metadata audited directly from `JackKelly/UK-DALE_metadata`. | **CC BY 4.0** (Kelly & Knottenbelt, *Scientific Data* 2:150007, 2015) | House 1: **4.3 years** (Nov 2012 – Apr 2017); Houses 2–5: ~1.5–8 months | Appliances & whole-house: **6 s** (all 5 houses); Mains: **1 s** + **16 kHz** FLAC (Houses 1, 2, 5) | **Paper 1 baseline reproduction** & primary international pretraining source (`6 s` native alignment) |
| **REFIT** (Cleaned) | UK (Loughborough), **20 homes** | **Publicly listed** on Strathclyde PurePortal (`CLEAN_REFIT_081116.7z`, 490 MB; DOI `10.15129/9ab14b0e-19ac-4279-938f-27f643078cec`). Direct `/files/` HTTP fetches triggered a Cloudflare browser challenge (`403`), so browser-assisted download is expected in Phase 2. Metadata audited across all 20 buildings via `nilmtk`. | **CC BY 4.0** (Murray et al., *Scientific Data* 3:160122, 2016) | **~2 years** (Oct 2013 – Jun 2015) | **8 s** (aggregate + up to 9 IAMs per home; cleaned release forward-fills `< 2 min` NaNs and zeros `> 2 min` NaNs) | **Cross-house generalization & multi-home source pretraining** (`8 s` transfer ablation) |
| **IEDL** | India, **1 home** (aged appliances > 10 yr) | **Not publicly downloadable.** OpenAlex and Crossref confirm the *Energy Reports* paper (DOI `10.1016/j.egyr.2022.05.133`) is Gold Open Access, but **no public data repository** (Zenodo, GitHub, Mendeley, DataCite) hosts the measurement CSVs; data access requires contacting the authors directly. | Article: **CC BY 4.0** (Chavan, More & Khot, *Energy Reports* 8:701–709, 2022); raw dataset terms unverified | Reported ~1 year in literature summaries (unverified directly) | Reported **1-minute** (`60 s`) low-frequency (`P, Q, S, V, I, f, PF`) | **Deferred / blocked pending author release**; note `60 s` rate is too coarse for short-pulse appliances (`iron`, `water filter`) |

### 1.1 Verification Against Desired Indian Target Appliance List

`RESEARCH_ANALYSIS.md` defined 12 desired Indian residential appliance categories as a target wish-list rather than verified availability. Auditing each category individually across raw iAWE channels, UK-DALE YAML metadata (`building1`–`building5`), REFIT metadata (`building1`–`building20`), and IEDL yields the following verified matrix:

| Desired Appliance Category | iAWE (Verified Raw CSVs) | UK-DALE (5 Homes) | REFIT (20 Homes) | IEDL | Verification Notes |
| --- | --- | --- | --- | --- | --- |
| **Air conditioners** | **Yes** (`Ch 4`, `Ch 5` — 2 units) | No | No | Unverified | **Unique strength of iAWE**; UK datasets lack residential ACs, so cross-dataset transfer cannot pretrain ACs from UK-DALE/REFIT. |
| **Refrigerators** | **Yes** (`Ch 3`, 60 days) | **Yes** (H1, H2, H5; H4 freezer) | **Yes** (19/20 homes fridge / fridge-freezer) | Unverified | **Strongest cross-dataset transfer target** (present across iAWE, UK-DALE, and REFIT). |
| **Ceiling fans** | **No** (unmonitored circuits only) | Partial (H1 desk `fan` only) | Partial (H2 `Overhead Fan` only) | Unverified | Present in iAWE home (`Appliance-Metadata` & Aug 4 log) but **not individually submetered** in `1.csv`–`12.csv`. |
| **Lights** | **No** (unmonitored circuits only) | Partial (H1 lamps & `lighting_circuit`, H4 shared) | No | Unverified | Unmonitored in iAWE `1.csv`–`12.csv`; contributes substantially to the unmonitored Mains residual. |
| **Washing machines** | **Sparse** (`Ch 6`, 16 days, `6.6 h` logged) | **Yes** (H1, H2, H4*, H5) | **Yes** (19/20 homes) | Unverified | **Major domain shift:** iAWE's LG WP-9515 is a `~208–574 W` semi-automatic washer (no heater), unlike UK `~2,000 W` heated front-loaders. |
| **Water geysers** | **No** (unmonitored circuits only) | No (H1 `immersion heater` unmetered `meter 0`) | No | Unverified | Three 15 L geysers exist in iAWE home (`circuits.md`) on shared MCBs; **not individually submetered**. |
| **Electric ovens** | **No** | **Yes** (H5 `electric oven` only; H1 is `gas_oven`) | No | Unverified | Distinct from microwaves; absent from iAWE submeters. |
| **Microwaves** | **No dedicated channel** (mixed inside `Ch 9` `kitchen outlets`, `3.7 h`) | **Yes** (H1, H2, H4*, H5) | **Yes** (16/20 homes) | Unverified | `circuits.md` places microwave on Ground CT5; `Ch 9` logs only `13,340` rows (`8` days) of mixed kitchen loads. |
| **Televisions** | **Yes** (`Ch 10`, 39 days, `119 h` active) | **Yes** (H1, H4*, H5) | **Yes** (19/20 homes) | Unverified | **Strong transfer candidate** (steady `~74 W` plateau in iAWE; logs only while powered ON). |
| **Kettles** | **No** | **Yes** (H1*, H2, H3, H4*, H5) | **Yes** (14/20 homes) | Unverified | Standard UK benchmark appliance, **not present** in iAWE. |
| **Clothes irons** | **Sparse** (`Ch 8`, 11 days, `2.0 h` logged) | **Yes** (H1, H5) | No | Unverified | `43` heating pulses (`~974–1,290 W`, `PF = 1.0`) in iAWE — too sparse for standalone training, suitable only for episodic transfer tests. |
| **Water pumps** | **Yes** (`Ch 12` `water motor`, 37 days, `6 s`) | No (H1 `water pump` unmetered; `solar thermal pump` distinct) | No (H20 `pond pump` only) | Unverified | **Indian-specific overhead-tank load** (`52` valid runs, stops Jul 5 before Mains ends). |
| **Induction cooktops** | **No** | No (H5 has `electric_hob`, resistive/ceramic unconfirmed) | No | Unverified | Absent from all four audited public datasets. |
| *Extra in iAWE:* **Laptop computer** | **Yes** (`Ch 7`, 60 days, `2.55M` rows) | **Yes** (H1, H2, H3) | **Yes** (11/20 homes `computer`) | Unverified | Rich iAWE coverage (`23.02 kWh` matched); useful secondary multi-target load. |
| *Extra in iAWE:* **RO Water filter** | **Yes** (`Ch 11`, 25 days Jul 12–Aug 5) | No | No | Unverified | `1.69M` rows, draws `0.36 W` standby `99.16%` of time with `338` brief `~48 W` RO pump bursts. |

*\*In UK-DALE, `*` marks meters shared by multiple appliances (e.g., H1 meter 10 = kettle + food processor + sandwich maker; H4 meter 6 = washing machine + microwave + breadmaker).*

---

## 2. Official iAWE Dataset Structure & 12-Channel Audit

Inspecting the extracted archive (`data/raw/iawe/electricity/`, total **1.48 GB** uncompressed across **19,645,495** raw rows) revealed two important discrepancies against third-party NILMTK metadata (`nilmtk/dataset_converters/iawe/metadata/`):
1. **Channel 12 (`water motor`) is omitted from NILMTK's `building1.yaml`**, yet exists in `labels.dat` and `12.csv` (`448,809` rows at `6 s` resolution).
2. **EM6400 Mains sampling rate is misstated as `60 s` in NILMTK's `meter_devices.yaml`**, whereas raw `1.csv` and `2.csv` log at a `1 s` mode/median (`1.356 s` mean online interval).

### 2.1 Complete Channel Mapping, Schema & Integrity Table

| Ch | `labels.dat` Name | Meter Hardware | File Size (MB) | Schema (`N` Cols) | Raw Rows | `NaN`/`\N` in `W` | Dup TS | Non-Mono TS | Neg `W` | Spikes `>10 kW` | Start (IST) | End (IST) | Active Days | Raw 1s Span Cov (%) | Med / Mode `Δt` (s) | Max Gap (h) |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | ---: |
| **1** | `mains` | EM6400 (Mains 1) | 419.33 | `ts,W,VAR,VA,f,VLN,PF,A` (8) | 4,391,059 | **20** | 0 | 0 | 0 | 0 | 2013-05-24 05:30 | 2013-08-05 21:03 | 74 | 69.01 | 1 / 1 | 8.66 |
| **2** | `mains` | EM6400 (Mains 2) | 422.53 | `ts,W,VAR,VA,f,VLN,PF,A` (8) | 4,391,059 | **48** | 0 | 0 | 0 | 0 | 2013-05-24 05:30 | 2013-08-05 21:03 | 74 | 69.01 | 1 / 1 | 8.66 |
| **3** | `fridge` | jPlug | 244.83 | `ts,W,VAR,VA,f,V,PF,A` (8) | 4,538,844 | 0 | 0 | 0 | 0 | 0 | 2013-06-07 05:30 | 2013-08-05 22:02 | 60 | 88.01 | 1 / 1 | 3.44 |
| **4** | `air conditioner` | jPlug | 36.17 | `ts,W,VAR,VA,f,V,PF,A` (8) | 640,250 | 0 | 0 | 0 | 0 | 0 | 2013-06-07 20:34 | **2013-09-18 08:40** | 62 | 7.23 | 1 / 1 | 927.50 |
| **5** | `air conditioner` | jPlug | 30.05 | `ts,W,VAR,VA,f,V,PF,A` (8) | 516,704 | 0 | 0 | 0 | 0 | 0 | 2013-06-07 20:35 | **2013-09-13 18:40** | 56 | 6.11 | 1 / 1 | 903.87 |
| **6** | `washing machine` | jPlug | 1.35 | `ts,W,VAR,VA,f,V,PF,A` (8) | 23,740 | 0 | 0 | 0 | 0 | 0 | 2013-06-10 07:02 | 2013-08-04 12:29 | 16 | 0.50 | 1 / 1 | 115.27 |
| **7** | `laptop computer` | jPlug | 140.35 | `ts,W,VAR,VA,f,V,PF,A` (8) | 2,550,997 | 0 | 0 | 0 | **3** | 0 | 2013-06-07 06:34 | 2013-08-05 22:02 | 60 | 49.50 | 1 / 1 | 25.36 |
| **8** | `iron` | jPlug | 0.39 | `ts,W,VAR,VA,f,V,PF,A` (8) | 7,134 | 0 | 0 | 0 | 0 | 0 | 2013-06-07 15:07 | 2013-08-04 12:24 | 11 | 0.14 | 1 / 1 | 220.22 |
| **9** | `kitchen outlets` | jPlug | 0.69 | `ts,W,VAR,VA,f,V,PF,A` (8) | 13,340 | 0 | 0 | 0 | 0 | 0 | 2013-06-24 10:06 | 2013-08-04 14:52 | 8 | 0.37 | 1 / 1 | 507.29 |
| **10** | `television` | jPlug | 23.73 | `ts,W,VAR,VA,f,V,PF,A` (8) | 428,937 | 0 | 0 | 0 | 0 | 0 | 2013-06-12 11:56 | 2013-08-05 19:09 | 39 | 9.14 | 1 / 1 | 410.35 |
| **11** | `water filter` | jPlug | 87.31 | `ts,W,VAR,VA,f,V,PF,A` (8) | 1,694,622 | 0 | 0 | 0 | 0 | 0 | **2013-07-12 15:08** | 2013-08-05 22:02 | 25 | 80.76 | 1 / 1 | 1.97 |
| **12** | `water motor` | Current Cost CT | 5.57 | `timestamp,W` (**2**) | 448,809 | 0 | **997** | **63** | 0 | **3** | 2013-05-30 12:51 | **2013-07-05 15:41** | 37 | 14.35 | **6 / 6** | 10.77 |

![Daily logging density across all 12 iAWE channels](reports/figures/01_channel_coverage_timeline.png)

![Sampling interval breakdown and core hourly completeness](reports/figures/02_sampling_intervals_and_gaps.png)

---

## 3. Aggregate Mains Verification, Polling Jitter & Combination (`1.csv` + `2.csv`)

The New Delhi home is served by two utility meters (`1.csv` and `2.csv`) feeding disjoint sets of household circuits on the same grid voltage supply (`median(|VLN_1 - VLN_2|) = 0.0 V`).

- **Exact Timestamp Parity:** Both `1.csv` and `2.csv` contain identical timestamp sets (`4,391,059` rows each, `0` duplicates, `0` out-of-order timestamps, `0` out-of-2013 timestamps).
- **MySQL NULL Exclusions:** `20` rows in `1.csv` and `48` rows in `2.csv` contain literal `"\\N"` strings in `W` (sometimes while `f` and `VLN` remain numeric). Keeping strictly timestamps where both `W_1` and `W_2` are valid yields **`4,391,011` aligned rows**.
- **Critical Polling-Interval Finding:** Although EM6400 Mains has a `1 s` mode (`3,378,346` intervals, `76.9%`), **`1,009,746` intervals (`23.0%`) span `2–5 s`**, yielding a mean online polling step of **`1.356 s`** and an actual online time coverage of **`93.61%`** (`1,654.54` online hours out of `1,767.55` calendar hours; only `6.39%` genuine meter/grid downtime, with `120` gaps `> 60 s`, `32` gaps `> 1 h`, max gap `8.66 h`).
  - Integrating energy with actual online intervals (`Δt` capped at `5 s` to avoid integrating across outages) gives **`1,356.60 kWh`** total (`Mains 1: 358.64 kWh` [26.4%], `Mains 2: 997.96 kWh` [73.6%]).
  - A naive constant-`1 s` summation (`sum(W) / 3,600,000`) gives `1,005.97 kWh`, **underestimating true household energy by `25.8%`** — demonstrating the importance of resampling onto a uniform time grid or using true `Δt` when computing energy metrics (`RESEARCH_ANALYSIS.md` §7).
- **Multi-Modal Aggregate Demand Profile:** Combined Mains (`W_1 + W_2`) exhibits `min = 0.0 W`, `p05 = 224.07 W`, `median = 422.47 W`, `mean = 824.75 W` (`std = 1,060.25 W`), `p95 = 4,108.26 W`, `p99 = 4,643.50 W`, and `max = 8,911.16 W`. Three distinct density peaks appear at `~400 W` (base load), `~2,200 W` (single AC), and `~4,400 W` (dual ACs). Diurnal demand peaks sharply between **`20:00` and `01:00 IST`** (21:00 median = `2,712.7 W`, mean = `3,033.1 W`, p90 = `4,687.4 W`), versus daytime medians of `333–439 W`.

![Aggregate Mains distributions and diurnal demand profile](reports/figures/03_mains_distribution_and_diurnal.png)

---

## 4. Submetered Appliance Consumption, Energy Attribution & Signatures

### 4.1 Descriptive Power Statistics, Operating Cycles & Energy Balance

| Ch | Appliance | ON Thresh (W) | Active `>=` Thresh (%) | Active Median (W) | Overall `p95` (W) | Valid Max (W) | Active `PF` Med | Active `VAR` Med | Mains-Matched Rows | Post-Mains Rows | ON Cycles (`>=10s`) | Cycle Median (s) | Cycle `p90` (s) | Matched Energy Full (kWh) | Core `Jun 13–Aug 5` (kWh) | Rows `> Mains+5W` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3** | `fridge` | 20 | 64.23 | 84.9 | 123.9 | 879.3 | 0.838 | +59.5 | 3,145,006 | 2,504 | 1,624 | 567.0 | 4,053.7 | 75.76 | 69.70 | 184 |
| **4** | `air conditioner` (1) | 50 | 64.66 | 1,763.0 | 1,871.2 | 2,060.3 | 0.979 | +328.8 | 280,073 | **226,690** | 87 | 4,960.0 | 8,864.2 | 186.87 | 162.32 | 1,649 |
| **5** | `air conditioner` (2) | 50 | 95.87 | 1,662.0 | 1,865.1 | 5,207.1 | 0.986 | +232.4 | 331,943 | **22,464** | 132 | 2,940.0 | 8,342.3 | 180.37 | 151.04 | **9,885** |
| **6** | `washing machine` | 20 | 97.06 | 208.3 | 241.4 | 574.1 | 0.992 | -26.2 | 17,273 | 0 | 63 | 432.0 | 654.2 | 1.40 | 1.32 | 76 |
| **7** | `laptop computer` | 10 | 89.20 | 34.2 | 68.5 | 113.3 | 0.510 | -48.8 | 1,756,834 | 1,273 | 283 | 4,486.0 | 21,287.2 | 23.02 | 19.93 | 0 |
| **8** | `iron` | 50 | 35.56 | 974.1 | 1,195.6 | 1,289.6 | 1.000 | -18.9 | 5,188 | 0 | 43 | 26.0 | 105.4 | 0.74 | 0.65 | 183 |
| **9** | `kitchen outlets` | 20 | 6.72 | 760.2 | 658.2 | 1,390.6 | 1.000 | -7.5 | 10,806 | 0 | 13 | 29.0 | 237.0 | 0.25 | 0.25 | 94 |
| **10** | `television` | 20 | **100.00** | 73.9 | 76.2 | 79.6 | 0.938 | -27.3 | 300,276 | 0 | 247 | 1,648.0 | 5,006.4 | 8.79 | 8.52 | 0 |
| **11** | `water filter` | 10 | 0.84 | 47.7 | 0.5 | 57.2 | 0.864 | +27.8 | 1,152,267 | 2,790 | 338 | 49.5 | 103.3 | 0.38 | 0.38 | 0 |
| **12** | `water motor` | 50 | 0.47 | 73.0* | 0.0 | 4,095.0 | — | — | 319,930 | 0 | 52 | 81.0 | 420.8 | 0.95 | 0.49 | 62 |

*\*`Ch 12` active readings are bimodal: 2,071 low-power readings in `(10, 100] W` and 722 full-load pump readings in `(500, 900] W` (typical pump runs draw `~600–740 W` for 1–7 minutes), plus 3 corrupted spikes (`32,513`, `32,753`, `32,767 W`).*

### 4.2 Aggregate vs. Individual Energy Attribution

- **Full Mains Span (`May 24 – Aug 5`, `1,356.60 kWh`):** All 10 submeters explain **`478.53 kWh` (`35.27%`)**, leaving `878.07 kWh` (`64.73%`) unmonitored (inflated by the 14 unlabelled days from May 24–Jun 6 before jPlugs were installed).
- **Core Overlap Window (`Jun 13 – Aug 5`, `887.23 kWh` Mains):** Submetered appliances account for **`414.60 kWh` (`46.73%`)**, while **`472.63 kWh` (`53.27%`)** remains **unmonitored residual** (ceiling fans, lights, 3 water geysers, unsubmetered kitchen loads, inverter charging/losses, and jPlug packet-loss intervals).
- **AC Dominance:** `Ch 4` (`162.32 kWh`) and `Ch 5` (`151.04 kWh`) represent **`75.6%`** of all core submetered electricity (`313.36 / 414.60 kWh`), followed by `Ch 3 fridge` (`69.70 kWh`, `16.8%`), `Ch 7 laptop` (`19.93 kWh`, `4.8%`), and `Ch 10 TV` (`8.52 kWh`, `2.1%`). Together, these **5 primary channels account for `99.2%` of core submetered energy**.

![Household core-window energy balance and active-state power distributions](reports/figures/04_appliance_power_distributions_and_energy.png)

### 4.3 Multi-Feature Electrical Signatures & Indian Grid Voltage Quality

- **Active vs. Reactive Signature Separation:** As shown below, appliances separate cleanly in the `(W, VAR)` plane: resistive `Ch 8 iron` sits along `VAR ≈ 0, PF = 1.00`; inductive `Ch 3 fridge` (`PF = 0.838`, `VAR = +59.5`) and `Ch 4–5 ACs` (`PF = 0.98`, `VAR = +232..+329`) occupy the positive-`VAR` quadrant; switched-mode electronics (`Ch 7 laptop`, `PF = 0.510`, `VAR = -48.8`; `Ch 10 TV`, `VAR = -27.3`) occupy the negative-`VAR` region. If downstream smart meters expose reactive power (`VAR`) or apparent power (`VA`), multi-channel input features (`[W, VAR]`) could significantly reduce ambiguity between resistive and inductive loads — though the primary baseline and UK-DALE/REFIT transfer architecture must remain compatible with **active-power-only (`W`)** inputs.
- **Supply Voltage Volatility:** EM6400 Mains `VLN` has median `234.57 V` (`p01 = 189.02 V`, `p99 = 253.88 V`, `max = 266.82 V`) with **`10,827 s` of deep voltage sags `< 180 V`** and **`8,688 s` of swells `> 260 V`**, plus `f` ranging `49.72–50.44 Hz` (`p01–p99`). Because resistive/compressor power scales with supply voltage (`P ∝ V^2` for resistive elements), voltage sags introduce realistic intra-appliance wattage variance in Indian homes.

![Electrical signature plane and Indian residential voltage stability](reports/figures/05_electrical_signatures_pf_var_voltage.png)

### 4.4 Individual Appliance Waveforms, Diurnal Behaviour & Simultaneous Usage

- **Distinct Operating Signatures:**
  - `Ch 3 fridge` exhibits periodic ~20–30 min compressor duty cycles with brief `~700–880 W` startup inrush spikes decaying to `~120–140 W` steady cooling.
  - `Ch 4 & Ch 5 ACs` draw `~1,650–1,900 W` during compressor cooling and step down to `~120–180 W` during blower-only thermostatic pauses (`20:00–03:00 IST` concentration).
  - `Ch 6 washing machine` displays mechanical agitation/spin bursts around `~208–250 W` (peaks to `574 W`), structurally distinct from UK heated washing machines.
  - `Ch 8 iron` toggles sharply between `0 W` and `~980–1,200 W` in `26–105 s` thermostatic pulses.
  - `Ch 12 water motor` runs crisp `~600–740 W` square pulses (`1–7 min`) mostly during morning (`06:00–07:00`) and midday/evening (`12:00–14:00`, `18:00`) municipal water supply windows.
- **Heavy Simultaneous Load Overlap:** During `Jun 13 – Aug 5`, conditional co-occurrence `P(Col ON | Row ON)` confirms frequent concurrent operation: `AC 2` runs during `54.4%` of `AC 1` active minutes (`P(AC 1 | AC 2) = 41.1%`); `Fridge` overlaps with `65%–98%` of all other appliances' active periods; `Laptop` overlaps with `63.1%` of `AC 1` and `64.9%` of `TV` active periods.

![Real operating cycles for six iAWE appliances](reports/figures/06_appliance_operating_cycles.png)

![Diurnal appliance profiles and empirical ON-cycle duration distributions](reports/figures/07_individual_appliance_profiles.png)

![24-hour stacked aggregate decomposition and simultaneous co-occurrence matrix](reports/figures/08_simultaneous_usage_and_decomposition.png)

---

## 5. Data Quality Issues & Dataset Limitations

Our empirical audit uncovered **six concrete data-quality issues** and **five structural limitations** that directly govern Phase 2 preprocessing and Phase 3 experimental claims:

### 5.1 Verified Data-Quality Issues

1. **Literal `"\\N"` NULL Strings in Mains (`1.csv`, `2.csv`):** `20` rows in `1.csv` and `48` rows in `2.csv` contain MySQL NULL exports (`\N`) that cause silent string coercion unless `na_values="\\N"` is specified.
2. **Variable jPlug-to-Mains Timestamp Skew (Severe on `Ch 5`):** Across `331,943` Mains-matched rows in `Ch 5`, **`9,885` rows (`2.98%`) violate energy conservation (`Ch 5 > Mains_total + 5 W`)** with a median excess of `1,131.5 W`. Direct 1-second trace inspection on `2013-07-02 (00:12–00:28 IST)` proves `Ch 5` compressor cycles lag `Mains 2` by `~3.8 minutes`; cross-correlation across `2013-07-24` flips from **`r = -0.214` at lag 0 to `r = +0.541` at `-615 s` (~10.3 min)**, while `2013-08-04` peaks cleanly at `lag = 0 s` (`r = 0.523`). Training an endpoint regression network on unaligned skewed windows would directly corrupt gradient updates.
3. **Dual Gap Semantics in Wall-Switched Appliances (`Ch 4`, `Ch 5`, `Ch 6`, `Ch 8`, `Ch 10`):** Many jPlugs only transmit when powered at the wall switch (`Ch 10 TV` is `> 20 W` in `100.0%` of its logged rows!). Auditing all `70` gaps `> 120 s` in `Ch 4` inside the Mains span shows:
   - **`61` gaps (`87.1%`)** coincide with `Mains_total` dropping by `> 800–1,750 W` -> **genuinely wall-switched OFF (`0 W`)**.
   - **`7` gaps (`10.0%`)** occur while `Ch 4` was `> 500 W` right before the gap and `Mains_total` remained `> 1,500–4,800 W` throughout -> **wireless jPlug dropout while the AC remained ON (must remain `NaN`/masked, NOT zero-filled!)**.
   - Similarly, `Ch 5` exhibits `65` wall-switched-OFF gaps vs. `13` dropout-while-ON gaps and `33` ambiguous/Mains-missing gaps across `111` long gaps.
4. **Channel 12 (`water motor`) Duplicates, Ordering & Saturation Spikes:** `12.csv` has `997` duplicate timestamps, `63` non-monotonic timestamp inversions, and `3` signed-16-bit saturation spikes (`32,513 W`, `32,753 W`, `32,767 W`), alongside `2,071` low-power (`10–100 W`) non-zero readings distinct from the `~600–740 W` pump runs.
5. **Minor Negative Power & Extreme Voltage Glitches:** `Ch 7` (`laptop`) contains `3` negative active-power readings (`min = -48.93 W`); `Ch 4` (`max V = 5,140.97 V`), `Ch 5` (`3,045.79 V`, `max W = 5,207.12 W`), and `Ch 9` (`1,219.29 V`) contain sporadic sensor read glitches.
6. **Non-Overlapping & Post-Mains Channel Spans:** `Ch 4` (`226,690` rows) and `Ch 5` (`22,464` rows) keep logging up to 44 days *after* Mains stops on Aug 5; `Ch 12` stops Jul 5; `Ch 11` does not start until Jul 12 (`Ch 11` and `Ch 12` have **zero temporal overlap**!).

![Data quality diagnostics: Ch5 timestamp skew, lag curves, and Ch4 dual gap semantics](reports/figures/09_data_quality_anomalies_and_clock_drift.png)

### 5.2 Structural Research Limitations

- **Single Household, Single Season:** iAWE covers one upper-middle-class Delhi home in peak summer (May–Aug 2013). Models evaluated solely on chronological splits of iAWE measure **within-home temporal generalization**, NOT cross-household Indian generalization (and cannot test winter geyser/heater regimes).
- **Large Unmonitored Residual (`53.3%` in Core Window):** Over half of aggregate electricity comes from unsubmetered fans, lights, geysers, kitchen devices, and inverter backup charging. Models must explicitly tolerate a large unknown residual (`P_total - sum(P_hat_i)`).
- **Extreme Sparsity on Selected Appliances:** `Ch 6 washing machine` (`6.6 h` across 16 days), `Ch 8 iron` (`2.0 h` across 11 days), and `Ch 9 kitchen outlets` (`3.7 h` across 8 days) have too few cycles to support unbiased chronological train/validation/test splits on iAWE alone.
- **Cross-Dataset Appliance Mismatch for Transfer Learning:** UK-DALE and REFIT lack air conditioners and overhead-tank water motors (two of the most distinctive Indian loads), while UK washing machines use internal heating elements (`~2,000 W`) unlike iAWE's semi-automatic washer (`~208–574 W`). Transfer learning experiments must therefore focus on **physically compatible shared categories** (`fridge`, `television`, `laptop/computer`, plus episodic transfer checks on `iron`/`washing machine`) while training `air conditioner` models from scratch on Indian data (or evaluating transfer of the shared 1D CNN/GRU feature backbone).

---

## 6. Target Appliances, Sampling Interval & Sliding Window Recommendations

### 6.1 Recommended Target Appliances for Initial HYPOTHEX Models

1. **Tier 1 — Core Multi-Target iAWE Benchmark (`5` channels, `99.2%` of core submetered energy):**
   - `fridge` (`Ch 3`): `60` days, `3.15M` matched rows, `1,624` cycles — ideal for both **scratch** and **UK-DALE/REFIT -> iAWE transfer learning**.
   - `air conditioner 1` (`Ch 4`) and `air conditioner 2` (`Ch 5`): `62` & `56` days, `367.2 kWh` combined (`76.7%` of matched submeter energy). *Design note:* Because both units are fixed-speed `~1.7 kW` ACs with overlapping signatures and frequent simultaneous operation (`54.4%` overlap), Phase 3 should evaluate both **individual channels (`AC 1`, `AC 2`)** and a **combined `total_air_conditioning` aggregate target** (`Ch 4 + Ch 5`) to separate load disaggregation accuracy from unit-identity ambiguity.
   - `laptop computer` (`Ch 7`): `60` days, `1.76M` matched rows, `283` cycles — low-power continuous/diurnal test case.
   - `television` (`Ch 10`): `39` days, `300k` active matched rows, `247` cycles — clean `~74 W` transfer-compatible electronics target.
2. **Tier 2 — Masked-Window Indian Supplementary Targets (`2` channels):**
   - `water motor` (`Ch 12`, May 30 – Jul 5) and `water filter` (`Ch 11`, Jul 12 – Aug 5): Evaluated via **per-target loss masking** over their valid active spans only, since they never overlap each other.
3. **Tier 3 — Excluded from Standalone iAWE Splits (`3` channels):**
   - `washing machine` (`Ch 6`), `iron` (`Ch 8`), and `kitchen outlets` (`Ch 9` — mixed/ambiguous circuit) are excluded from standard chronological iAWE train/val/test training due to extreme sparsity (`2.0–6.6 h` total) or mixed semantics (`Ch 9`). `Ch 6` and `Ch 8` can serve strictly as **zero-shot / few-shot episodic transfer probes** from UK-DALE/REFIT.

### 6.2 Recommended Sampling Interval (`Δt`)

- **Primary Unified Sampling Interval: `6 seconds` (`1/6 Hz`).**
  - **Matches UK-DALE (`6 s`) and iAWE `Ch 12` (`6 s`) natively** without up-sampling artifacts.
  - **Absorbs EM6400 Mains polling jitter:** Since `23.0%` of Mains intervals fall in `2–5 s` (`mean = 1.356 s`), a `6 s` aggregation bin naturally captures `4–6` raw EM6400 readings per bin, eliminating irregular-interval energy distortion (`1,356.60 kWh` vs. `1,005.97 kWh`) and reducing high-frequency jPlug packet noise.
  - **Preserves short-cycle Indian appliances:** Even the shortest observed appliance cycles (`iron` median `26 s`, `water filter` `49.5 s`, `water motor` `81 s`) span `4–14` samples at `6 s`, whereas `60 s` (1-minute) sampling would alias them to `0–1` sample.
  - **Computational efficiency:** Reduces sequence length `6×` relative to `1 s`, accelerating 1D CNN + GRU + Attention training and lowering streaming inference latency.
- **Secondary Transfer-Ablation Interval: `8 seconds` (`1/8 Hz`)** when pretraining on **REFIT** (`8 s` native) to avoid interpolation artifacts on REFIT.

### 6.3 Recommended Sliding Window Sizes (`L`)

Supported directly by our empirical ON-cycle duration distributions (`Figure 07`):

| Formulation | Sampling `Δt` | Window Length `L` | Physical Receptive Field | Empirical Justification |
| --- | ---: | ---: | ---: | --- |
| **Causal Endpoint S2Pe (Proposed CNN–GRU–Attention)** | **6 s** | **512 samples** | **51.2 minutes** | Fully spans `washing machine` (p90 `10.9 min`), `water motor` (p90 `7.0 min`), `fridge` (median `9.5 min`; full ON+OFF cycle `~25–35 min`), `TV` (median `27.5 min`), and `AC 2` (median `49.0 min`) with zero future look-ahead delay (`power-of-2` length aligns cleanly with strided/pooled 1D CNN layers). |
| **Midpoint S2P Baseline (Paper 1 Reproduction)** | **6 s** | **599 samples** | **59.9 minutes** | Exact match to Zhang et al. (2018) Paper 1 architecture (`599` samples -> midpoint index `299`; `29.9 min` look-ahead latency), enabling controlled Paper 1 vs. S2Pe comparisons on matched sampling. |
| **REFIT Transfer Ablation Variant** | **8 s** | **450 samples** | **60.0 minutes** | Preserves the exact same `60-minute` physical context window when transferring from REFIT (`8 s` native grid) to iAWE resampled to `8 s`. |

---

## 7. Proposed Preprocessing Strategy (For Phase 2 Review)

Before implementing `src/preprocessing/`, we recommend the following deterministic, leakage-free pipeline:

1. **Deterministic Ingestion & Cleaning:**
   - Parse all CSVs in chunks (`na_values="\\N"`), deduplicate timestamps (keeping first valid reading), and sort chronologically (fixing `Ch 12`'s `997` duplicates and `63` inversions).
   - Mask hardware corruption as `NaN`: `W < 0` (`Ch 7` `3` rows) and `W > 10,000 W` (`Ch 12` `3` spikes `32,513–32,767 W`), plus channel-specific ceiling sanity caps (`Ch 5 > 3,500 W` single-sample glitches).
2. **Mains Alignment & Outage Masking:**
   - Inner-join `1.csv` and `2.csv` on Unix UTC timestamps; compute `P_total(t) = W_1(t) + W_2(t)` **only** where both meters have valid readings.
   - Resample onto a regular **`6 s` UTC grid** (bin mean of valid readings). Any `6 s` bin with `0` valid Mains readings (or inside gaps `> 60 s`) stays **`NaN`** (never zero-filled!). Only contiguous valid Mains segments `>= L` samples generate sliding windows.
3. **Submeter Alignment, Clock-Skew QC & Gap Classification:**
   - Truncate all submeter records strictly to the Mains end boundary (`2013-08-05 21:03:16 IST`).
   - **Energy-consistency & clock-skew filter:** Compute per-session / daily cross-correlation lag between high-power submeters (`Ch 4`, `Ch 5`) and `P_total`. Flag days/sessions with severe drift (`|lag| > 18 s`, e.g., `Ch 5` on `Jul 2`, `Jul 16`, `Jul 24`) or `submeter > P_total + 150 W` tolerance: either apply verified session-level lag correction (validated against held-out transition edges) or **mask out physically inconsistent timestamps** from the target loss mask (`target_mask = 0`) so impossible labels never corrupt model weights.
   - **Dual gap handling for wall-switched jPlugs (`Ch 4`, `Ch 5`, `Ch 10`):**
     - Gaps `<= 120 s`: keep `NaN` (`target_mask = 0`) — likely wireless packet drops.
     - Gaps `> 120 s` where Mains IS valid: label as **`0 W` (`target_mask = 1`) only if** pre-gap appliance draw was low (`< 100 W`) OR Mains dropped by `>= 50%` of the appliance's rated power (verified wall-switch OFF); otherwise keep **`NaN` (`target_mask = 0`)** when Mains stays elevated (wireless dropout while ON, e.g., the `7` Ch 4 and `13` Ch 5 dropout-while-ON events!).
   - Continuous-logging submeters (`Ch 3 fridge`, `Ch 7 laptop`, `Ch 11 water filter`, `Ch 12 water motor`): treat all missing intervals `> 30 s` as `NaN` (`target_mask = 0`), never zero-filling outages.
4. **Leakage-Free Chronological Splitting (Core Period `Jun 13 – Aug 5, 2013` = 54 Days):**
   - Split chronologically **before** window generation, inserting a **`>= 1 hour` (`>= L`) purge buffer** between splits so no sliding window overlaps across boundaries:
     - **Train:** `2013-06-13` to `2013-07-18` (~36 days, ~67%)
     - **Validation:** `2013-07-19` to `2013-07-26` (~8 days, ~15%)
     - **Test (Held-Out Evaluation):** `2013-07-27` to `2013-08-05` (~10 days, ~18%)
   - Verify every Tier-1 appliance (`Ch 3, 4, 5, 7, 10`) has active cycles across all three splits before finalizing split boundaries.
5. **Train-Only Scaling & Masked Multi-Target Loss:**
   - Fit input standardization (`(P_total - mu_train) / sigma_train` or robust scaling) and per-appliance target normalization **strictly on the training split**.
   - During multi-target training, apply a binary `target_mask[t, k]` so missing/skewed target timestamps for appliance `k` contribute zero loss while valid targets on the same timestamp still train normally.

---

## 8. Reproducibility Checklist & Generated Artifacts

- **Download & Integrity Script:** `python scripts/download_datasets.py --dataset iawe` (manifest + SHA-256 recorded in `data/raw/iawe/manifest.json`, gitignored).
- **Chunked EDA Pipeline:** `python scripts/run_eda_iawe.py` (single-pass chunked ingestion, per-channel checkpoints in `data/processed/eda_cache/`, git-tracked outputs in `reports/iawe_channel_audit.csv` and `reports/iawe_eda_summary.json`).
- **Executed Notebook:** `notebooks/01_eda_iawe.ipynb` (runs in ~47 s from cached checkpoints and generates all 9 figures in `reports/figures/`).
- **Unit Tests:** `pytest tests/ -v` (`6/6` tests covering download verification, tar path-traversal security, cycle duration detection, MySQL `\N` null handling, duplicate handling, and checkpoint caching).
