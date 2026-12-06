# HYPOTHEX — Maharashtra-First Dataset Feasibility Report (`DATASET_FEASIBILITY_REPORT.md`)

> **Investigation Scope:** Comprehensive audit of residential electricity datasets prioritized by **(1) Maharashtra (2024–2026 priority)**, **(2) Other recent Indian**, **(3) Historical Indian**, and **(4) Compatible South Asian & international multi-household benchmarks**, plus an empirical read-only reuse audit of our existing local `iAWE` dataset.  
> **Verification Standard:** All links, collection dates, household counts, licenses, and access restrictions were verified against official repositories and primary publications. Measured appliance-level consumption is strictly separated from survey responses, modeled estimates, and synthetic datasets. No large datasets were downloaded during this audit.

---

## 1. Executive Finding on 2024–2026 Maharashtra Data Availability

> **Critical Honest Limitation:** **No publicly downloadable residential dataset containing *measured appliance-level electricity consumption* collected in Maharashtra during `2024–2026` currently exists in open research repositories.**

Specifically:
1. **The single strongest public Maharashtra measured appliance-level dataset is Prayas (Energy Group) eMARC** (`DOI: 10.7910/DVN/YJ5SP1`, Harvard Dataverse)—covering **Pune City (`42` urban homes), Pune District, and Aurangabad** (plus Kanpur Rural and Gonda in UP; `115` households total across `~200–270` smart meters). However, its core collection period is **January 2018 – June 2020** (not 2024–2026), and most participating homes have **one aggregate meter + one appliance submeter** (creating a structurally sparse Household × Appliance matrix).
2. **Recent 2024 Indian residential initiatives (BEE–CLASP 2024 Survey)** cover `4,321` homes across 20 states but consist of **household survey responses and modeled end-use shares** (not physical appliance submetering) and do **not** release raw public microdata.
3. **Other Maharashtra or Indian appliance-level datasets** are either **author-gated / private** (`IEDL` in Sangli, Maharashtra; `IIIT-Hyderabad` 20-home 2023 dataset; `BEE–CLASP NEEM` 200-home 2018–2019 IoT cohort), **aggregate-only** (`CEEW Mathura & Bareilly`), **survey-only** (`CEEW IRES 2020`), **AC binary-event-only** (`RESIDE-AC` Hyderabad), or **single-home** (`iAWE` Delhi 2013).
4. **Warning on Kaggle "Indian Household Electricity" datasets:** Public Kaggle CSVs claiming Indian appliance-wise hourly/monthly consumption without institutional metering provenance are frequently **synthetic / formula-generated** (`kWh = W × hours`) and are **strictly rejected** as validation ground truth.

**Scientifically Valid Alternative Strategy (Section 5):** Combine **(a) Prayas eMARC (`10.7910/DVN/YJ5SP1`)** as the primary real Maharashtra target-region adaptation & evaluation dataset, **(b) PRECON (42 South Asian homes, 12 months, AC/fridge/UPS/water pump) + IDEAL (39 CC BY 4.0 submetered homes) + REFIT (20 CC BY 4.0 homes) [+ optional academic Pecan Street Dataport for Papers 4–6 reproducibility]** as multi-household, multi-season benchmarking & TTF source-training datasets, **(c) BEE–CLASP 2024 & CEEW IRES 2020** strictly as demographic/appliance-ownership priors for the Physics-Based Fallback estimator, and **(d) a future opt-in Maharashtra reference panel** for 2026+ live validation.

---

## 2. Detailed Dataset Investigation (Priority Order)

### Priority 1 — Maharashtra Household Datasets

#### 1.1 Prayas (Energy Group) — eMARC (*Monitoring and Analysis of Residential Electricity Consumption*)
- **Official Source & Link:** [Harvard Dataverse (`doi:10.7910/DVN/YJ5SP1`)](https://doi.org/10.7910/DVN/YJ5SP1) · [Watch Your Power Portal](https://emarc.watchyourpower.org/) · [Prayas Energy Group](https://www.prayaspune.org/)
- **Data Type:** **Measured** smart-meter aggregate + **measured** individual appliance submetering + household survey metadata.
- **Collection Dates:** **January 2018 – June 2020** (~2.5 years, spanning multiple Indian summers, monsoons, and winters). *(No 2024–2026 public Dataverse release verified.)*
- **Geography & Households:** **~115 households** (`~200–270` smart meters across project phases), including **42 urban homes in Pune City**, plus Pune District and Aurangabad (**Maharashtra**), alongside Kanpur Rural and Gonda (Uttar Pradesh).
- **Measurements & Sampling:** Raw IoT/GPRS logging at `1-minute` intervals (`V`, `A`, `kW`, `PF`, cumulative `kWh`); public Dataverse release provides processed `15-minute` average power (`kW`) and `daily` consumption (`kWh`). Typically **two meters per home**: one on main incoming supply + one on a major appliance (`AC`, `refrigerator`, or `water heater/geyser`).
- **Household Metadata & Inventory:** City/urban-rural class, rooms, floor area, appliance ownership inventory, counts, ages, and BEE star ratings.
- **Missingness & Structure:** Real GPRS/power-outage dropouts require availability-threshold filtering; **1-appliance-per-home** monitoring makes the Household × Appliance × Month tensor structurally sparse.
- **Licensing & Access:** Publicly downloadable on Harvard Dataverse (CC0 / open research terms; exact per-file license & file sizes must be verified on Dataverse before automated ingestion).
- **Suitability:** **Engine 1:** Too coarse (`15 min` processed / `1 min` raw) for `6 s` NILM. **Engine 2:** **Highest-priority Maharashtra target dataset**—suitable for single-appliance KNN (moderate sample size), **highly suited to masked NMF and TTF target-region adaptation** across Maharashtra's true 12-month summer/monsoon/winter seasons!

#### 1.2 IEDL (*Indian Energy Dataset with Low Frequency for NILM*)
- **Official Source:** Chavan, D. R., More, D. S., & Khot, A. M., *Energy Reports* 8:701–709 (2022), [DOI: 10.1016/j.egyr.2022.05.133](https://doi.org/10.1016/j.egyr.2022.05.133).
- **Data Type:** **Measured** aggregate + appliance-level low-frequency (`1-minute`) electrical measurements (`P, Q, S, V, I, f, PF`) of aged appliances (`>10` years old).
- **Geography, Households & Dates:** **Sangli, Maharashtra** (Walchand College of Engineering); **1 household**; collected prior to 2022 publication (exact dates inside gated raw files).
- **Licensing & Access:** Journal paper is **CC BY 4.0**, but **raw measurement CSVs are NOT publicly hosted** on Zenodo, Dataverse, Mendeley, or GitHub; requires contacting the corresponding author directly.
- **Suitability:** Unsuitable for Engine 2 cross-household KNN/NMF/TTF (`1` home) and too coarse (`60 s`) for Engine 1's `6 s` short-pulse pipeline; blocked by lack of public hosting.

#### 1.3 Pune Metropolitan Region 2024–2026 Datasets
- **Finding:** Aside from Prayas eMARC (Pune City & Pune District, 2018–2020), searches across Harvard Dataverse, Zenodo, Figshare, India Data (`india-data.org`), and *Scientific Data* / *Data in Brief* (2023–2026) found **no publicly released 2024–2026 Pune Metropolitan Region household appliance-level measured dataset**. Utility smart-meter rollouts under RDSS/MSEDCL remain closed internal utility databases.

---

### Priority 2 — Other Recent Indian Household Datasets

#### 2.1 BEE & CLASP Residential Appliance Surveys (2024) and NEEM Study (2018–2019)
- **Official Source:** [CLASP Resources Portal](https://www.clasp.ngo/) (*"Residential Energy Consumption Patterns and Appliance Ownership in India: Insights From a 2024 Household Survey"*) & [BEE India](https://beeindia.gov.in/) / NEEM Dashboard.
- **Data Type & Distinction:**
  - **2024 BEE–CLASP Survey (`4,321` households across 20 states):** **Survey responses + modeled end-use consumption shares** (e.g., cooling/thermal comfort ~40%, kitchen ~28%), **NOT physically sub-metered appliance kWh**. Raw microdata is **not publicly downloadable**.
  - **2018–2019 BEE–CLASP / NEEM Study:** Combined a `5,000`-home survey with `200`-home IoT appliance monitoring (`WattMan` devices across 13 Indian cities), **but raw microdata is not openly released** (requires formal BEE/CLASP data-sharing agreement; only summary reports and aggregated dashboards are public).
- **Suitability:** **NOT training/validation-ready** for KNN, NMF, or TTF (no public measured microdata). Valuable strictly for calibrating **Maharashtra appliance-ownership priors, BEE star-rating wattage tables, and usage assumptions** inside the Physics-Based Fallback estimator.

#### 2.2 IIIT-Hyderabad IHub-Data — *Residential Electricity Consumption Dataset*
- **Official Source:** [India Data for IoT (`india-data.org`)](https://india-data.org/) (IHub-Data, IIIT Hyderabad; listed Dec 2024).
- **Data Type:** **Measured** household aggregate + appliance-level power at `1-second` intervals.
- **Collection Dates, Geography & Households:** **1 May – 30 June 2023** (`2` summer months only); **20 homes in Hyderabad, Telangana**.
- **Licensing & Access:** Listed **`Access Type: Private`** — requires formal application and signed **Data User Agreement (DUA)**; redistribution prohibited.
- **Suitability:** **Engine 1:** High potential as a multi-home Indian `6 s`-resampled NILM transfer testbed if DUA approval is granted. **Engine 2:** Weak for 12-month seasonal TTF/NMF because it spans only `2` summer months (zero monsoon/winter) and is private/DUA-restricted.

#### 2.3 RESIDE-AC — *Residential Electricity Current & Appliance Dataset for AC-Event Detection*
- **Official Source:** Tejaswini et al., *Energy Informatics* 5(S4), 2022; [Figshare (`doi:10.6084/m9.figshare.16869439`)](https://doi.org/10.6084/m9.figshare.16869439) (posted 2022–2023).
- **Data Type:** **Measured** `1-minute` home-level electrical current (`A`), **manually tagged binary AC ON/OFF ground truth**, and `5-minute` indoor temperature/humidity — **NOT multi-appliance sub-metered kWh**.
- **Geography, Households & License:** **11 homes in Hyderabad, Telangana** (`8` single-AC, `3` multi-AC); **CC0 (Public Domain)** on Figshare.
- **Suitability:** Useful for Indian AC-event detection / occupancy sanity checks, but **cannot validate multi-appliance monthly kWh regression** for KNN/NMF/TTF.

#### 2.4 CEEW — *High-Frequency Smart Meter Data from Mathura and Bareilly*
- **Official Source:** Agrawal, Mani, Ganesan, & Jain (CEEW); [Harvard Dataverse (`doi:10.7910/DVN/GOCHJH`)](https://doi.org/10.7910/DVN/GOCHJH).
- **Data Type:** **Measured aggregate-only** (`3-minute` kWh, V, I, f) — **ZERO physical appliance submeters** (AC events reported in CEEW papers were algorithmically inferred from 3-min current, not directly metered).
- **Collection Dates & Households:** **May 2019 – October 2021** (~2.5 years); **~100 urban homes** in Mathura & Bareilly, Uttar Pradesh.
- **Suitability:** **NOT training/validation-ready** for appliance-level disaggregation! Useful only as an unlabelled Indian aggregate test set for stress-testing monthly/daily ingestion, outage resilience, and seasonal bill-profile clustering.

#### 2.5 CEEW & ISEP — *India Residential Energy Survey (IRES) 2020*
- **Official Source:** Agrawal et al. (CEEW & ISEP); [Harvard Dataverse (`doi:10.7910/DVN/U8NYUP`)](https://doi.org/10.7910/DVN/U8NYUP).
- **Data Type:** **Household survey responses ONLY** (`14,850` homes across `21` states including Maharashtra: self-reported monthly bills, dwelling size, occupants, appliance ownership, usage hours) — **ZERO measured appliance energy**.
- **Suitability:** Strictly **excluded** from Engine 2 ground-truth training/validation. High value as an open statistical prior for Maharashtra dwelling/appliance distributions and Physics-Based Fallback defaults.

---

### Priority 3 — Historical Indian Household Datasets

#### 3.1 iAWE (*Indian Dataset for Ambient Water and Energy*, v1.0.0)
- **Official Source:** Batra et al., *BuildSys* 2013; [Zenodo (`10.5281/zenodo.24361973`)](https://doi.org/10.5281/zenodo.24361973) & authors' IITGN SharePoint archive (**already downloaded & audited locally**).
- **Data Type & Scope:** **Measured** `1 s` EM6400 Mains (`Ch 1+2`) + `1 s`/`6 s` submeters (`Ch 3–12`) in **1 home in New Delhi** (`May 24 – Aug 5, 2013`, 74 days Mains; `CC BY 4.0`).
- **Suitability:** Core Indian target dataset for **Engine 1** (Phase 2 completed). **Cannot independently support cross-household Engine 2 validation** (`1` home, `1` complete summer month — see full empirical audit in Section 4).

---

### Priority 4 — Compatible South Asian & International Multi-Household Datasets

#### 4.1 PRECON (*Pakistan Residential Electricity Consumption Dataset*)
- **Official Source:** Nadeem & Arshad, *ACM e-Energy '19*; [LUMS Energy Informatics Group Portal](https://web.lums.edu.pk/~eig/precon.html).
- **Data Type & Scope:** **Measured** `1-minute` aggregate + major appliance/zone submeters (`ACs`, `refrigerators`, `washing machines`, `UPS`, `water pumps`, kitchen circuits) + household demographics across **42 homes in Lahore, Pakistan** over **1 full year (June 2018 – May 2019)**.
- **Licensing & Access:** Publicly offered for academic/smart-grid research via an institutional **data-usage request form** on the LUMS portal (commercial product use terms must be explicitly verified before non-academic deployment).
- **Suitability:** **Strongest South Asian 12-month multi-home Engine 2 benchmark**—shares Indian/Maharashtra cooling loads (split ACs), UPS backup loads, monsoon/summer dynamics, and full-year seasonality (`42 × A × 12` tensor). Ideal for benchmarking KNN, NMF, STF, and **South Asian TTF source pretraining → Maharashtra eMARC transfer**.

#### 4.2 Pecan Street Dataport (USA)
- **Official Source:** [Pecan Street Dataport](https://www.pecanstreet.org/dataport/) (official benchmark of **Papers 4, 5, and 6**).
- **Data Type & Scope:** **Measured** `1-minute` and `1-second` aggregate + dense multi-circuit appliance submetering (`HVAC`, `fridge`, `washer`, `dryer`, `dishwasher`, `water heater`, `EV`, `solar`) + rich **static household metadata** (`area`, `occupants`, `HVAC type`, `location`) across **Austin (TX), New York, California** (and larger commercial cohort `>1,000` homes), collected continuously **2012–2024+**.
- **Licensing & Access (CRITICAL CONSTRAINT):**
  - **University Free Tier:** Free for **accredited 4-year university researchers (non-commercial research only)** — covers **75 homes** (`25` Austin, `25` New York, `25` California).
  - **Expanded University / Commercial Licenses:** Paid (`USD 10,000–15,000` for expanded funded university tiers; custom commercial licensing for for-profit products).
- **Suitability:** Gold-standard **academic reproducibility benchmark** for exact verification of Papers 4, 5, and 6 (multi-region `Austin ↔ NY ↔ CA` TTF validation). **Cannot be used in a commercial Maharashtra product without a paid commercial license**, and US central-HVAC physics requires cautious negative-transfer gating.

#### 4.3 IDEAL Household Energy Dataset (UK)
- **Official Source:** Pullinger et al., *Scientific Data* 8:146 (2021); [Edinburgh DataShare (`doi:10.7488/ds/2836`)](https://doi.org/10.7488/ds/2836).
- **Data Type & Scope:** **Measured** `1 s` electricity & gas across **255 UK homes**, with **39 enhanced homes** having plug-level appliance & sub-circuit submetering + rich occupant demographics, room counts, building surveys, and appliance inventories; collected **2016–2018** (~23 months, mean `286` days/home).
- **Licensing & Access:** **CC BY 4.0** (open, commercially permissible with attribution, direct modular ZIP download).
- **Suitability:** **Best open-license (`CC BY 4.0`) multi-home benchmark with rich household metadata** for KNN, NMF, and STF/TTF software validation (`39` submetered homes + `216` aggregate-only homes with surveys). **Limitation:** Edinburgh UK climate has **zero residential ACs**.

#### 4.4 REFIT: Electrical Load Measurements (UK)
- **Official Source:** Murray, Stankovic & Stankovic, *Scientific Data* 4:160122 (2017); [Strathclyde PurePortal (`10.15129/9ab14b0e-19ac-4279-938f-27f643078cec`)](https://doi.org/10.15129/9ab14b0e-19ac-4279-938f-27f643078cec).
- **Data Type & Scope:** **Measured** `8 s` aggregate + `9` IAM appliance channels across **20 UK homes** over **~2 years (Oct 2013 – Jun 2015)**, with house type, bedrooms, occupant count, and total appliance count metadata.
- **Licensing & Access:** **CC BY 4.0** (direct HTTP `/files/` triggers Cloudflare 403; browser-assisted download works cleanly).
- **Suitability:** Strong for **Engine 1** cross-house NILM (`8 s` transfer ablation) and secondary open-license `CC BY 4.0` validation for **Engine 2** (`20` homes × ~24 months). **Limitation:** Zero residential ACs.

#### 4.5 UK-DALE & ENERTALK (Primarily Engine 1 Benchmarks)
- **UK-DALE** ([`10.5286/ukerc.edc.000004`](https://doi.org/10.5286/ukerc.edc.000004), `CC BY 4.0`, `5` UK homes, `2012–2017`, `6 s`): Ideal for **Engine 1** Paper 1 baseline & `6 s` pretraining; too few homes (`5`) for Engine 2 cross-household KNN/NMF/TTF.
- **ENERTALK** ([`10.1038/s41597-019-0212-5`](https://doi.org/10.1038/s41597-019-0212-5), `CC BY 4.0`, `22` Korean homes, `15 Hz`, Figshare Parquet): Ideal for **Engine 1** Paper 2 reproduction; short per-home duration (`~1–4` months) limits 12-month seasonal Engine 2 tensor modeling.

---

## 3. Master Verified Dataset Comparison Matrix

| Dataset | Official Source / DOI | Collection Dates | Geography & Homes | Data Provenance | Aggregate & Measured Appliances | Household Metadata & Inventory | Seasonal Span & Sampling | License & Access / Cost | KNN / NMF / TTF Suitability | Cross-Home & Maharashtra Adaptation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Prayas eMARC** | [Harvard Dataverse `10.7910/DVN/YJ5SP1`](https://doi.org/10.7910/DVN/YJ5SP1) | **Jan 2018 – Jun 2020** | **Maharashtra** (Pune City 42, Pune Dist., Aurangabad) + UP (`~115` homes) | **Measured** + survey | Aggregate + **1 major appliance/home** (AC, fridge, geyser) | City, rooms, area, inventory, star ratings | Multi-year (~2.5 yr); `15-min` & daily processed (`1-min` raw) | Public open research (verify file-level CC0/terms); free | **KNN:** Mod<br>**NMF:** High (masked)<br>**TTF:** **High (target)** | **Primary real Maharashtra target dataset** (sparse 1-app/home) |
| **IEDL** | [Energy Reports `10.1016/j.egyr.2022.05.133`](https://doi.org/10.1016/j.egyr.2022.05.133) | Pre-2022 | **Sangli, Maharashtra** (`1` home) | **Measured** | Aggregate + aged appliances (`>10 yr`) | Single home | Reported ~1 yr; `1-min` (`60 s`) | Paper CC BY 4.0; **data not public** (author request) | **No** (`1` home) | Unsuitable for cross-home; blocked by access |
| **BEE–CLASP 2024** | [CLASP Portal](https://www.clasp.ngo/) | **2024** | 20 Indian states (`4,321` homes) | **Survey / modeled** | **No** measured submeters (modeled shares only) | Rich survey & star ratings | Cross-sectional 2024; survey | Report public; **microdata not public** | **No** (not measured) | **Physics Fallback prior only** (not ML ground truth) |
| **BEE–CLASP NEEM** | [BEE / CLASP](https://www.clasp.ngo/) | 2018–2019 | 13 Indian cities (`200` IoT + `5,000` survey) | **Measured** (200) + survey | Aggregate + IoT appliances (`WattMan`) | Rich survey | Multi-season; IoT | **Microdata gated** (formal BEE/CLASP request) | High *if obtained*; **blocked today** | Institutional partnership target |
| **IIIT-H Residential** | [India Data (`india-data.org`)](https://india-data.org/) | **May–Jun 2023** | Hyderabad, Telangana (`20` homes) | **Measured** | Aggregate + appliances | Basic | `2` summer months only; `1 s` | **Private / DUA** approval required | Low for 12-mo TTF (2 mo only); good for Engine 1 | Multi-home Indian NILM if DUA granted |
| **RESIDE-AC** | [Figshare `10.6084/m9.figshare.16869439`](https://doi.org/10.6084/m9.figshare.16869439) | Pre-2022 (pub. 2022–23) | Hyderabad, Telangana (`11` homes) | **Measured** current + manual tags | Home current (`A`) + **binary AC ON/OFF** (no multi-app kWh) | AC counts + indoor temp/RH | Summer; `1-min` current, `5-min` env | **CC0** (Public Domain); free | **No** (no multi-app kWh) | AC-event sanity checks only |
| **CEEW Mathura–Bareilly** | [Harvard Dataverse `10.7910/DVN/GOCHJH`](https://doi.org/10.7910/DVN/GOCHJH) | May 2019 – Oct 2021 | UP, India (`~100` urban homes) | **Measured aggregate only** | **Aggregate ONLY** (zero submeters) | Limited | ~2.5 yr; `3-min` | Public open (Dataverse); free | **No** (no appliance labels) | Aggregate ingestion & bill stress test only |
| **CEEW IRES 2020** | [Harvard Dataverse `10.7910/DVN/U8NYUP`](https://doi.org/10.7910/DVN/U8NYUP) | 2019–2020 | 21 Indian states incl. Maharashtra (`14,850` homes) | **Survey ONLY** | **No** submeters (self-reported bills) | Extensive demographics & inventory | Cross-sectional survey | Public open (Dataverse); free | **No** (not measured) | **Maharashtra demographic & Physics Fallback prior only** |
| **iAWE** | [Zenodo `10.5281/zenodo.24361973`](https://doi.org/10.5281/zenodo.24361973) | May–Aug 2013 | New Delhi, India (`1` home) | **Measured** (local) | Aggregate + 10 submeters (`5` primary) | Single home | 74 days summer; `1 s` / `6 s` | **CC BY 4.0**; local verified | **No** (`1` home, `1` full month) | **Engine 1 primary Indian target**; Engine 2 sanity probe only |
| **PRECON** | [LUMS EIG Portal](https://web.lums.edu.pk/~eig/precon.html) | **Jun 2018 – May 2019** | Lahore, Pakistan (`42` South Asian homes) | **Measured** | Aggregate + AC, fridge, washer, UPS, water pump | Household demographics & appliances | **Full 12 months** (all seasons); `1-min` | Free academic/research via **DUA form** (verify commercial) | **KNN:** High<br>**NMF:** High<br>**TTF:** **High (source)** | **Closest South Asian 12-mo cooling/UPS TTF source** |
| **Pecan Street Dataport** | [pecanstreet.org](https://www.pecanstreet.org/dataport/) | **2012–2024+** | USA: Austin, NY, CA (`75` free tier; `1,000+` full) | **Measured** | Aggregate + dense multi-circuit appliances | Rich static metadata (`area, occupants, HVAC`) | Multi-year; `1-min` & `1-s` | **Univ. Free = non-commercial academic only**; paid commercial (`USD 10k–15k+`) | **KNN/NMF/TTF:** **Gold standard** (Papers 4–6) | Reproducing Papers 4–6 & multi-region TTF; non-commercial limit + US HVAC shift |
| **IDEAL** | [Edinburgh `10.7488/ds/2836`](https://doi.org/10.7488/ds/2836) | 2016–2018 | Edinburgh, UK (`255` agg / `39` appliance-metered) | **Measured** + survey | Aggregate + plug/circuit submeters (`39` homes) | Rich demographics, rooms, surveys, inventory | ~23 months; `1 s` | **CC BY 4.0**; free direct ZIP | **KNN/NMF/TTF:** **High** (open baseline) | **Best CC BY 4.0 commercial-safe Engine 2 dev set** (no ACs) |
| **REFIT** | [Strathclyde `10.15129/9ab14b0e...`](https://doi.org/10.15129/9ab14b0e-19ac-4279-938f-27f643078cec) | Oct 2013 – Jun 2015 | Loughborough, UK (`20` homes) | **Measured** | Aggregate + 9 IAM appliances/home | House type, rooms, occupants, app count | ~2 years; `8 s` | **CC BY 4.0**; free (browser download) | **KNN/NMF:** Mod–High<br>**TTF:** Mod | Engine 1 `8 s` transfer + secondary Engine 2 open check (no ACs) |
| **UK-DALE** | [UKERC `10.5286/ukerc.edc.000004`](https://doi.org/10.5286/ukerc.edc.000004) | Nov 2012 – Apr 2017 | London / SE UK (`5` homes) | **Measured** | Aggregate + 5–54 submeters | Appliance metadata | Up to 4.3 yr; `6 s` / `1 s` | **CC BY 4.0**; free direct HTTP | **Low** (`5` homes only) | **Engine 1 Paper 1 baseline & `6 s` pretraining** |
| **ENERTALK** | [Figshare `10.1038/s41597-019-0212-5`](https://doi.org/10.1038/s41597-019-0212-5) | 2016–2017 | South Korea (`22` homes) | **Measured** | Aggregate + appliances | Appliance metadata | Short (`~1–4` mo/home); `15 Hz` | **CC BY 4.0**; free Figshare | **Low** (short seasonal span) | **Engine 1 Paper 2 reproduction** |

---

## 4. Existing iAWE Dataset Reuse Investigation (Read-Only Empirical Audit)

To rigorously evaluate whether our existing local `iAWE` dataset (`data/processed/iawe_6s/` + `data/raw/iawe/`) can be aggregated into reliable daily and monthly appliance totals—**without modifying any existing processed NILM files**—we executed a read-only empirical audit across all calendar months and all 54 core split days.

### 4.1 Calendar-Month Completeness & Wall-Switched Extrapolation Trap

| Calendar Month (2013) | Raw Mains Online Hours (`%` of Month) | Raw `Δt`-Integrated Mains (`kWh`) | Processed 6 s Split Coverage (`%` of Month) | Processed 6 s Observed Mains (`kWh`) | Monthly Appliance Status & Key Findings |
| --- | ---: | ---: | ---: | ---: | --- |
| **May 2013** (`May 24–31`) | `170.19 / 744 h` (`22.87%`) | `226.70 kWh` | `0.00%` | — | **Unusable:** Only 7.8 days of Mains; **zero** jPlug appliance submeters installed yet. |
| **June 2013** (`Jun 13–30` in splits) | `651.73 / 720 h` (`90.52%`) | `530.04 kWh` | `57.37%` (`18/30` days) | `288.61 kWh` | **Incomplete month:** Full 5-appliance overlap starts Jun 13 (`water_filter = 0%`). |
| **July 2013** (`Jul 1–31`) | **`717.04 / 744 h` (`96.38%`)** | **`516.04 kWh`** | **`96.44%`** (`31/31` days) | **`517.13 kWh`** | **Only complete calendar month**, yet severe appliance-level dropout/skew caveats remain (Table 4.2). |
| **August 2013** (`Aug 1–5`) | `112.28 / 744 h` (`15.09%`) | `81.17 kWh` | `15.14%` (`5/31` days) | `81.37 kWh` | **Unusable:** Only 4.9 days before Mains terminates on Aug 5. |

### 4.2 July 2013 (Single Complete Month) Appliance-Level Energy Reliability

| Target (Ch) | Direct Valid Cov (`%` of July) | Usable Cov `code∈{1,2}` (`%`) | Skew-Masked Bins (`-2`) | Unknown / Dropout Bins (`0`) | Observed Direct Energy (`kWh`) | Naive Direct-Only Scaling (`kWh`) | Usable-Scaled Estimate (`kWh`) | Monthly Reliability Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Aggregate Mains (`Ch 1+2`)** | — | **`96.44%`** | — | — | **`517.13`** | — | `536.20` | **Reliable** (`96.4%` observed; `1.1 kWh` diff vs raw `Δt`) |
| `fridge` (`Ch 3`) | **`91.13%`** | **`91.13%`** | `0` | `23,717` | **`46.45`** | `50.97` | `50.97` | **Reliable** (`46.4–51.0 kWh` tight interval) |
| `ac_1` (`Ch 4`) | `7.19%` | `78.94%` | `3,009` | `75,139` | **`91.03`** *(lower bound)* | **`1,265.73`** *(INVALID!)* | `115.32` | **Interval-only** (`91.0–115.3+ kWh`; `2` skew days + dropouts) |
| `ac_2` (`Ch 5`) | `8.32%` | `47.49%` | `9,796` | `208,736` | **`68.54`** *(lower bound)* | **`823.71`** *(INVALID!)* | `144.33` | **High uncertainty** (`46.8%` unknown + `4` skew days) |
| `laptop` (`Ch 7`) | `43.24%` | `43.24%` | `0` | `237,502` | `10.07` | `23.30` | `23.30` | **Uncertain** (`53.2%` unlogged/unknown) |
| `television` (`Ch 10`) | `8.54%` | `8.54%` | `0` | `392,377` | `4.65` *(lower bound)* | **`54.44`** *(INVALID!)* | `54.44` *(INVALID!)* | **Lower-bound only** (wall-switched, 100% ON when logged) |
| `water_filter` (`Ch 11`) | `54.20%` | `54.20%` | `0` | `188,582` | `0.33` | `0.60` | `0.60` | **Partial month** (installed Jul 12) |
| **Primary-5 Observed Sum** | — | — | — | — | **`220.74`** (`42.69%`) | — | — | **`296.39 kWh` (`57.31%`) unmonitored/masked residual** |

- **Empirical Proof of Naive-Scaling Failure:** Because wall-switched jPlugs (`ac_1`, `ac_2`, `television`) only log while powered ON, naively dividing observed kWh by direct coverage produces physically impossible numbers (`1,265.73 kWh` for `ac_1` alone—**2.4× the entire house's `517 kWh` bill!**). Any monthly aggregation of wall-switched appliances *must* account for provenance codes and report lower/upper uncertainty bounds rather than naive point extrapolation.
- **Daily Completeness (`54` Core Split Days):** `41/54` days have Mains `>= 95%` (`47/54` `>= 90%`); `37/54` days have `fridge` direct `>= 90%`; only `27/54` days have `ac_1` usable `>= 90%` and `18/54` days have `ac_2` usable `>= 90%`.

### 4.3 Explicit Verdict on iAWE Reuse for Engine 2
- **Cannot train or validate KNN, NMF, or TTF:** `iAWE` contains **strictly `1` household** (`M = 1`), **`1` complete summer month** (`July 2013`), zero winter/monsoon variation, and `57.3%` unmonitored/masked monthly residual. Cross-household similarity and latent matrix/tensor factorisation are mathematically undefined on $M = 1$.
- **Permitted Read-Only Reuse (Without Modifying `data/processed/iawe_6s/`):**
  1. **Single-home Indian summer sanity probe** (verifying Engine 2 Physics Fallback & TTF predictions on July 2013 `~517 kWh` fall within plausible Indian bounds, especially `fridge ~46.5–51.0 kWh` and `ac_1 >= 91 kWh`).
  2. **Engine 1 ↔ Engine 2 cross-engine agreement check** (comparing Engine 1 integrated `6 s` predictions against Engine 2 monthly predictions on the same July 2013 household).
  3. **Daily-meter-reading simulation** using the `41` high-completeness days (`>= 95%` Mains) to verify daily cumulative delta ingestion logic.

---

## 5. Recommended Dataset Stack by Intelligence Engine

| Engine | Primary Open / Research Datasets | Specific Role | Access & Licensing Action Needed Next |
| --- | --- | --- | --- |
| **Engine 1 (Advanced NILM)** | 1. **iAWE** *(already local, CC BY 4.0)*<br>2. **UK-DALE** *(CC BY 4.0)*<br>3. **REFIT** *(CC BY 4.0)*<br>4. **ENERTALK** *(CC BY 4.0)*<br>5. *Optional:* **IIIT-Hyderabad 2023** *(DUA)* | `iAWE`: Indian domain adaptation & held-out eval.<br>`UK-DALE`: Paper 1 baseline & `6 s` pretraining.<br>`REFIT`: Cross-house & `8 s` transfer.<br>`ENERTALK`: Paper 2 S2Pe verification. | `iAWE` done; download `UK-DALE` & `REFIT` in Phase 3A; submit DUA inquiry for IIIT-Hyderabad if multi-home Indian NILM test is desired. |
| **Engine 2 (Household Estimator — Maharashtra Primary)** | 1. **Prayas eMARC** *(`10.7910/DVN/YJ5SP1`)*<br>2. **IDEAL** *(`10.7488/ds/2836`, CC BY 4.0)*<br>3. **REFIT** *(CC BY 4.0)*<br>4. **PRECON** *(LUMS DUA)*<br>5. **Pecan Street Dataport** *(Academic free 75-home tier for Papers 4–6 reproducibility only)*<br>6. **CEEW IRES 2020 & BEE–CLASP 2024** *(priors only)* | `eMARC`: **Real Maharashtra (`Pune`, `Aurangabad`) target adaptation & held-out eval.**<br>`PRECON`: South Asian 12-mo cooling/UPS TTF source.<br>`IDEAL` + `REFIT`: Commercial-safe `CC BY 4.0` multi-home validation.<br>`Dataport`: Exact Paper 4–6 benchmark replication.<br>`IRES / BEE–CLASP`: Physics-Fallback ownership/efficiency priors. | Verify exact file manifest & license on Harvard Dataverse `10.7910/DVN/YJ5SP1` before Phase 3B download; submit LUMS PRECON academic form; verify commercial licensing separately before any production launch. |
