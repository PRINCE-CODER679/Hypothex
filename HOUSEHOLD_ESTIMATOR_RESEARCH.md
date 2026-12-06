# HYPOTHEX — Engine 2 Deep Research Analysis (`HOUSEHOLD_ESTIMATOR_RESEARCH.md`)

> **Scope:** Rigorous verification and critical analysis of **Research Papers 4, 5, and 6**—the scientific foundation for HYPOTHEX's **Engine 2 (Low-Frequency Household Consumption Estimator)** targeting Maharashtra, India.  
> **Guiding Principle:** Neighbourhood NILM (KNN), Matrix Factorisation (NMF), and Transferable Tensor Factorisation (TTF) are treated strictly as **independent candidate algorithms** to be benchmarked head-to-head. No ensembling or hybridization is assumed to improve performance without held-out empirical validation.

---

## 1. Why Low-Frequency Cross-Household Disaggregation Matters for Maharashtra

Conventional high-frequency NILM (Engine 1) requires installing an IoT power monitor in every participating home, creating an immediate hardware barrier for mass-market adoption in Maharashtra. By contrast, **monthly electricity bills** (`1` reading per 30 days) and basic **household metadata** (rooms, floor area, occupants, appliance ownership) are already available to virtually every metered consumer.

Papers 4, 5, and 6 establish a progressive scientific thesis: **cross-household statistical structure ("big data across homes") can partially substitute for high-frequency temporal precision ("fast data inside one home")**, provided a smaller panel of **reference households** with measured appliance submetering exists to anchor estimation.

---

## 2. Research Paper 4 — Neighbourhood NILM (KNN)

### 2.1 Verified Publication Details
- **Title:** *Neighbourhood NILM: A Big-data Approach to Household Energy Disaggregation*
- **Authors:** Nipun Batra, Amarjeet Singh, and Kamin Whitehouse
- **Identifier:** [arXiv:1511.02900](https://arxiv.org/abs/1511.02900) (November 2015)

### 2.2 Verified Methodology & Mathematical Formulation
1. **Core Premise:** Households with similar aggregate monthly energy dynamics, weather sensitivity, and dwelling characteristics exhibit similar per-appliance monthly energy consumption.
2. **Feature Representation:** For each household $h$, construct a normalized feature vector $\mathbf{f}_h$ from:
   - **Historical aggregate energy features:** Monthly total household kWh across observed billing months (e.g., 12 monthly bills).
   - **Derived energy features:** Seasonal statistics and ratios capturing load structure—such as minimum monthly bill (proxy for baseload like refrigerator/standby), maximum monthly bill (proxy for cooling/heating peaks), summer-to-winter or max-to-min ratios, variance across months, and temperature-correlated slope.
   - **Static household characteristics:** Floor area, number of occupants, number of rooms.
3. **Appliance-Specific Similarity & Estimation:** Rather than using one global distance metric for every appliance, Neighbourhood NILM selects **appliance-specific feature subsets** $\mathcal{S}_a$ (for example, peak summer consumption and house area matter most for HVAC, whereas baseload and occupants matter more for refrigerators). Given a target uninstrumented home $h^\star$ and reference set $\mathcal{R}_a$ of homes with measured submetering for appliance $a$, identify the $K$ nearest neighbours $\mathcal{N}_K(h^\star; \mathcal{S}_a) \subseteq \mathcal{R}_a$ minimizing normalized feature distance $d_{\mathcal{S}_a}(\mathbf{f}_{h^\star}, \mathbf{f}_r)$ and predict:
   $$\hat{E}_{h^\star, a, m} = \frac{1}{K} \sum_{r \in \mathcal{N}_K(h^\star; \mathcal{S}_a)} E_{r, a, m}$$
   (with distance-weighted variants also possible during hyperparameter tuning).

### 2.3 Verified Dataset & Reported Experimental Findings
- **Dataset:** **25 homes** from the **Pecan Street Dataport** dataset (US).
- **Reported Performance:** Achieved **`83%`** energy disaggregation accuracy on refrigerators and **`79%`** on HVAC/cooling—outperforming high-frequency Factorial Hidden Markov Models (FHMM: `74%` fridge, `73%` HVAC)—and up to **`64%`** on washing machines, dryers, dishwashers, and lighting (appliances where unsupervised high-frequency models frequently struggle).

### 2.4 Strengths & Limitations for Maharashtra
- **Strengths:** Conceptually transparent ("your home behaves like these $K$ similar homes"), naturally non-negative (average of non-negative reference measurements), zero matrix-rank instability on small datasets, easy to explain to consumers.
- **Limitations:**
  - **Same-region / same-climate dependence:** Directly averaging reference homes fails if target homes are in Pune/Nagpur (Maharashtra) while reference homes are in Austin, Texas (different climate calendar, house sizes, and cooling loads).
  - **Feature completeness & cold start:** Seasonal derived ratios (max/min, summer/winter) require multi-month history; with only `1` monthly bill, KNN degrades to matching on a single scalar bill plus static profile metadata.
  - **Curse of sparsity:** On sparsely submetered Indian datasets like Prayas eMARC (where each home monitors only 1 appliance), the pool $\mathcal{R}_a$ for any specific appliance $a$ can be small (10–35 homes), increasing neighbour variance.

---

## 3. Research Paper 5 — Matrix Factorisation for Scalable Energy Breakdown (NMF)

### 3.1 Verified Publication Details
- **Title:** *Matrix Factorisation for Scalable Energy Breakdown*
- **Authors:** Nipun Batra, Hongning Wang, Amarjeet Singh, and Kamin Whitehouse
- **Venue:** Proceedings of the 31st AAAI Conference on Artificial Intelligence (**AAAI-17**), 2017
- **DOI:** [10.1609/aaai.v31i1.11179](https://doi.org/10.1609/AAAI.V31I1.11179)

### 3.2 Verified Mathematical Formulation
1. **Per-Appliance Matrix Layout ($\mathbb{R}_+^{m \times 2n}$):** For each target appliance $i$ across $m$ households and $n$ billing months, construct a non-negative matrix $\mathbf{X}_i \in \mathbb{R}_+^{m \times 2n}$ whose first $n$ columns store monthly aggregate household energy and whose last $n$ columns store monthly energy of appliance $i$. For uninstrumented test households, the aggregate columns are observed while the appliance columns are **missing entries** to be reconstructed.
2. **Non-Negative Matrix Factorisation (NMF):** Decompose $\mathbf{X}_i$ into low-rank latent home factors $\mathbf{A}_i \in \mathbb{R}_+^{m \times k}$ and latent temporal/appliance-aggregate basis factors $\mathbf{B}_i \in \mathbb{R}_+^{k \times 2n}$ ($k < \min(m, 2n)$):
   $$\mathbf{X}_i \approx \mathbf{A}_i \mathbf{B}_i \qquad \text{subject to} \quad \mathbf{A}_i \ge 0,\; \mathbf{B}_i \ge 0$$
   minimizing masked squared reconstruction error over observed entries $\Omega_i$:
   $$\min_{\mathbf{A}_i \ge 0,\; \mathbf{B}_i \ge 0} \sum_{(u,v) \in \Omega_i} \left( (\mathbf{X}_i)_{u,v} - (\mathbf{A}_i \mathbf{B}_i)_{u,v} \right)^2$$
   solved via **Non-Negative Alternating Least Squares (ALS)**.
3. **Incorporating Static Household Characteristics (Feature-Guided NMF):** To stabilize latent representations and mitigate cold-start errors when aggregate history is noisy or limited, incorporate static household features $\mathbf{D} \in \mathbb{R}^{m \times d}$ (`area`, `occupants`, `rooms`):
   $$\mathbf{X}_i \approx \mathbf{A}_i \mathbf{B}_i + \mathbf{D}\boldsymbol{\theta}^T$$
   where $\boldsymbol{\theta} \in \mathbb{R}^{2n \times d}$ maps static household properties directly to expected monthly energy contributions.

### 3.3 Verified Dataset & Reported Experimental Findings
- **Dataset:** **516 homes** from **Pecan Street Dataport** (substantially larger scale than Paper 4's 25-home study).
- **Appliances:** Major residential loads (`HVAC`, `fridge`, `washing machine`, `microwave`, `dishwasher`, `furnace/oven`).
- **Metrics & Findings:** Evaluated using RMSE, MAE, and percentage energy error (PIE / PEC), outperforming Neighbourhood KNN and baseline NILM methods while natively enforcing non-negative predictions and seamlessly handling arbitrary missing entries in $\Omega_i$.

### 3.4 Strengths & Limitations for Maharashtra
- **Strengths:**
  - **Native handling of arbitrary missingness:** Directly handles datasets where different households have missing months or partial appliance monitoring—a critical requirement for real Indian datasets like Prayas eMARC.
  - **Built-in non-negativity & static features:** Guaranteed $\ge 0$ predictions and explicit integration of home area, room count, and occupancy.
- **Limitations:**
  - **Separate matrix per appliance ($\mathbf{X}_i$):** Does not jointly constrain multiple appliances within one unified home-appliance-month representation (making cross-appliance trade-offs implicit rather than structural).
  - **Single-region factorization:** Because $\mathbf{B}_i$ entangles appliance physics with the local seasonal calendar of the training region, direct factorization does not natively transfer across disparate climate zones (e.g., Austin/UK -> Maharashtra).
  - **Severe cold-start sensitivity:** When a test home provides only `1` observed aggregate month out of $n = 12$ columns, estimating a $k$-dimensional home latent vector $\mathbf{a}_{h^\star}$ is under-determined unless $k$ is small, regularized, and anchored by $\mathbf{D}\boldsymbol{\theta}^T$.

---

## 4. Research Paper 6 — Transferable Tensor Factorisation (TTF)

### 4.1 Verified Publication Details
- **Title:** *Transferring Decomposed Tensors for Scalable Energy Breakdown Across Regions*
- **Authors:** Nipun Batra, Yiling Jia, Hongning Wang, and Kamin Whitehouse
- **Venue:** Proceedings of the 32nd AAAI Conference on Artificial Intelligence (**AAAI-18**), 2018
- **DOI:** [10.1609/aaai.v32i1.11343](https://doi.org/10.1609/AAAI.V32I1.11343)
- **Official Reference Repository:** [github.com/nipunbatra/transferable-energy-breakdown](https://github.com/nipunbatra/transferable-energy-breakdown)

### 4.2 Verified Mathematical Formulation
1. **3-Way Energy Tensor Representation:** Organize multi-home, multi-appliance, multi-month energy consumption into a non-negative 3rd-order tensor $\mathcal{T} \in \mathbb{R}_+^{M \times N \times T}$ where:
   - Mode 1 ($M$): Households (`Homes`),
   - Mode 2 ($N$): Aggregate + individual appliance categories (`Appliances`),
   - Mode 3 ($T$): Calendar months (`Seasons`, e.g., $T = 12$).
   Unmonitored appliance entries in target homes are masked (unobserved) entries in observation set $\Omega$.
2. **Non-Negative PARAFAC / CP Decomposition:** Factorize $\mathcal{T}$ into three non-negative rank-$R$ factor matrices—Home factors $\mathbf{H} \in \mathbb{R}_+^{M \times R}$, Appliance factors $\mathbf{A} \in \mathbb{R}_+^{N \times R}$, and Seasonal factors $\mathbf{S} \in \mathbb{R}_+^{T \times R}$:
   $$\hat{\mathcal{T}}_{h,a,t} = \sum_{r=1}^{R} H_{h,r}\, A_{a,r}\, S_{t,r}, \qquad \mathbf{H} \ge 0,\; \mathbf{A} \ge 0,\; \mathbf{S} \ge 0$$
   minimizing masked reconstruction error over observed entries $\Omega$ via **projected gradient descent with Adagrad** (updating factors with adaptive per-parameter learning rates and projecting negative values to $0$ at each step).
3. **Cross-Region Transfer Learning Mechanism:**
   - **Source Region Decomposition:** Factorize the data-rich source-region tensor $\mathcal{T}^{\text{src}} \approx \llbracket \mathbf{H}^{\text{src}}, \mathbf{A}^{\text{src}}, \mathbf{S}^{\text{src}} \rrbracket$.
   - **Factor Separation Hypothesis:** Home factors $\mathbf{H}$ (housing stock heterogeneity) and Seasonal factors $\mathbf{S}$ (local climate/monsoon/summer cycle) are **region-specific**, whereas **Appliance factors $\mathbf{A}$** encode more homogeneous appliance-to-aggregate structural relationships.
   - **Target Region Adaptation:** In a data-scarce target region $\mathcal{T}^{\text{tgt}}$ (containing many uninstrumented aggregate-only homes plus a small panel of target-region reference homes), transfer the compatible rows of $\mathbf{A}^{\text{src}}$ as fixed constraints or regularized priors while learning target-specific $\mathbf{H}^{\text{tgt}}$ and $\mathbf{S}^{\text{tgt}}$ (with optional fine-tuning of $\mathbf{A}^{\text{tgt}}$).

### 4.3 Verified Dataset & Reported Experimental Findings
- **Datasets:** Cross-region evaluation using **Pecan Street Dataport** spanning distinct US climate zones—**Austin, Texas** (hot humid summers, heavy AC) and **San Diego, California** (milder coastal climate).
- **Metrics & Findings:** Evaluated using **MAE** and **RMSE** across varying percentages of target-region instrumented reference homes, showing that transferring $\mathbf{A}$ consistently reduced error compared to single-region Matrix Factorisation (MF) and Standard Tensor Factorisation (STF) trained solely on sparse target-region homes.

### 4.4 Critical Risks When Transferring to Maharashtra, India
Unlike Austin → San Diego (both US 120/240 V detached homes with central HVAC, dishwashers, and electric dryers), transferring from international source regions (US Dataport, UK REFIT/IDEAL) to **Maharashtra** introduces **four structural risks** that HYPOTHEX must explicitly test rather than assume away:

1. **Appliance Vocabulary & Physics Mismatch:**
   - UK datasets (`REFIT`, `IDEAL`, `UK-DALE`) have **zero residential air conditioners**, whereas ACs dominate summer urban Maharashtra bills.
   - US Dataport homes use whole-house central HVAC (`3–5 kW`) and heated dryers, whereas urban Maharashtra homes use room-level split/window ACs (`1.0–1.8 kW`), ceiling fans (`50–75 W`), storage geysers (`2 kW`), RO purifiers, and overhead water motors.
   - **Implication:** Transfer of $\mathbf{A}^{\text{src}}$ must be **selective by physically compatible appliance category** (e.g., `fridge`, `washing_machine` [with caution on heated vs. cold-water wash], and South Asian `PRECON` `air_conditioner` -> Maharashtra `eMARC` `air_conditioner`), **never** blindly copying incompatible categories.
2. **Seasonal Calendar Misalignment ($\mathbf{S}$):** Maharashtra follows a **Summer (Mar–May) → Monsoon (Jun–Sep) → Post-Monsoon/Winter (Oct–Feb)** cycle rather than a northern temperate 4-season cycle. Therefore, $\mathbf{S}^{\text{tgt}}$ must **always** be learned from target-region aggregate data (never copied from US/UK $\mathbf{S}^{\text{src}}$).
3. **Target-Region Structural Sparsity (eMARC 1-Appliance-Per-Home Design):** In Prayas eMARC, most homes monitor aggregate + **one** appliance rather than all appliances simultaneously. While PARAFAC's masked loss $\Omega$ natively accepts sparse observations, rank $R$ must be kept compact and regularized to avoid overfitting unidentifiable latent factors.
4. **Negative Transfer Risk:** If $\mathbf{A}^{\text{src}}$ encodes non-Indian usage ratios (e.g., 24/7 central HVAC), forcing $\mathbf{A}^{\text{tgt}} \approx \mathbf{A}^{\text{src}}$ can *degrade* accuracy compared to target-only STF or even a calibrated physics baseline. Explicit **negative-transfer detection** is therefore mandatory (see [HOUSEHOLD_ESTIMATOR_PLAN.md](HOUSEHOLD_ESTIMATOR_PLAN.md)).

---

## 5. Independent Candidate Comparison Matrix (Engine 2)

| Dimension | Neighbourhood KNN (Paper 4) | Feature-Guided NMF (Paper 5) | Transferable Tensor Factorisation / TTF (Paper 6) |
| --- | --- | --- | --- |
| **Mathematical Structure** | Non-parametric $K$-NN average over appliance-specific feature space | Masked non-negative matrix completion $\mathbf{X}_i \approx \mathbf{A}_i\mathbf{B}_i + \mathbf{D}\boldsymbol{\theta}^T$ | Masked 3-way non-negative PARAFAC tensor $\mathcal{T} \approx \llbracket \mathbf{H}, \mathbf{A}, \mathbf{S} \rrbracket$ |
| **Optimization** | Distance lookup + feature subset selection | Non-negative Alternating Least Squares (ALS) | Projected gradient descent with Adagrad |
| **Joint Multi-Appliance Modeling** | No (independent per appliance) | No (separate $\mathbf{X}_i$ per appliance) | **Yes** (single joint Home × Appliance × Month tensor) |
| **Native Missing-Month Tolerance** | Poor (requires imputation or feature subsetting) | **Strong** (masked loss $\Omega_i$) | **Strong** (masked tensor loss $\Omega$) |
| **Native Static Metadata Integration** | **Direct** (distance vector) | **Direct** ($\mathbf{D}\boldsymbol{\theta}^T$ term) | Requires extension (e.g., coupled home-feature matrix or post-hoc home-factor mapping for cold start) |
| **Cross-Region Transfer Mechanism** | None natively | None natively | **Built-in** (transfer compatible appliance factors $\mathbf{A}$) |
| **Guarantees Non-Negativity** | Yes (convex average of non-negative data) | Yes ($\mathbf{A}_i, \mathbf{B}_i \ge 0$; note $\mathbf{D}\boldsymbol{\theta}^T$ requires non-negativity clamping/constraint) | Yes ($\mathbf{H}, \mathbf{A}, \mathbf{S} \ge 0$) |
| **1-Bill Cold-Start Readiness** | Moderate (single bill + static metadata, drops derived seasonal features) | Weak without static features; moderate with $\mathbf{D}\boldsymbol{\theta}^T$ | Weak on 1 observed cell without home-feature coupling; strong once 3–12 months exist |
| **Interpretability for Consumers** | Very high ("similar homes") | Moderate (latent usage archetypes) | Moderate (home × appliance × season factors) |
| **Primary Maharashtra Evaluation Role** | Baseline local reference estimator on `eMARC` / `PRECON` | Single-region latent + metadata baseline | Primary cross-region adaptation candidate (`PRECON` / `IDEAL` / `Dataport` → `eMARC`) |
