# HYPOTHEX — Consolidated Research Analysis (`RESEARCH_ANALYSIS.md`)

> **Scope:** Verified literature analysis across **all six foundational research papers** supporting HYPOTHEX's dual-engine architecture (Papers 1–3 for **Engine 1: Advanced NILM Engine**; Papers 4–6 for **Engine 2: Low-Frequency Household Consumption Estimator**).  
> **Primary Geographic Target:** Maharashtra, India (consumer-oriented Electricity Consumption Intelligence System).  
> **Status:** Literature verification, Engine 1 EDA, and Engine 1 leakage-free preprocessing (`b29bdf8`, `19/19` tests passing) are **completed**. Model training (CNN, GRU, Attention, KNN, NMF, TTF), Engine 2 dataset acquisition, backend, and frontend remain **planned / not yet started**. No model accuracy results are claimed by HYPOTHEX yet.

---

## 1. Research Motivation & Dual-Engine Problem Formulation

Ordinary residential electricity consumers in India receive a single aggregate monthly electricity bill (or cumulative kWh meter reading) that conceals which appliances drive their bill. Because consumer hardware availability varies widely, HYPOTHEX separates the disaggregation problem into two distinct measurement regimes—both estimating **physical electricity consumption (`W` and `kWh`) completely independently of electricity tariffs (`₹`)**:

1. **Engine 1 — High-Frequency Aggregate Disaggregation (Advanced NILM):** For homes equipped with a compatible smart meter or energy monitor streaming timestamped aggregate active power $P_{\text{total}}(t)$ at `6 s` intervals:
   $$P_{\text{total}}(t) = \sum_{k=1}^{K} P_k(t) + P_{\text{unknown}}(t)$$
   where $P_k(t) \ge 0$ is the instantaneous active power of supported appliance $k$, integrated over valid intervals $\Delta t$ into energy (kWh), and $P_{\text{unknown}}(t)$ explicitly retains unmonitored appliances and measurement discrepancies.
2. **Engine 2 — Low-Frequency Household Energy Breakdown (Primary Consumer Engine):** For ordinary households **without** high-frequency monitoring hardware, providing monthly electricity bills, cumulative meter readings, periodic meter photos, and/or a household profile. Over billing period (month) $m$ for household $h$:
   $$E^{\text{total}}_{h,m} = \sum_{a=1}^{A} E_{h,a,m} + E^{\text{unknown}}_{h,m}$$
   where $E_{h,a,m} \ge 0$ is monthly appliance energy in kWh, respecting known appliance ownership ($\text{owned}_{h,a} = 0 \implies E_{h,a,m} = 0$) and preserving an explicit unmonitored residual $E^{\text{unknown}}_{h,m}$ without artificially forcing unsupported appliances to sum to the bill.

> **Verification Note:** All six papers below were re-verified against primary bibliographic records, DOIs, and official repositories. Previous conceptual notes were not treated as verified mathematical reproductions. Detailed mathematical derivations and Indian-context adaptations for Papers 4–6 are expanded in [HOUSEHOLD_ESTIMATOR_RESEARCH.md](HOUSEHOLD_ESTIMATOR_RESEARCH.md).

---

## 2. Engine 1 Foundations — High-Frequency Deep NILM (Papers 1–3)

### 2.1 Paper 1 — Sequence-to-Point Learning with Neural Networks

- **Verified Citation:** Chaoyun Zhang, Mingjun Zhong, Zongzuo Wang, Nigel Goddard, and Charles Sutton. *"Sequence-to-Point Learning with Neural Networks for Non-Intrusive Load Monitoring."* **Proceedings of the 32nd AAAI Conference on Artificial Intelligence (AAAI-18)**, 2018.
- **Links:** [arXiv:1612.09106](https://arxiv.org/abs/1612.09106) · [Authors' Implementation (GitHub)](https://github.com/MingjunZhong/NeuralNetNilm)
- **Verified Formulation & Architecture:**
  - Maps a sliding window of aggregate mains power $\mathbf{Y}_{t:t+W-1}$ (standard window $W = 599$ samples at `6–8 s`, configurable by appliance) to a **single scalar target** $x_{\tau}$ at the **midpoint** $\tau = t + \lfloor W/2 \rfloor$ (`+299` for $W = 599$) of one target appliance.
  - Uses a **1D CNN** architecture (5 convolutional layers with filter depths `30, 30, 40, 50, 50` and progressively narrowing kernels `10, 8, 6, 5, 5`, followed by a `1024`-unit dense layer and scalar output) trained per appliance with regression loss (MSE/MAE).
- **Verified Datasets & Evaluation:** Evaluated on **REDD** (US) and **UK-DALE** (UK) across benchmark appliances (`kettle`, `microwave`, `fridge`, `dishwasher`, `washing machine`) using **MAE** and **Signal Aggregate Error (SAE)**, reporting substantial error reductions over Kelly & Knottenbelt's Sequence-to-Sequence (Seq2Seq) neural NILM baselines.
- **Verified Limitations for HYPOTHEX:**
  - Separate models per appliance multiply training, storage, and inference overhead.
  - Midpoint prediction introduces `299 × 6 s = 29.9 min` of future look-ahead latency, unsuitable for low-latency streaming feedback.
- **HYPOTHEX Role:** Exact baseline reproduction (`s2p_midpoint_599` already prepared in `configs/iawe_preprocessing.yaml`).

### 2.2 Paper 2 — Contextual Sequence-to-Point Deep Learning

- **Verified Citation:** Mohammed Ayub and El-Sayed M. El-Alfy. *"Contextual Sequence-to-Point Deep Learning for Household Energy Disaggregation."* **IEEE Access**, Vol. 11, 2023.
- **Link:** [DOI: 10.1109/ACCESS.2023.3297552](https://doi.org/10.1109/access.2023.3297552)
- **Verified Formulation & Architecture:**
  - Introduces **Contextual Sequence-to-Point ($\text{S2P}_e$)** prediction targeting the **endpoint** ($\tau = t + W - 1$) rather than the midpoint, using strictly past and current aggregate context without discarding alignment context or requiring future look-ahead samples.
  - Evaluates **CNN** and **GRU** architectures **separately** under both single-target and shared-parameter **multi-target (MT)** formulations across varying sampling rates, missing-data imputation strategies, and cross-house / cross-domain settings.
- **Verified Datasets & Evaluation:** Benchmarked on **ENERTALK** (South Korea, 22 homes) and **UK-DALE** (UK) using **MAE** (power magnitude error) and **F1-score** (ON/OFF state detection), demonstrating improved robustness and cross-domain generalization over standard midpoint S2P.
- **Verified Limitations & Distinction:** The paper evaluates CNN and GRU architectures **separately**—it does *not* propose a hybrid CNN–GRU–Attention stack.
- **HYPOTHEX Role:** Motivates our causal `s2pe_causal_512` (`target_offset = 511`) formulation and our controlled ablation ladder (`S2Pe CNN` and `S2Pe GRU` tested independently before testing any hybrid `CNN–GRU`).

### 2.3 Paper 3 — Transfer Learning and Attention for Load Decomposition

- **Verified Citation:** Mingzhi Yang, Yue Liu, and Quanlong Liu. *"Nonintrusive Residential Electricity Load Decomposition Based on Transfer Learning."* **Sustainability**, Vol. 13, Issue 12, Article 6546, June 2021.
- **Link:** [DOI: 10.3390/su13126546](https://doi.org/10.3390/su13126546)
- **Verified Formulation & Architecture:**
  - Replaces sequential RNNs with an **attention-based neural network** paired with a **Time2Vector (Time2Vec)** temporal embedding layer capturing periodic and non-periodic patterns in parallel, significantly accelerating pretraining on large datasets.
  - Evaluates **Cross-Domain Transfer Learning (CTL)**: pretraining on a large source dataset and applying zero-shot transfer or fine-tuning to a target dataset.
- **Verified Datasets & Key Findings:** Benchmarked on **REFIT** (UK), **UK-DALE** (UK), and **REDD** (US) across `kettle`, `fridge`, `washing machine`, `dishwasher`, and `microwave` using **MAE** and **SAE**. Crucially, transferring from **REFIT -> UK-DALE** (same country / electrical standards) with fine-tuning substantially reduced errors, whereas direct transfer from **REFIT -> REDD** (UK -> US domain shift) yielded high errors—demonstrating that cross-country transfer is **not universally beneficial** and must be guarded against negative transfer.
- **HYPOTHEX Role:** Motivates testing an attention pooling layer atop our CNN–GRU encoder and running rigorous scratch vs. zero-shot vs. fine-tuned transfer ablations (explicitly testing negative transfer between UK/international source datasets and Indian `iAWE` appliances).

### 2.4 Engine 1 Proposed Experimental Hypothesis

> **Proposed Experiment (Not Reproduced From Any Single Paper):**  
> `Aggregate household power (6 s)` → `1D CNN (local signatures)` → `GRU (temporal state transitions)` → `Attention (salient temporal weighting)` → `Multi-target S2Pe endpoint regression (Watts -> kWh + unknown residual)`.  
> **Hypothesis:** Evaluate whether this hybrid encoder with causal endpoint regression and transfer learning outperforms simpler baselines (`Paper 1 Midpoint CNN`, `S2Pe CNN`, `S2Pe GRU`, `S2Pe CNN–GRU`) on Indian household data (`iAWE`) under matched `6 s` preprocessing while maintaining practical streaming latency.

---

## 3. Engine 2 Foundations — Low-Frequency Household Consumption Estimation (Papers 4–6)

Papers 4, 5, and 6 form a cohesive research lineage from **Nipun Batra** and collaborators addressing **hardware-free, monthly-bill-level residential energy breakdown**—directly matching HYPOTHEX's primary consumer use case in Maharashtra.

### 3.1 Paper 4 — Neighbourhood NILM (KNN)

- **Verified Citation:** Nipun Batra, Amarjeet Singh, and Kamin Whitehouse. *"Neighbourhood NILM: A Big-data Approach to Household Energy Disaggregation."* **arXiv:1511.02900**, November 2015.
- **Link:** [arXiv:1511.02900](https://arxiv.org/abs/1511.02900)
- **Verified Methodology:** Uses low-frequency aggregate consumption (monthly electricity bills), derived seasonal energy features, temperature/climate signals, and household characteristics (`area`, `occupants`, `rooms`) to match an uninstrumented target home to its **$K$ nearest reference homes** that have measured appliance submetering, using appliance-specific feature subsets. Target appliance kWh is estimated by averaging the $K$ neighbours' measured consumption.
- **Verified Dataset & Reported Findings:** Evaluated on **25 homes** from the **Pecan Street Dataport** dataset. Achieved **`83%`** accuracy on refrigerators and **`79%`** on HVAC/cooling (outperforming Factorial Hidden Markov Models at `74%` and `73%`), and up to **`64%`** on washing machines, dryers, dishwashers, and lighting—showing that coarse monthly data plus cross-household similarity can rival high-frequency single-home models.

### 3.2 Paper 5 — Matrix Factorisation for Scalable Energy Breakdown (NMF)

- **Verified Citation:** Nipun Batra, Hongning Wang, Amarjeet Singh, and Kamin Whitehouse. *"Matrix Factorisation for Scalable Energy Breakdown."* **Proceedings of the 31st AAAI Conference on Artificial Intelligence (AAAI-17)**, 2017.
- **Link:** [DOI: 10.1609/aaai.v31i1.11179](https://doi.org/10.1609/AAAI.V31I1.11179)
- **Verified Methodology:** Formulates per-appliance disaggregation over $m$ homes and $n$ months as masked matrix completion on $\mathbf{X}_i \in \mathbb{R}_+^{m \times 2n}$ (concatenating $n$ months of household aggregate energy and $n$ months of appliance $i$ energy, where appliance entries for target homes are unobserved). Enforces physical non-negativity via **Non-Negative Matrix Factorisation (NMF)** solved with **Alternating Least Squares (ALS)**:
  $$\mathbf{X}_i \approx \mathbf{A}_i \mathbf{B}_i, \qquad \mathbf{A}_i \ge 0,\; \mathbf{B}_i \ge 0$$
  and incorporates static household features $\mathbf{D} \in \mathbb{R}^{m \times d}$ (`area`, `occupants`, `rooms`) to guide latent reconstruction and mitigate cold-start errors:
  $$\mathbf{X}_i \approx \mathbf{A}_i \mathbf{B}_i + \mathbf{D}\boldsymbol{\theta}^T$$
- **Verified Dataset & Evaluation:** Evaluated on **516 homes** from **Pecan Street Dataport** across major appliances (`HVAC`, `fridge`, `washing machine`, `microwave`, `dishwasher`, `furnace/oven`) using RMSE, MAE, and percentage energy error (PIE/PEC), outperforming Neighbourhood KNN and traditional NILM baselines.

### 3.3 Paper 6 — Transferable Tensor Factorisation Across Regions (TTF)

- **Verified Citation:** Nipun Batra, Yiling Jia, Hongning Wang, and Kamin Whitehouse. *"Transferring Decomposed Tensors for Scalable Energy Breakdown Across Regions."* **Proceedings of the 32nd AAAI Conference on Artificial Intelligence (AAAI-18)**, 2018.
- **Links:** [DOI: 10.1609/aaai.v32i1.11343](https://doi.org/10.1609/AAAI.V32I1.11343) · [Reference Implementation (`nipunbatra/transferable-energy-breakdown`)](https://github.com/nipunbatra/transferable-energy-breakdown)
- **Verified Methodology:** Models household energy across all appliances and months simultaneously as a 3-way non-negative tensor $\mathcal{T} \in \mathbb{R}_+^{M \times N \times T}$ (`Home × Appliance × Month`) decomposed via non-negative **PARAFAC / CP tensor factorisation** into:
  - **Home factors $\mathbf{H}$** (capturing household-level heterogeneity),
  - **Appliance factors $\mathbf{A}$** (capturing shared, transferable appliance consumption structure), and
  - **Seasonal / weather factors $\mathbf{S}$** (capturing regional climate seasonality),
  optimized via **projected gradient descent with Adagrad** to maintain non-negativity across non-convex masked entries. Compatible **appliance factors $\mathbf{A}$** learned in a data-rich source region are transferred to a data-scarce target region and adapted using a small set of target-region reference homes.
- **Verified Dataset & Evaluation:** Benchmarked across distinct US climate zones (**Austin, Texas** and **San Diego, California**, from Pecan Street Dataport) using MAE and RMSE, outperforming single-region Matrix Factorisation (MF) and Standard Tensor Factorisation (STF) when target-region instrumented homes are scarce.

> **Methodological Commitment for Engine 2:** **KNN (Paper 4), NMF (Paper 5), and TTF (Paper 6) will be implemented and benchmarked strictly as independent candidate algorithms** against simple average and physics-based baselines. HYPOTHEX will *not* assume that combining or ensembling them improves performance unless empirically proven on held-out households.

---

## 4. Six-Paper Consolidated Comparison Matrix

| # | Paper (Short Name) | Verified Authors & Venue | Engine | Input Frequency | Core Method | Datasets in Paper | Key HYPOTHEX Takeaway & Caveat |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| **1** | **Seq2Point CNN** ([arXiv:1612.09106](https://arxiv.org/abs/1612.09106)) | Zhang, Zhong, Wang, Goddard, Sutton (*AAAI* 2018) | Engine 1 | High (`6–8 s`) | Per-appliance 1D CNN, midpoint (`W=599`) | REDD, UK-DALE | Reference NILM baseline; `29.9 min` look-ahead delay & per-appliance scaling cost |
| **2** | **Contextual S2Pe** ([10.1109/ACCESS.2023.3297552](https://doi.org/10.1109/access.2023.3297552)) | Ayub, El-Alfy (*IEEE Access* 2023) | Engine 1 | High (multi-rate) | Separate CNN & GRU, shared multi-target endpoint (`S2Pe`) | ENERTALK, UK-DALE | Removes future look-ahead; CNN & GRU evaluated separately (hybrid is our experiment) |
| **3** | **Attention & Transfer NILM** ([10.3390/su13126546](https://doi.org/10.3390/su13126546)) | Yang, Liu, Liu (*Sustainability* 2021) | Engine 1 | High (`6–8 s`) | Time2Vector + Attention, cross-dataset CTL | REFIT, UK-DALE, REDD | Same-country transfer helps; cross-country (`UK -> US`) can hurt -> test negative transfer |
| **4** | **Neighbourhood NILM** ([arXiv:1511.02900](https://arxiv.org/abs/1511.02900)) | Batra, Singh, Whitehouse (*arXiv* 2015) | Engine 2 | Low (monthly bills) | Appliance-specific KNN over energy + home metadata | Dataport (`25` homes) | Simple interpretable baseline; requires reference homes in same climate/regime |
| **5** | **Matrix Factorisation** ([10.1609/aaai.v31i1.11179](https://doi.org/10.1609/AAAI.V31I1.11179)) | Batra, Wang, Singh, Whitehouse (*AAAI* 2017) | Engine 2 | Low (monthly bills) | Non-negative ALS NMF + static feature side-info $\mathbf{D}\boldsymbol{\theta}^T$ | Dataport (`516` homes) | Non-negative latent reconstruction + static features help cold-start; single-region focus |
| **6** | **Transferable Tensor Factorisation** ([10.1609/aaai.v32i1.11343](https://doi.org/10.1609/AAAI.V32I1.11343)) | Batra, Jia, Wang, Whitehouse (*AAAI* 2018) | Engine 2 | Low (monthly bills) | Non-negative PARAFAC ($\mathbf{H}, \mathbf{A}, \mathbf{S}$), projected Adagrad, cross-region transfer of $\mathbf{A}$ | Dataport (Austin, San Diego) | Strongest candidate for Maharashtra adaptation with scarce local submeters; requires negative-transfer guard |

---

## 5. Companion Research & Architecture Documents

- **[PRODUCT_ARCHITECTURE.md](PRODUCT_ARCHITECTURE.md):** End-to-end dual-engine system design, consumer input modalities, decoupled Maharashtra tariff engine (MERC / MSEDCL / Mumbai providers), and guardrails.
- **[HOUSEHOLD_ESTIMATOR_RESEARCH.md](HOUSEHOLD_ESTIMATOR_RESEARCH.md):** Full mathematical and methodological deep-dive into Papers 4, 5, and 6.
- **[DATASET_FEASIBILITY_REPORT.md](DATASET_FEASIBILITY_REPORT.md):** Maharashtra-first verified dataset audit (2024–2026 priority), 15-dataset comparison matrix, and empirical `iAWE` daily/monthly reuse audit.
- **[HOUSEHOLD_ESTIMATOR_PLAN.md](HOUSEHOLD_ESTIMATOR_PLAN.md):** Engine 2 cold-start strategy, physics-based fallback, tariff separation, and fair cross-household / cross-region evaluation plan.
- **[DATASET_ANALYSIS.md](DATASET_ANALYSIS.md)** & **[PREPROCESSING_REPORT.md](PREPROCESSING_REPORT.md):** Completed Phase 1B EDA and Phase 2 Engine 1 preprocessing verification reports (`b29bdf8`).
- **[DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md):** Revised phased execution plan across Engine 1, Engine 2, Tariff Engine, and Consumer Product layers.
