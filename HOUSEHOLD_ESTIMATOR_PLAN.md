# HYPOTHEX — Engine 2 Algorithmic Design, Cold-Start & Evaluation Plan (`HOUSEHOLD_ESTIMATOR_PLAN.md`)

> **Scope:** Engineering and experimental validation plan for **Engine 2 — Low-Frequency Household Consumption Estimator** (Maharashtra-first consumer engine).  
> **Upstream Context:** [HOUSEHOLD_ESTIMATOR_RESEARCH.md](HOUSEHOLD_ESTIMATOR_RESEARCH.md) (Papers 4–6) · [DATASET_FEASIBILITY_REPORT.md](DATASET_FEASIBILITY_REPORT.md) · [PRODUCT_ARCHITECTURE.md](PRODUCT_ARCHITECTURE.md)  
> **Status:** Planning and evaluation specification only. No KNN, NMF, STF, or TTF models have been trained yet.

---

## 1. Consumer Cold-Start Problem & Regime Feasibility Matrix

Ordinary Maharashtra consumers onboard with vastly different amounts of historical electricity data. Crucially, **Papers 4, 5, and 6 primarily evaluated multi-month (typically 12-month) aggregate histories**—they do *not* automatically guarantee accurate breakdown from a single electricity bill or a profile with zero consumption history.

| Consumer Input Regime | Available Signals | Literature Support (Papers 4–6) | Candidate Algorithms Eligible | Key Cold-Start Challenge & HYPOTHEX Strategy |
| --- | --- | --- | --- | --- |
| **Regime 0: Profile Only (Zero Bills)** | Dwelling metadata + appliance inventory, count, wattage, BEE star rating, self-reported usage duration | **Not supported** by Papers 4–6 (no aggregate anchor) | **Physics-Based Fallback Estimator ONLY** *(plus population-average baseline for ablation)* | Zero measured consumption anchor -> high behavioural uncertainty. Output wide `[low, median, high]` bands explicitly labeled **`PHYSICS_PRIOR (Estimated)`**; prompt user to enter 1 bill or meter reading. |
| **Regime 1: One Monthly Bill (`n = 1`)** | 1 billed kWh total + billing month/season + household profile *(Note: many MSEDCL bills also print 6–12 mo history charts—if extracted & user-confirmed, user upgrades directly to Regime 3/4!)* | **New HYPOTHEX experiment** (Paper 4 derived seasonal ratios unavailable; Paper 5/6 latent home vectors under-determined on 1 scalar cell without static feature regularization) | 1. **Physics-Based Fallback** (bill-consistency audited)<br>2. **Single-Month KNN** (1-month kWh + static features)<br>3. **Regularized Feature-Guided NMF** ($\mathbf{D}\boldsymbol{\theta}^T$-anchored)<br>4. **Home-Feature-Coupled TTF** *(experimental)* | Under-determined seasonal decomposition (`summer` vs. `baseload` indistinguishable from 1 scalar). Must empirically test `n = 1` degradation against Physics Fallback; never pretend `n = 1` has `12`-month accuracy. |
| **Regime 2: Three Months (`n = 3`)** | 3 consecutive monthly bills + household profile | **New HYPOTHEX experiment** (partial seasonal window; e.g., Summer->Monsoon transition) | Physics Fallback, KNN (partial-history features), Masked NMF, Masked STF / TTF | Captures short-term level & trend, but misses opposite-season baseload unless spanning a seasonal transition (e.g., Feb->May or May->Jul). |
| **Regime 3: Six Months (`n = 6`)** | 6 monthly bills (e.g., standard Maharashtra bill chart) + profile | **Partially supported** (captures summer + monsoon or winter + summer contrast; still half a calendar cycle) | Physics Fallback, KNN (with summer/non-summer ratio), Masked NMF, Masked STF / TTF | First regime where cooling-season surge separates meaningfully from year-round baseload (`fridge`, fans, lighting). |
| **Regime 4: Twelve Months (`n = 12`)** | Full annual monthly bill cycle + household profile | **Directly supported** by Papers 4, 5, and 6 | All 6 candidates: Average, Physics Fallback, **KNN**, **NMF**, **STF**, **TTF** | Gold-standard low-frequency operating point: full Maharashtra seasonal cycle (`Summer`, `Monsoon`, `Winter`) cleanly separates baseload from climate-driven cooling/heating loads. |
| **Regime 5: Daily / Weekly Meter Readings or Photos** | Consecutive cumulative meter readings (`ΔkWh` per 1–7 days) + weather (`CDD`/`HDD`) + profile | **New HYPOTHEX experiment** (extends Papers 4–6 beyond monthly granularity) | Aggregated monthly -> Regimes 1–4; plus **daily regression / temperature-response baseload-vs-cooling split** (experimental) | Daily deltas paired with local daily temperature (Pune/Mumbai/Nagpur) isolate temperature-sensitive loads (ACs, coolers, geysers) within **14–30 days**—dramatically shortening cold start relative to waiting 6–12 months! Must guard against meter-photo OCR errors and irregular reading intervals. |

---

## 2. Physics-Based Fallback Estimator (Proposed Cold-Start Prior)

When consumption history is absent (`Regime 0`) or insufficient to beat a physical prior (`Regime 1` under high uncertainty), HYPOTHEX uses a deterministic, auditable **Physics-Based Fallback Estimator**—strictly labeled **`ESTIMATED_PHYSICS_PRIOR`** and never presented as measured consumption.

### 2.1 Bottom-Up Appliance Energy Formulation
For each declared appliance $a$ owned by household $h$ in billing period $m$ of duration $D_m$ days:

$$\hat{E}^{\text{phys}}_{h,a,m} = \frac{N_{h,a} \cdot P^{\text{rated}}_{h,a} \cdot \eta_{\text{eff}}(s_{h,a}) \cdot \delta_{a}(T_m, z_h) \cdot U_{h,a,m} \cdot D_m}{1000} \quad [\text{kWh}]$$

where:
- $N_{h,a} \ge 0$: Declared appliance quantity (`0` forces $\hat{E} = 0$).
- $P^{\text{rated}}_{h,a}$ (`W`): User-entered wattage/tonnage, or BEE/CLASP & CEEW IRES median Indian residential default by appliance class (e.g., `1.5 TR` 3-star fixed-speed AC ≈ `1,550–1,750 W`; `1.5 TR` 5-star inverter AC average operating power modulated by load factor; `250 L` 3-star frost-free fridge ≈ `120–150 W` compressor; standard ceiling fan ≈ `70–75 W`; BLDC fan ≈ `28–35 W`; `15 L` storage geyser ≈ `2,000 W`).
- $\eta_{\text{eff}}(s_{h,a})$: Efficiency multiplier derived from BEE star rating (`1–5` star, inverter vs. fixed-speed, BLDC vs. induction motor, LED vs. CFL/tube).
- $\delta_a(T_m, z_h) \in (0, 1]$: Effective **duty-cycle factor** incorporating both appliance physics (e.g., refrigerator compressor duty cycle `~0.35–0.55`; thermostatic AC compressor duty cycle `~0.50–0.85` depending on outdoor temperature $T_m$ and Maharashtra climate sub-zone $z_h \in \{\text{Konkan/Mumbai}, \text{Western Plateau/Pune}, \text{Vidarbha/Marathwada}\}$ vs. continuous `1.0` for fans/LEDs).
- $U_{h,a,m}$ (`hours/day`): User-provided approximate usage duration, or climate-adjusted default when omitted.

### 2.2 Explicit Uncertainty Bounds & Honest Bill Reconciliation
- **Range propagation:** Rather than outputting a false-precision scalar, the fallback propagates realistic duty-cycle and usage-duration uncertainty ($\pm 20\%$ to $\pm 40\%$ depending on whether user entered exact ratings and hours) into $[\hat{E}^{\text{low}}_{h,a,m}, \hat{E}^{\text{med}}_{h,a,m}, \hat{E}^{\text{high}}_{h,a,m}]$.
- **No forced bill-matching distortion:** When an actual bill total $E^{\text{total}}_{h,m}$ is also supplied:
  - If $\sum_a \hat{E}^{\text{med}}_{h,a,m} \le E^{\text{total}}_{h,m}$, the remainder $E^{\text{unknown}}_{h,m} = E^{\text{total}}_{h,m} - \sum_a \hat{E}^{\text{med}}_{h,a,m}$ is reported honestly as **`Unknown / Unmonitored Loads`** (lighting, chargers, mixer-grinders, inverter losses, undeclared appliances).
  - If $\sum_a \hat{E}^{\text{med}}_{h,a,m} > E^{\text{total}}_{h,m}$ (user overestimated usage hours or ratings), HYPOTHEX surfaces an explicit **over-estimation diagnostic warning** prompting profile refinement, rather than silently distorting arbitrary appliances.

---

## 3. Independent Candidate Algorithm Suite (Engine 2)

All six models below will be implemented under `src/estimator/` and evaluated **independently** on identical household splits and constraints before any combination is ever considered:

| # | Model Name | Category | Core Mechanism |
| ---: | --- | --- | --- |
| **B0** | **Simple Average Baseline** | Trivial Reference | Predicts training-set mean monthly kWh of appliance $a$ for every household owning appliance $a$ (`0` if unowned). |
| **B1** | **Physics-Based Fallback** | Domain Prior | Bottom-up wattage × efficiency × duty-cycle × usage-duration model (Section 2). |
| **M1** | **Neighbourhood KNN** | Paper 4 | Appliance-specific feature selection + normalized distance lookup over $K$ reference homes. |
| **M2** | **Feature-Guided NMF** | Paper 5 | Per-appliance non-negative ALS matrix completion $\mathbf{X}_i \approx \mathbf{A}_i \mathbf{B}_i + \mathbf{D}\boldsymbol{\theta}^T$ over observed mask $\Omega_i$. |
| **M3** | **Standard Tensor Factorisation (STF)** | Paper 6 Ablation | Non-negative PARAFAC ($\mathbf{H}, \mathbf{A}, \mathbf{S}$) trained **solely** on target-region reference homes (no transfer). |
| **M4** | **Transferable Tensor Factorisation (TTF)** | Paper 6 | Non-negative PARAFAC transferring compatible source-region appliance factors $\mathbf{A}^{\text{src}}$ into target-region adaptation with projected Adagrad. |

### Mandatory Hard Constraints Across Every Candidate
1. **Non-Negativity:** $\hat{E}_{h,a,m} \ge 0$ strictly enforced for every household, appliance, and month.
2. **Appliance Ownership Masking:** If household profile confirms $\text{owned}_{h,a} = 0$, force $\hat{E}_{h,a,m} = 0$ (never hallucinate AC energy in a home with no AC).
3. **Unknown / Unmonitored Preservation:** Always output $\hat{E}_{h,\text{unknown},m} = \max\!\left(0,\; E^{\text{total}}_{h,m} - \sum_{a \in \mathcal{A}_{\text{supported}}} \hat{E}_{h,a,m}\right)$ and track an explicit **Over-Allocation Rate** ($\sum_a \hat{E}_{h,a,m} > E^{\text{total}}_{h,m}$) as a physical-consistency metric rather than rescaling predictions to mask error.
4. **Price Independence:** Zero tariff rates, bill rupee totals, or FAC values are ever fed as model features.

---

## 4. Tariff Engine Decoupling Contract

Engine 2 returns a strictly physical JSON/dataclass payload to the decoupled Tariff Engine (`src/tariff/`):

```text
Engine 2 Output (Physical Only):
  household_id, billing_period_start, billing_period_end,
  observed_total_kwh (optional),
  appliances: [{name, kwh_med, kwh_low, kwh_high, provenance_tag}],
  unknown_residual_kwh, over_allocation_flag

Tariff Engine Input (Regulatory & Pricing Only):
  provider_id ("MSEDCL" | "BEST" | "AEML" | "TPC-D"),
  tariff_category ("LT-I(B)" | "LT-I(A)"),
  phase_type ("1-phase" | "3-phase"),
  tariff_order_version (e.g., "MERC_MYT_2025_26_Case75"),
  monthly_fac_rate_inr_per_kwh,
  electricity_duty_pct (e.g., 16.0%)

Tariff Engine Output (Financial):
  reconciled_bill_inr (energy_slabs + fixed + wheeling + fac + ed),
  per_appliance_proportional_inr (average-rate share of variable bill),
  per_appliance_marginal_savings_inr (exact telescopic slab impact)
```

---

## 5. Fair & Rigorous Evaluation Strategy

### 5.1 Leakage-Free Splitting Protocols
1. **Household-Level Separation (Mandatory Primary Protocol):** Split **entire households** cleanly into `Train / Validation / Test` (e.g., 5-fold cross-validation by `household_id` on small cohorts like `eMARC` [~42–115 homes] and `PRECON` [42 homes], or 60/20/20 stratified by city/AC-ownership on larger cohorts). A test household's appliance submeter labels NEVER enter training, hyperparameter selection, or feature scaling.
2. **Temporal Validation (Forward-Time Split):** Within multi-year datasets (`eMARC` 2018–2020, `IDEAL` 2016–2018, `REFIT` 2013–2015), train on Year 1 and evaluate on held-out Year 2 months to verify resilience to year-over-year weather shifts (e.g., hotter summer).
3. **Cross-Region Transfer Validation:**
   - **Benchmark Reproduction Track (Papers 4–6 verification):** `Dataport Austin` ↔ `Dataport NY / CA` (if academic access is obtained) and `REFIT (Loughborough)` ↔ `IDEAL (Edinburgh)` (fully open `CC BY 4.0`).
   - **Maharashtra Adaptation Track (Primary Product Target):** `PRECON (Lahore, South Asia)` → `Prayas eMARC (Pune/Aurangabad, Maharashtra)` (and `IDEAL` → `eMARC` for compatible `fridge` / `washer` only), sweeping the number of target-region Maharashtra reference homes ($k_{\text{ref}} \in \{5, 10, 20, 30, \text{all-train}\}$) to plot sample-efficiency curves!

### 5.2 Quantitative Evaluation Metrics
Report **per-appliance** AND **macro/energy-weighted aggregate** metrics (never a single blended average that hides failure on high-energy ACs!):

1. **Appliance-Wise MAE (`kWh/month`):**
   $$\text{MAE}_a = \frac{1}{|\mathcal{V}_a|} \sum_{(h,m) \in \mathcal{V}_a} \left| \hat{E}_{h,a,m} - E_{h,a,m} \right|$$
2. **Appliance-Wise RMSE (`kWh/month`):**
   $$\text{RMSE}_a = \sqrt{\frac{1}{|\mathcal{V}_a|} \sum_{(h,m) \in \mathcal{V}_a} \left( \hat{E}_{h,a,m} - E_{h,a,m} \right)^2}$$
3. **Percentage-of-Total-Energy Assignment Error (PIE / Share Error, `%`):**
   $$\text{ShareErr}_a = \frac{1}{|\mathcal{V}_a|} \sum_{(h,m) \in \mathcal{V}_a} \frac{\left| \hat{E}_{h,a,m} - E_{h,a,m} \right|}{E^{\text{total}}_{h,m}} \times 100\%$$
   Measures directly how accurately HYPOTHEX tells a household what percentage of its electricity bill goes to appliance $a$.
4. **Physical Consistency Rate (`%`):** Fraction of household-months satisfying $\hat{E}_{h,a,m} \ge 0$, zero unowned-appliance predictions, and $\sum_a \hat{E}_{h,a,m} \le E^{\text{total}}_{h,m} \times 1.05$.

### 5.3 Cold-Start Ablation Protocol (`n = 0, 1, 3, 6, 12` Months + Daily)
For every held-out test household, mask its aggregate input history down to exactly $n \in \{0, 1, 3, 6, 12\}$ months (averaging over multiple calendar starting months—e.g., onboarding in peak summer May vs. mild November—to expose seasonal cold-start sensitivity!) and plot MAE & ShareErr vs. $n$ for all six models (`B0`, `B1`, `M1–M4`). Also evaluate `Regime 5` (14-day & 30-day daily meter deltas + temperature) on `eMARC` and `PRECON`.

### 5.4 Uncertainty Estimation & Calibration
- Produce empirical prediction intervals $[\hat{E}^{\text{low}}, \hat{E}^{\text{high}}]$ (e.g., via split conformal prediction on household validation residuals, quantile neighbour spreads for KNN, and bootstrap/seed ensembles for NMF/TTF).
- Evaluate **Prediction Interval Coverage Probability (PICP)** at nominal `80%` and `90%` levels (empirical coverage should match nominal coverage within `±5%`) alongside **Mean Prediction Interval Width (MPIW, kWh)** so intervals are neither overconfident nor trivially wide.

### 5.5 Mandatory Negative-Transfer Detection Protocol
Cross-region transfer (`TTF`) is **only accepted** for a given `(source_region, target_region, appliance)` pair if it passes a formal negative-transfer gate on held-out target-region validation households:

$$\Delta_{\text{transfer}}(a) = \text{MAE}^{\text{val}}_{\text{TTF}}(a) - \min\!\left(\text{MAE}^{\text{val}}_{\text{STF}}(a),\; \text{MAE}^{\text{val}}_{\text{NMF}}(a),\; \text{MAE}^{\text{val}}_{\text{Physics}}(a)\right)$$

- If $\Delta_{\text{transfer}}(a) < 0$ (statistically verified via paired bootstrap / Wilcoxon signed-rank test across held-out households): **Positive Transfer confirmed** → retain transferred $\mathbf{A}^{\text{src}}_a$.
- If $\Delta_{\text{transfer}}(a) \ge 0$: **Negative Transfer detected** → automatically disable source transfer for appliance $a$ and fall back to target-only STF/NMF or calibrated Physics Fallback, logging the negative-transfer finding transparently.
