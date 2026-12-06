# HYPOTHEX — Research Analysis

> Research-driven electricity consumption intelligence for Indian households.
>
> **Status:** Phase 1 — conceptual literature review completed (3/3 papers). Dataset audit, baseline reproduction, training and experimental validation are pending. No model performance results are claimed.

## 1. Problem statement

A household electricity meter measures combined electrical demand, but ordinarily does not reveal the contribution of each appliance. Installing a separate meter for every appliance increases hardware requirements. HYPOTHEX aims to estimate the power consumption of individual appliances from a single stream of aggregate household power measurements using deep learning.

**Non-Intrusive Load Monitoring (NILM)** is the approach of estimating appliance-level loads from aggregate measurements without dedicated appliance meters during inference. **Energy disaggregation** is the underlying task of separating the combined signal into estimated individual loads.

At time `t`, the aggregate active power (in watts) can be represented as:

```text
P_total(t) = P_1(t) + P_2(t) + ... + P_n(t) + residual(t)
```

The residual includes unmonitored appliances and measurement discrepancies. The aim is to estimate the known target appliance loads, not to assume every watt can be attributed reliably.

## 2. Paper 1 — Sequence-to-Point Learning

**Reference:** Chaoyun Zhang, Mingjun Zhong, Zongzuo Wang, Nigel Goddard and Charles Sutton. *Sequence-to-Point Learning with Neural Networks for Non-Intrusive Load Monitoring*. AAAI, 2018. [Paper](https://arxiv.org/abs/1612.09106) · [Authors' implementation](https://github.com/MingjunZhong/NeuralNetNilm)

### What we learned

- A supervised neural network can estimate appliance power using a window of aggregate household power readings.
- A one-dimensional convolutional neural network (1D CNN) learns local signal features, including switching transitions, fluctuations and recurring electrical signatures. These features are learned from examples rather than hard-coded appliance rules.
- Sequence-to-Point (S2P) is a prediction formulation, not a separate type of neural network. The paper's CNN maps a window of 599 aggregate readings to a single appliance's power at the midpoint.
- During training, the input is an aggregate power window and the label is the measured power of the target appliance at its centre. At inference, only the aggregate window is required.

### Simplified example

| Time | Aggregate power (W) | Refrigerator (W) | Kettle (W) | Other (W) |
| --- | ---: | ---: | ---: | ---: |
| T1 | 100 | 0 | 0 | 100 |
| T2 | 300 | 200 | 0 | 100 |
| T3 | 1800 | 200 | 1500 | 100 |
| T4 | 1800 | 200 | 1500 | 100 |
| T5 | 300 | 200 | 0 | 100 |

These are synthetic examples for explanation, not rows from a published dataset.

For a five-sample input `[100, 300, 1800, 1800, 300]`, a refrigerator model would learn to predict `200 W` at T3. During deployment, individual appliance readings are not supplied to the model. The original formulation uses one target appliance per trained model.

### Limitations relevant to HYPOTHEX

- Separate target-appliance models can increase training, storage and inference costs as the number of appliances grows.
- A centred window requires measurements after the prediction timestamp, creating a look-ahead delay in streaming applications. With 599 samples, the midpoint requires 299 subsequent samples.
- A model can confuse appliances with similar electrical signatures or operating patterns.

**Project decision:** Reproduce the original S2P CNN as a baseline. Its results will provide a reference against which the later architectures can be compared.

## 3. Paper 2 — Contextual Sequence-to-Point Deep Learning

**Reference:** *Contextual Sequence-to-Point Deep Learning for Household Energy Disaggregation*. IEEE Access, 2023. [Paper](https://doi.org/10.1109/ACCESS.2023.3297552)

### What we learned

The paper investigates convolutional and GRU-based models, shared-parameter multi-target learning, alignment of electricity data and endpoint regression. It evaluates alternatives to the original single-target midpoint formulation.

**Multi-target learning:** A shared model can predict multiple appliance loads using a common representation. This can reduce duplicated computation, although its accuracy and efficiency must be measured.

**GRU (Gated Recurrent Unit):** A recurrent neural network component that uses gates to retain or update information over successive time steps. This can help model the order and duration of appliance operating states, such as a washing machine's changing cycles.

**Sequence-to-Point endpoint prediction (S2Pe):** Instead of predicting the centre of the input window, predict the final timestamp using current and previous measurements.

| Formulation | Input | Target | Future readings relative to target |
| --- | --- | --- | --- |
| Midpoint S2P | T1–T5 | T3 | T4 and T5 required |
| Endpoint S2Pe | T1–T5 | T5 | Not required |

Endpoint prediction removes the look-ahead requirement; it does not remove meter sampling, buffering or processing latency.

### Project decision

Use shared multi-target endpoint prediction for the proposed streaming model. First implement CNN and GRU variants separately as comparison models. Then test a hybrid CNN–GRU architecture: convolution layers extract local features, and the GRU processes their temporal sequence.

The hybrid is a HYPOTHEX experiment inspired by the paper, not a claim that the paper proposed this exact combination or that the combination guarantees improved performance.

## 4. Paper 3 — Transfer Learning and Attention

**Reference:** *Nonintrusive Residential Electricity Load Decomposition Based on Transfer Learning*. Sustainability, 13(12), 6546, 2021. [Paper](https://doi.org/10.3390/su13126546)

### What we learned

The paper investigates transferability across REFIT, UK-DALE and REDD and evaluates an attention-based approach using Time2Vector embeddings rather than recurrent layers. Its comparison shows that transferring knowledge can be useful, but fine-tuning can also overfit; gains are not universal.

**Transfer learning** is the broader strategy of reusing knowledge from a trained model in a related domain. **Fine-tuning** is a transfer-learning technique that updates some or all pretrained weights using new data.

Example: learn compatible refrigerator signatures from international data, then adapt the model using labelled Indian refrigerator measurements. The adapted model must be evaluated on data withheld from fine-tuning.

**Attention** learns how much weight to assign to different temporal features or representations. A transition from 101 W to 201 W could be informative, but attention is not a fixed spike detector. The model may also find duration, recurring cycles or switch-off events useful. Attention weights alone do not prove the cause of a prediction.

### Project decision

Evaluate attention on top of the proposed CNN–GRU encoder and compare training from scratch with direct transfer and fine-tuning. The proposed combination is not a reproduction of Paper 3. The cited paper does not establish generalisation to Indian homes; that is a project research objective.

## 5. Synthesis of the three papers

| Paper | Core contribution studied | HYPOTHEX takeaway |
| --- | --- | --- |
| 1 | Appliance-specific S2P CNN | Sensor-free-at-inference NILM baseline |
| 2 | Shared learning, CNN/GRU alternatives and endpoint regression | Multi-appliance prediction without look-ahead |
| 3 | Attention and cross-dataset transfer | Learn relevant temporal features and investigate adaptation |

### Proposed research hypothesis

Can a shared CNN–GRU–Attention model with endpoint regression and transfer learning improve appliance-level disaggregation on Indian household electricity data compared with simpler NILM baselines, while maintaining practical inference latency?

This is a hypothesis to test, not an established result or a claim of world-first novelty.

### Candidate architecture

```mermaid
flowchart TD
    A[Timestamped aggregate household power] --> B[Preprocessing and causal sliding window]
    B --> C[1D CNN: local electrical features]
    C --> D[GRU: temporal relationships]
    D --> E[Attention: weighted temporal representation]
    E --> F[Multi-target endpoint regression]
    F --> G[Estimated appliance power and unknown residual]
    G --> H[Energy analytics and anomaly detection]
    H --> I[Dashboard and RAG-assisted explanations]
```

The CNN retains a temporal feature dimension for the GRU. Attention operates only on the available input window; future samples are not used at deployment. The final regression head estimates non-negative power values for supported appliance categories. Energy consistency and unknown-load handling are proposed safeguards to evaluate.

Transfer learning is a training strategy applied to this architecture, not an extra inference layer.

## 6. Dataset strategy

Prioritise Indian household relevance, with compatible international datasets for baselines and pretraining.

| Dataset | Intended role | Source |
| --- | --- | --- |
| iAWE | Indian adaptation and evaluation | [Official dataset](https://iawe.github.io/) |
| UK-DALE | Baseline reproduction and compatible source training | [Dataset paper](https://www.nature.com/articles/sdata20157) |
| REFIT | Additional source training and household-level evaluation | [Dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5315495/) |
| IEDL | Candidate supplementary Indian data; access and labels to verify | [Dataset paper](https://www.sciencedirect.com/science/article/pii/S2352484722009830) |

Desired appliance coverage: air conditioners, refrigerators, ceiling fans, lights, washing machines, water geysers, electric ovens/microwaves, televisions, kettles, irons, water pumps and induction cooktops. This is a target list, not verified coverage. Oven and microwave are distinct appliance categories and should not be silently treated as equivalent.

The iAWE dataset covers one Indian home over 73 days; it cannot alone demonstrate generalisation across Indian households. Some desired appliances may lack individually labelled channels. Additional suitable data or properly authorised measurements may be needed.

Before training:

1. Audit access, licences, measurement units, appliance channels, household identifiers and sampling frequency.
2. Align aggregate and appliance readings within each household; do not join unrelated homes by timestamp.
3. Handle gaps and missing target labels without treating missing readings as zero.
4. Split data chronologically and by household where possible before generating windows. Fit preprocessing only on training data; prevent overlapping windows from leaking across splits.
5. Select common appliance categories and compatible sampling intervals for transfer experiments.

## 7. Evaluation plan

| Experiment | Purpose |
| --- | --- |
| Per-appliance midpoint CNN | Reproduce Paper 1 baseline |
| Shared endpoint CNN | Isolate effects of shared learning and endpoint formulation using matched controls |
| Endpoint GRU | Compare recurrent and convolutional approaches |
| Endpoint CNN–GRU | Test the hybrid encoder |
| Endpoint CNN–GRU–Attention | Ablation of attention contribution |
| Source-only vs scratch vs fine-tuned | Evaluate the benefit of transfer on held-out target data |

Where feasible, use matched sampling, target appliances, splits and comparable tuning budgets. Separate the impact of endpoint versus midpoint prediction from the impact of multi-target learning. Report per-appliance and aggregate metrics, not only an average.

Planned metrics: mean absolute error (W), RMSE (W), appliance ON/OFF precision, recall and F1 using defined thresholds, total energy estimation error (kWh), inference latency and model size. Use the correct sampling interval to convert predicted power into energy. For constant intervals, `energy_kWh = sum(power_W * interval_seconds) / 3,600,000`.

No model training, measured accuracy or comparative performance is reported yet.

## 8. Additional product intelligence (planned)

- **Anomaly detection:** Flag unusual appliance usage relative to appropriate historical baselines. A flag is not proof of a hardware fault.
- **Forecasting:** Estimate future energy consumption and costs with uncertainty; distinct from NILM.
- **LLM (Large Language Model):** Explain measured and estimated results in understandable language.
- **RAG (Retrieval-Augmented Generation):** Retrieve relevant verified manuals, energy-efficiency guidance and research to support explanations and recommendations. Numerical consumption values must come from the model or deterministic calculations, not be invented by the LLM.
- **Real-world monitoring:** Use timestamped aggregate readings from a compatible meter. Replay historical data for the initial software prototype; a monthly electricity bill alone is insufficient for reliable disaggregation. Any physical installation must be handled safely by qualified personnel.

These features are proposed product extensions, not contributions attributed to the three reviewed papers.

## 9. Research progress and next steps

- [x] Understand NILM and energy disaggregation.
- [x] Conceptually analyse Paper 1: CNN and midpoint prediction.
- [x] Conceptually analyse Paper 2: GRU, shared learning and endpoint prediction.
- [x] Conceptually analyse Paper 3: attention and transfer learning.
- [x] Define the proposed architecture and research hypothesis.
- [ ] Audit exact paper architectures, hyperparameters, loss functions and reported experiments.
- [ ] Verify dataset licences and target appliance coverage.
- [ ] Download datasets and perform exploratory data analysis (EDA).
- [ ] Reproduce baselines and train the proposed models.
- [ ] Evaluate transfer learning and conduct ablation experiments.
- [ ] Build the energy analytics and RAG application.
- [ ] Validate and document limitations and reproducibility.

**Next milestone: dataset selection and EDA, followed by baseline reproduction.**
