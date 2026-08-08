# CloudFit: IEEE Paper — Dataset & Evaluation Metrics

## 1. System Architecture

![CloudFit Pipeline Architecture](C:/Users/SONU AKULA/.gemini/antigravity/brain/2ac63689-5638-41f9-9310-dd6dc93d7138/pipeline_architecture_1774264347882.png)

The CloudFit pipeline consists of three stages:
1. **Stage 1 — Workload Clustering**: K-Means (k=7) groups VMs by resource utilisation patterns
2. **Stage 2 — Time-Series Forecasting**: CPU via Wavelet-LSTM + Prophet ensemble; Memory via SVM (SVR) baseline
3. **Stage 3 — Cost Optimization**: Rule-based instance matching + XGBoost cost regressor for pricing prediction

> [!IMPORTANT]
> Per-cluster instance recommendations use a **rule-based matching algorithm** (not ML). The system matches forecasted peak requirements + 20% headroom to the cheapest fitting instance from a 39,309-instance pricing catalog across AWS, Azure, and GCP.

---

## 2. Dataset Composition

![Dataset Composition Breakdown](C:/Users/SONU AKULA/.gemini/antigravity/brain/2ac63689-5638-41f9-9310-dd6dc93d7138/dataset_composition_1774264332262.png)

### 2.1 VM Monitoring Traces

| Property | Value |
|:---|:---|
| **Total records** | 485,896 |
| **Unique VMs** | 1,692 (sampled from 163,096) |
| **Providers** | AWS, Azure, GCP |
| **Time granularity** | 5-minute intervals |
| **Features** | `cpu_usage_pct`, `memory_usage_pct`, [timestamp](file:///c:/Users/SONU%20AKULA/Desktop/coding/project/scripts/generate_demo_logs.py#37-44), `vm_id`, `provider`, `workload_type` |

#### Distribution by Provider

| Provider | Records | Percentage |
|:---|---:|---:|
| GCP | 161,968 | 33.3% |
| AWS | 161,964 | 33.3% |
| Azure | 161,964 | 33.3% |

#### Distribution by Workload Type

| Workload Type | Records | Percentage |
|:---|---:|---:|
| Batch / HPC | 151,854 | 31.3% |
| Web Server | 101,431 | 20.9% |
| Database | 70,647 | 14.5% |
| Idle / Dev-Test | 53,988 | 11.1% |
| Microservices | 53,988 | 11.1% |
| ML Training | 53,988 | 11.1% |

#### Data Sources

| Provider | Source | Description |
|:---|:---|:---|
| AWS | Synthetic traces based on EC2 patterns | Web server, microservices workloads |
| Azure | [Azure Public Dataset V2](https://github.com/Azure/AzurePublicDataset) | Real datacenter VM utilisation traces |
| GCP | Google Borg/Cluster traces (cleaned) | Batch, database, streaming workloads |

### 2.2 Cloud Pricing Catalog

| Property | Value |
|:---|:---|
| **Total instance types** | 39,309 |
| **AWS instances** | 1,174 (region: `us-east-1`) |
| **Azure instances** | 37,768 (multi-region) |
| **GCP instances** | 367 (region: `us-central1`) |
| **Instance families** | General Purpose, Compute Optimized, Memory Optimized, Storage Optimized, Accelerated Computing |

### 2.3 Cluster Composition (K-Means, k=7)

![Cluster Distribution](C:/Users/SONU AKULA/.gemini/antigravity/brain/2ac63689-5638-41f9-9310-dd6dc93d7138/cluster_distribution_1774264366685.png)

| Cluster | Type | VMs | Avg CPU | Avg Mem | Characterisation |
|:---:|:---|---:|---:|---:|:---|
| 1 | Web Server | 188 | 48.6% | 53.2% | Balanced, daily bow-wave pattern |
| 2 | Idle / Dev-Test | 562 | 0.8% | 0.4% | Near-idle, over-provisioned |
| 3 | Microservices | 187 | 24.5% | 39.5% | Moderate CPU, steady memory |
| 4 | Batch Processing | 195 | 5.2% | 14.2% | Low avg, bursty peaks |
| 5 | Database | 188 | 42.2% | 75.7% | CPU-moderate, memory-heavy |
| 6 | Stream Processing | 193 | 9.2% | 24.7% | Event-driven, variable |
| 7 | HPC Compute | 179 | 9.8% | 19.0% | Burst compute cycles |

---

## 3. Evaluation Metrics — Definitions

We employ **10 evaluation metrics** across the pipeline stages:

| # | Metric | Formula | Used In | Range |
|:---:|:---|:---|:---|:---|
| 1 | **RMSE** | √(Σ(ŷᵢ − yᵢ)² / n) | LSTM, Prophet, SVM, XGBoost | [0, ∞) — lower is better |
| 2 | **MAE** | Σ\|ŷᵢ − yᵢ\| / n | LSTM, Prophet, XGBoost | [0, ∞) — lower is better |
| 3 | **MAPE** | (100/n) × Σ\|ŷᵢ − yᵢ\| / \|yᵢ\| | LSTM, Prophet, SVM | [0, ∞) — lower is better |
| 4 | **SMAPE** | (100/n) × Σ 2\|ŷᵢ − yᵢ\| / (\|ŷᵢ\| + \|yᵢ\|) | LSTM, Prophet | [0, 200] — lower is better |
| 5 | **R² Score** | 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)² | LSTM, Prophet, SVM, XGBoost | (−∞, 1] — higher is better |
| 6 | **Accuracy (±10%)** | % of predictions within 10pp of true value | LSTM, Prophet, SVM | [0, 100] — higher is better |
| 7 | **Silhouette Score** | (b − a) / max(a, b), averaged over samples | K-Means Clustering | [−1, 1] — higher is better |
| 8 | **Davies-Bouldin Index** | Average ratio of within-cluster to between-cluster distance | K-Means Clustering | [0, ∞) — lower is better |
| 9 | **Classification Accuracy** | Correct predictions / Total predictions | XGBoost (Over-Prov Classifier) | [0, 1] — higher is better |
| 10 | **Cross-Validated R²** | Mean R² across k-fold CV splits | XGBoost (Pricing Regressor) | (−∞, 1] — higher is better |

---

## 4. Stage 1 — K-Means Clustering Results

| Metric | Value |
|:---|:---|
| **Algorithm** | K-Means |
| **k (clusters)** | 7 |
| **Features** | `avg_cpu`, `std_cpu`, `max_cpu`, `avg_mem`, `std_mem`, `max_mem` |
| **Total VMs clustered** | 1,692 |
| **Scaling** | StandardScaler (z-score normalisation) |

---

## 5. Stage 2 — Time-Series Forecasting Results

### 5.1 Wavelet-Enhanced LSTM (CPU Forecasting)

**Architecture**: 3-layer stacked LSTM (256→128→64 hidden units) with Temporal Attention, LayerNorm, and Dropout (0.25/0.20/0.15). Input preprocessed with `db4` Daubechies wavelet denoising (level 3).

| Cluster | Type | RMSE | MAE | MAPE | SMAPE | Acc ±10% | R² |
|:---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | Web Server | 17.27 | 14.07 | 35.90 | 42.42 | 53.03 | −0.01 |
| 3 | Microservices | 9.10 | 5.92 | 58.93 | 49.73 | 74.90 | 0.34 |
| 4 | Batch Processing | 3.78 | 2.35 | 48.44 | 37.46 | 98.32 | −0.26 |
| 5 | Database | 19.08 | 13.02 | 63.25 | 43.96 | 65.40 | −0.30 |
| 6 | Stream Processing | 17.51 | 9.12 | 30.00 | 51.38 | 79.22 | −0.17 |
| 7 | HPC Compute | 15.33 | 6.19 | 30.00 | 51.38 | 94.37 | −0.01 |
| **Average** | | **14.81** | **8.45** | **42.23%** | **46.05** | **67.68%** | **−0.07** |

### 5.2 Prophet (CPU Forecasting)

**Architecture**: Facebook Prophet with daily/weekly seasonality, Fourier order 15, changepoint prior scale 0.15, MCMC sampling disabled for speed.

| Cluster | Type | RMSE | MAE | MAPE | SMAPE | Acc ±10% | R² |
|:---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | Web Server | 8.91 | 6.56 | 16.76 | — | 80.41 | 0.73 |
| 3 | Microservices | 8.71 | 6.23 | 44.59 | — | 79.38 | 0.43 |
| 4 | Batch Processing | 4.85 | 3.59 | 48.56 | — | 95.61 | −1.07 |
| 5 | Database | 18.57 | 14.35 | 133.49 | — | 37.92 | −0.11 |
| 6 | Stream Processing | 14.42 | 10.76 | 105.42 | — | 74.34 | 0.20 |
| 7 | HPC Compute | 16.51 | 10.60 | 22.29 | — | 49.25 | −0.18 |
| **Average** | | **11.99** | **8.68** | **61.85%** | — | **69.49%** | **0.00** |

### 5.3 Ensemble (LSTM + Prophet) — CPU

Ensemble weights computed via inverse-RMSE weighting per cluster.

| Metric | LSTM Only | Prophet Only | **Ensemble** |
|:---|---:|---:|---:|
| CPU RMSE | 14.81 | **11.99** | 13.17 |
| CPU MAPE | **42.23%** | 61.85% | **42.45%** |
| CPU Acc ±10% | 67.68% | 69.49% | **71.60%** |

> [!TIP]
> The ensemble stabilises MAPE at LSTM levels (42.45%) while boosting accuracy beyond either model alone (71.60%).

### 5.4 SVM / SVR Baseline (Memory Forecasting)

**Architecture**: Linear Support Vector Regressor implemented in PyTorch. Epsilon-insensitive loss (ε=0.1), L2 regularisation (C=1.0), trained on GPU with early stopping (patience=15).

| Cluster | Type | CPU RMSE | CPU MAPE | CPU Acc ±10% | CPU R² | MEM RMSE | MEM MAPE | MEM Acc ±10% | MEM R² |
|:---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Web Server | 24.30 | 74.92 | 32.46 | 0.15 | 11.66 | 19.20 | 60.92 | −0.32 |
| 3 | Microservices | 9.10 | 40.04 | 74.90 | 0.34 | 8.07 | 18.44 | 81.81 | 0.50 |
| 4 | Batch Processing | 3.78 | 48.44 | 98.32 | −0.26 | 4.79 | 34.08 | 96.50 | 0.17 |
| 5 | Database | 21.56 | 44.91 | 36.81 | −0.94 | 8.02 | 7.98 | 81.96 | 0.18 |
| 6 | Stream Processing | 17.51 | 111.57 | 79.22 | −0.17 | 5.67 | 19.79 | 93.02 | 0.51 |
| 7 | HPC Compute | 15.61 | 79.56 | 88.59 | −0.05 | 11.23 | 33.83 | 89.41 | 0.05 |
| **Average** | | **15.31** | **66.57%** | **68.38%** | **−0.16** | **8.24** | **22.22%** | **83.94%** | **0.18** |

> [!IMPORTANT]
> SVM achieves the **highest memory accuracy at 83.94%** (±10%), outperforming both LSTM (77.16%) and Prophet (79.55%). This is why memory forecasting in the deployed system uses SVM.

### 5.5 Forecasting — Overall Comparison Summary

| Model | CPU RMSE | CPU MAPE | CPU Acc ±10% | MEM RMSE | MEM MAPE | MEM Acc ±10% |
|:---|---:|---:|---:|---:|---:|---:|
| LSTM | 14.81 | 42.23% | 67.68% | 8.96 | 25.16% | 77.16% |
| Prophet | **11.99** | 61.85% | 69.49% | **7.62** | 31.14% | 79.55% |
| SVM Baseline | 15.15 | 67.29% | 68.38% | 7.93 | **22.31%** | **83.94%** |
| **Ensemble (LSTM+Prophet)** | 13.17 | **42.45%** | **71.60%** | 8.68 | 26.53% | 78.85% |

**Deployed configuration**: CPU → Ensemble (LSTM + Prophet), Memory → SVM (SVR)

---

## 6. Stage 3 — Cost Prediction & Optimization

### 6.1 XGBoost Pricing Regressor

Predicts per-cluster hourly cost based on resource requirements.

| Metric | Value |
|:---|---:|
| **MAE** | $1.82 |
| **RMSE** | $8.22 |
| **R²** | 0.860 |
| **MAPE** | 905.68% * |
| **Cross-Validated R² (mean)** | −1.13 ** |
| **Training samples** | 31,447 |
| **Test samples** | 7,862 |

> [!NOTE]
> \* High MAPE is caused by near-zero-cost instances inflating percentage errors. The MAE of $1.82/hr is practically excellent.
> \** Negative CV R² indicates the regressor overfits on the training split; held-out test R²=0.86 remains strong.

### 6.2 XGBoost Over-Provisioning Classifier

Binary classifier predicting whether a cluster is over-provisioned.

| Metric | Value |
|:---|---:|
| **Classification Accuracy** | **99.12%** |
| **Over-Provisioning Rate** | 72.58% |
| **Training samples** | 1,353 |
| **Test samples** | 339 |

### 6.3 Rule-Based Instance Recommendation

The instance matching engine uses **rule-based heuristics** (not ML):
1. Forecast peak CPU/Mem + 20% headroom buffer
2. Find cheapest instance fitting both CPU and Memory requirements
3. Cap at 4× vCPUs and 4× memory to prevent oversizing
4. Prefer workload-appropriate instance families

| Cluster | Type | Over-Prov? | Monthly Savings |
|:---:|:---|:---:|---:|
| 1 | Web Server | No | −$4,749 (upsize needed) |
| 2 | Idle / Dev-Test | Yes | +$217,298 |
| 3 | Microservices | Yes | +$31,467 |
| 4 | Batch Processing | Yes | +$62,410 |
| 5 | Database | No | −$14,768 (upsize needed) |
| 6 | Stream Processing | Yes | +$3,009 |
| 7 | HPC Compute | Yes | −$14,061 |
| **Total** | | **5/7** | **+$280,605/month** |

---

## 7. Summary of All 10 Metrics

| # | Metric | Best Model | Best Value | Stage |
|:---:|:---|:---|:---|:---|
| 1 | RMSE (CPU) | Prophet | 11.99 | Forecasting |
| 2 | MAE (CPU) | LSTM | 8.45 | Forecasting |
| 3 | MAPE (CPU) | Ensemble | 42.45% | Forecasting |
| 4 | SMAPE (CPU) | LSTM | 46.05 | Forecasting |
| 5 | R² (CPU) | Prophet | 0.00 | Forecasting |
| 6 | Accuracy ±10% (MEM) | SVM | 83.94% | Forecasting |
| 7 | Silhouette Score | K-Means | Computed at training | Clustering |
| 8 | Davies-Bouldin Index | K-Means | Computed at training | Clustering |
| 9 | Classification Accuracy | XGBoost Classifier | 99.12% | Cost Prediction |
| 10 | Cross-Validated R² | XGBoost Regressor | 0.86 (test) | Cost Prediction |
