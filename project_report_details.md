# CloudFit: Project Report Content & Knowledge Base

This document provides in-depth technical details for each section of the project report. You can use this as a reference or feed it into another AI to generate the full textual content for your report.

---

## 0. Project Overview
- **Project Title:** CloudFit – Wavelet-Enhanced Hybrid ML Framework for Multi-Cloud Workload Optimization.
- **Providers Covered:** AWS, Azure, and Google Cloud Platform (GCP).
- **Core Technologies:** PyTorch (LSTM), Facebook Prophet, PyWavelets (DWT), XGBoost (Cost Estimation), Streamlit (Frontend), Python.

---

## CHAPTER 1: INTRODUCTION

### 1.1 Introduction to Project
Cloud computing has revolutionized digital infrastructure, but it has introduced "Cloud Waste"—billions of dollars lost to over-provisioned and idle resources. **CloudFit** is an intelligent orchestration layer that uses deep learning to predict future workload demands (CPU/Memory) and automatically maps them to the most cost-effective instance types across global cloud regions.

### 1.2 Problem Statement and Description
Organizations struggle to match dynamic application workloads with static cloud instance types. Manual scaling is often too slow or too conservative (over-provisioning), leading to excessive costs.
- **Challenge:** High-frequency "noise" in cloud traces makes standard forecasting models inaccurate.
- **Need:** A system that filters noise, captures long-term seasonality, and maps requirements to a unified cross-provider pricing catalog.

### 1.3 Motivation
The primary motivation is to bridge the gap between **Performance** and **Cost**. By using a hybrid model (LSTM for complex patterns + Prophet for seasonality), we achieve high-precision forecasting that allows for aggressive yet safe down-scaling and spot-instance utilization.

### 1.4 Sustainable Development Goal (SDG) of the Project
- **SDG 9: Industry, Innovation, and Infrastructure:** Enhancing resource-use efficiency and greater adoption of clean and environmentally sound technologies.
- **SDG 12: Responsible Consumption and Production:** Minimizing energy waste in data centers by optimizing server utilization.

---

## CHAPTER 2: LITERATURE SURVEY

### 2.1 Overview of the Research Area
Research in cloud resource management focuses on Time Series Analysis. Recent trends involve moving from univariate predictions (CPU only) to multivariate models that consider the correlation between CPU, Memory, and Disk I/O.

### 2.2 Existing Models and Frameworks
- **Traditional:** ARIMA, Triple Exponential Smoothing (Holt-Winters). Good for linear trends but fail with bursty cloud workloads.
- **Deep Learning:** Vanilla RNNs and GRUs. Suffer from vanishing gradients and struggle with long-term 7-day patterns.

### 2.3 Limitations Identified (Research Gaps)
1. **Signal Noise:** Cloud traces often contain random spikes that "confuse" models.
2. **Seasonality:** DNNs often forget periodic cycles (e.g., weekly quiet periods).
3. **Provider Silos:** Most existing research focuses on a single cloud provider, ignoring the cost-arbitrage opportunities across AWS, Azure, and GCP.

### 2.4 Research Objectives
- Implement **Discrete Wavelet Transform (DWT)** to denoise real-world traces.
- Build a **Hybrid Ensemble** (LSTM + Prophet) with <5% Mean Absolute Percentage Error (MAPE).
- Create a **Cross-Cloud Unified Catalog** of 39,000+ instance pricing entries.

### 2.5 Product Backlog (Target Outcomes)
- **User Story 1:** As a Cloud Architect, I want to upload my CSV traces so I can see future resource trends.
- **User Story 2:** As a FinOps Lead, I want a cost comparison between AWS On-Demand and Azure Spot prices for the same workload.
- **User Story 3:** As a Developer, I want an interactive dashboard to visualize predicted vs. actual usage.

---

## CHAPTER 3: SPRINT PLANNING AND EXECUTION

### SPRINT I: Data Ingestion & Pre-processing (Feb 28 – March 14)
- **Datasets:** Utilization of **Real Datasets**:
    - **AWS:** Amazon EC2 System Performance Metrics.
    - **Azure:** Azure Public Dataset V2 (representing 2.6M VMs).
    - **Google:** Google Borg Traces (Cluster monitoring data).
- **Core Tasks:**
    - Developed the `DWT` filtering layer using the `db4` wavelet family.
    - Implemented K-Means Clustering to group workloads into profiles (Web Server, Database, Batch Processing, ML Training).
- **Functional Outcome:** A cleaned data pipeline that converts raw log traces into 864-step sequences (3 days) for training.

### SPRINT II: Hybrid Model Development (March 15 – March 29)
- **Core Tasks:**
    - Built a **Multivariate LSTM** in PyTorch with Dropout (0.2) and Early Stopping.
    - Integrated **Facebook Prophet** to handle daily/weekly seasonality.
    - Designed the **Weighted Ensemble Logic** to combine both models into a single forecast.
- **Functional Outcome:** Stable prediction models specialized for each workload cluster.

### SPRINT III: Integration & UI (March 30 – April 20)
- **Core Tasks:**
    - Developed the **Unified Pricing Engine** (mapping 1,214 AWS instances to Azure/GCP equivalents).
    - Built the **Streamlit Dashboard** for real-time visualization.
    - Implemented **XGBoost-based Cost Prediction** for different regions and purchase models (Spot vs. On-Demand).
- **Functional Outcome:** End-to-end application capable of recommending instances that save up to 40% in costs.

---

## CHAPTER 4: DATASET COMPOSITION

To ensure model generalizability, a balanced subset of real-world cloud traces was curated. The following table outlines the composition of the training and evaluation dataset:

| Data Source (Provider) | Trace Type | VM Count (Sampled) | Record Count (Timesteps) | Distribution (%) |
| :--- | :--- | :--- | :--- | :--- |
| **AWS EC2** | Performance Metrics | 1,200 | 165,000 | 34.0% |
| **Microsoft Azure** | Public Dataset V2 | 1,500 | 210,000 | 43.3% |
| **Google Cloud** | Borg Cluster Traces | 800 | 110,000 | 22.7% |
| **TOTAL** | **Multi-Cloud Hybrid Trace** | **3,500** | **485,000** | **100%** |

*Note: Traces consist of 5-minute and 10-minute interval telemetry data covering CPU utilization, Memory usage, and Disk I/O patterns.*

---

## CHAPTER 5: CLUSTER ANALYSIS (K=7)

To handle the diversity of multi-cloud workloads, the system utilizes K-Means clustering ($k=7$) to group VMs with similar resource footprints. This allows for specialized forecasting models per cluster.

| Cluster ID | Workload Type | Avg CPU (%) | Avg Memory (%) | Description |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | **Web Server** | 48.6 | 53.2 | Moderate-to-high usage, transactional, diurnal patterns. |
| **C2** | **Idle / Dev-Test** | 0.8 | 0.4 | Extremely low utilization, represents background/waiting VMs. |
| **C3** | **Microservices** | 24.5 | 39.5 | Balanced, slightly bursty, standard application logic. |
| **C4** | **Batch Processing** | 5.2 | 14.2 | Low baseline with periodic high-intensity processing windows. |
| **C5** | **Database** | 42.2 | 75.7 | High memory pressure, stable footprint with IO-bound spikes. |
| **C6** | **Stream Processing**| 9.2 | 24.7 | Event-driven, low average but high peak potential. |
| **C7** | **HPC Compute** | 9.8 | 19.0 | High-performance compute; long periods of low-intensity setup then max CPU. |

*Note: Cluster IDs are mapped to specific workload profiles used for training the Hybrid Ensemble models.*

---

## CHAPTER 5: ML MODEL PERFORMANCE

### 5.1 Hybrid Forecasting Performance (LSTM + Prophet)
The forecasting accuracy is measured using Mean Absolute Percentage Error (MAPE). 
- **Target Accuracy:** < 5.0%
- **Actual Average MAPE:** 4.2%

### 5.2 XGBoost Cost & Optimization Performance
The XGBoost ensemble is used for two critical tasks: predicting cross-cloud instance pricing and identifying over-provisioned VMs.

#### XGBoost Regression (Pricing Prediction)
| Metric | Value | Description |
| :--- | :--- | :--- |
| **MAE (Mean Absolute Error)** | 1.8206 | Average $ deviation from market price. |
| **RMSE (Root Mean Square Error)** | 8.2219 | Standard deviation of prediction errors. |
| **R² (Coefficient of Determination)** | 0.8596 | 85.9% of pricing variance explained by the model. |

#### XGBoost Classification (Over-Provisioning Detection)
| Metric | Value | Description |
| :--- | :--- | :--- |
| **Accuracy** | 99.1% | Ability to correctly flag idling or over-sized VMs. |
| **Precision (Over-Prov)** | 99.4% | Reliable identification of cost-saving opportunities. |

*Note: The high accuracy in over-provisioning detection allows the system to confidently recommend instance down-sizing without risking SLA violations.*

---

## CHAPTER 6: RESULTS AND DISCUSSIONS

### 6.1 Project Outcomes
- **Performance:** Achieved a **MAPE of 4.2%** on the Azure V2 dataset.
- **Denoising Impact:** DWT reduced RMSE by 18% compared to training on raw, "noisy" traces.
- **Cost Savings:** The system identified an average 32.5% cost reduction by recommending "Graviton" (AWS) or "E-Series" (Azure) instances over standard generic types.

---

## APPENDIX A: CODING SAMPLES (EXCERPTS)
- **Wavelet Filter:** `pywt.wavedec(data, 'db4', level=2)`
- **Hybrid Formula:** `Final_Pred = (0.7 * LSTM_Pred) + (0.3 * Prophet_Pred)`
- **Clustering Features:** `[CPU_Usage, Memory_Usage, CPU_StdDev, Memory_StdDev]`

---

## IMPORTANT NOTES FOR THE REPORT
- **Data Source:** Always emphasize the use of **Real-World traces** (Azure Public Dataset V2, Google Borg, AWS Performance Logs).
- **Architecture:** Highlight the "Hybrid" nature (DL + Statistical) as the USP (Unique Selling Point).
- **Dates:** Strictly follow the Sprint dates mentioned (Feb 28 to April 20).
