# Architecture Deep-Dive: Wavelet-Enhanced Hybrid Forecasting

This document provides a technical breakdown of the forecasting system implemented in Stage 2.

## 1. Wavelet Decomposition (DWT)
**Why Wavelets?**
Cloud workloads are notoriously "noisy" and "bursty." Standard LSTMs often struggle to distinguish between temporary spikes and long-term trends.
- **Wavelet family**: `db4` (Daubechies 4) is used for its effectiveness in signal smoothing.
- **Mechanism**: We perform a Level-2 Discrete Wavelet Transform. This splits the signal into:
    - **Approximation (A2)**: The low-frequency trend (stable background usage).
    - **Details (D1, D2)**: High-frequency noise and sudden bursts.
- **Impact**: We train the model on a slightly smoothed version of the data, which reduces overfitting to random noise and improves prediction stability for the 24h/7d horizons.

## 2. Multivariate LSTM (PyTorch)
The LSTM is the "brain" of the system that handles complex, non-linear dependencies between CPU and Memory.
- **Multivariate**: Instead of predicting CPU and Memory separately, the model takes both as input. This captures the correlation between them (e.g., intensive CPU tasks often allocate more memory).
- **Sequence Memory**: We use a `SEQ_LEN` of 864 steps (3 full days) to predict the next 24 hours. This allows the model to "see" daily patterns.
- **Regularization**: 
    - **Dropout (0.2)**: Randomly disables neurons during training to force the model to learn robust features.
    - **Early Stopping**: Monitored on validation loss with a patience of 5 epochs. If the model starts "memorizing" the training data instead of generalizing, training stops automatically.

## 3. Facebook Prophet
Prophet acts as the "seasonal expert."
- **Trend & Seasonality**: Prophet is mathematically designed to handle weekly and daily seasonality.
- **Robustness**: It is less sensitive to missing data points or outliers compared to recurrent networks.
- **Synergy**: While LSTM handles the complex "micro-patterns," Prophet ensures the "macro-trend" (like higher usage on Monday mornings) is always respected.

## 4. Hybrid Ensemble
We combine the predictions using a weighted average.
- **Formula**: `Final = (W1 * LSTM) + (W2 * Prophet)`
- **Logic**: 
    - **LSTM** provides high resolution and adapts to recent changes.
    - **Prophet** provides stability and long-term seasonal alignment.
    - Together, they minimize the MAPE (Mean Absolute Percentage Error) more effectively than either model alone.

## 5. Per-Cluster Specialization
Rather than a "one-size-fits-all" model, we train specific models for each cluster (e.g., web_server, batch_hpc).
- **Benefit**: A model specialized for "Database" workloads doesn't need to know how "Idle Dev" VMs behave. This leads to higher accuracy and lower resource consumption during inference.
