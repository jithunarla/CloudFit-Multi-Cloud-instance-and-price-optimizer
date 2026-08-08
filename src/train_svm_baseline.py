"""
================================================================================
CloudFit — Support Vector Machine (SVM) Baseline Forecasting
================================================================================

Why SVM (Support Vector Regressor)?
-----------------------------------
We use SVM here as a **baseline** to explain why advanced architectures like 
Wavelet-LSTM + Prophet are necessary. 

A Linear Support Vector Regressor (SVR) tries to find a flat hyperplane that fits 
the data within a certain margin (epsilon). Unlike LSTM, it does not possess a 
"memory" of sequences, nor can it extract non-linear temporal patterns easily. 
By comparing this SVM baseline to our Wavelet-LSTM, we can quantifiably show 
the value of deep sequence modeling!

Implementation Details:
-----------------------
- Since standard Scikit-Learn SVR runs on CPU and doesn't use epochs, we implement 
  it natively in PyTorch.
- We flatten the (Seq_Len, 2) input into a single vector and use a single Linear layer.
- We minimize the **Epsilon-Insensitive Loss** (standard for SVR) alongside L2 
  regularization (Weight Decay) to maximize the "margin".
- Trained on GPU with <= 100 epochs for extremely fast execution.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
import pywt
from tqdm import tqdm

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data")

# Save to the new models folder
MODEL_DIR   = os.path.join(PROJECT_DIR, "models", "svm_baseline")

PRED_LEN    = 72
SEQ_LEN     = 336    # Lower sequence length for baseline comparison

# ── SVM Hyperparameters ─────────────────────────────────────────────
BATCH_SIZE  = 256
LR          = 1e-2     # Higher LR for linear model
EPOCHS      = 100      # Less epochs as requested
PATIENCE    = 15
EPSILON     = 0.1      # Margin for epsilon-insensitive loss
WEIGHT_DECAY= 1e-3     # L2 regularization (equivalent to standard SVM 'C' parameter)

WAVELET     = "db4"
WAVELET_LVL = 3

TRAIN_FRAC  = 0.70
VAL_FRAC    = 0.10
SKIP_CLUSTERS = {1}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# HELPER UTILITIES
# ============================================================================

def sep(title="", width=72, ch="="):
    if title:
        side = (width - len(title) - 2) // 2
        print(f"\n{ch*side} {title} {ch*(width-side-len(title)-2)}")
    else:
        print(ch * width)

def safe_mape(y_true, y_pred, eps=2.0):
    mask = np.abs(y_true) > eps
    if mask.sum() == 0: return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

def r2_score_np(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / (ss_tot + 1e-10)

def within_k_pct(y_true, y_pred, k=10.0):
    return float(np.mean(np.abs(y_true - y_pred) < k) * 100.0)

def wavelet_denoise(series: np.ndarray) -> np.ndarray:
    coeffs    = pywt.wavedec(series, WAVELET, level=WAVELET_LVL)
    coeffs[-1] = np.zeros_like(coeffs[-1])
    return pywt.waverec(coeffs, WAVELET)[: len(series)]

# ============================================================================
# DATA LOADING
# ============================================================================

def load_data():
    sep("LOADING DATA FOR SVM BASELINE")
    traces_path = os.path.join(DATA_DIR, "combined_traces.csv")
    labels_path = os.path.join(PROJECT_DIR, "models", "cluster_labels.csv")

    df_traces = pd.read_csv(traces_path)
    df_labels = pd.read_csv(labels_path)
    df_merged = df_traces.merge(df_labels[["provider", "vm_id", "cluster"]], on=["provider", "vm_id"], how="inner")
    df_merged = df_merged.sort_values(["vm_id", "timestamp"]).reset_index(drop=True)

    clusters = sorted(df_merged["cluster"].unique())
    return df_merged, clusters

class WorkloadDataset(Dataset):
    def __init__(self, arr: np.ndarray, seq_len: int, pred_len: int):
        self.arr = arr.astype(np.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_windows = max(0, len(arr) - seq_len - pred_len + 1)

    def __len__(self): return self.n_windows

    def __getitem__(self, idx):
        x = self.arr[idx : idx + self.seq_len]
        y = self.arr[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)

# ============================================================================
# PYTORCH LINEAR SVM MODEL
# ============================================================================

class LinearSVR(nn.Module):
    def __init__(self, input_features: int, output_features: int):
        super().__init__()
        # Flattening sequence and predicting all outputs directly as a linear combination
        self.linear = nn.Linear(input_features, output_features)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (Batch, Seq_Len, 2)
        B = x.size(0)
        x_flat = x.view(B, -1)
        out_flat = self.linear(x_flat)
        # out: (Batch, Pred_Len, 2)
        return out_flat.view(B, PRED_LEN, 2)

class EpsilonInsensitiveLoss(nn.Module):
    """
    Standard Support Vector Regression Loss.
    Ignores errors that are less than epsilon (the margin).
    """
    def __init__(self, epsilon=EPSILON):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        # absolute error
        diff = torch.abs(y_pred - y_true)
        # max(0, error - epsilon)
        loss = torch.clamp(diff - self.epsilon, min=0.0)
        return torch.mean(loss)

# ============================================================================
# TRAIN SVM BASELINE
# ============================================================================

def _make_loaders(scaled: np.ndarray):
    n = len(scaled)
    train_end = int(n * TRAIN_FRAC)
    val_end   = train_end + int(n * VAL_FRAC)

    tr_ld = DataLoader(WorkloadDataset(scaled[:train_end], SEQ_LEN, PRED_LEN), BATCH_SIZE, shuffle=True)
    va_ld = DataLoader(WorkloadDataset(scaled[train_end:val_end], SEQ_LEN, PRED_LEN), BATCH_SIZE, shuffle=False)
    te_ld = DataLoader(WorkloadDataset(scaled[val_end:], SEQ_LEN, PRED_LEN), BATCH_SIZE, shuffle=False)

    return tr_ld, va_ld, te_ld

def train_svm_cluster(cluster_id: int, df_cluster: pd.DataFrame):
    sep(f"SVM Baseline — Cluster {cluster_id}", ch="-")

    raw = np.stack([
        wavelet_denoise(df_cluster["cpu_usage_pct"].values.astype(np.float64)),
        wavelet_denoise(df_cluster["memory_usage_pct"].values.astype(np.float64))
    ], axis=1)

    train_cut = int(len(raw) * TRAIN_FRAC)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(raw)

    scaler_path = os.path.join(MODEL_DIR, f"scaler_svm_cluster_{cluster_id}.pkl")
    joblib.dump(scaler, scaler_path)

    if len(scaled) < (SEQ_LEN + PRED_LEN + 2):
        print(f"  [SKIP] Not enough timesteps")
        return None

    tr_ld, va_ld, te_ld = _make_loaders(scaled)

    # Initialize Model, Custom SVR Loss, and standard PyTorch Optimizer with L2 Regularization
    model = LinearSVR(input_features=SEQ_LEN * 2, output_features=PRED_LEN * 2).to(device)
    criterion = EpsilonInsensitiveLoss(epsilon=EPSILON)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_path = os.path.join(MODEL_DIR, f"svm_cluster_{cluster_id}_best.pt")
    cp_path   = os.path.join(MODEL_DIR, f"svm_cluster_{cluster_id}_cp.pt")

    best_val_loss = float("inf")
    no_improve = 0

    print(f"\n  Training SVM Baseline (Max 100 Epochs via GPU)")
    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0.0
        pbar = tqdm(tr_ld, desc=f"  Ep {epoch+1:03d}/{EPOCHS}", leave=False, ncols=80)
        for bx, by in pbar:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        t_loss /= max(len(tr_ld), 1)

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for bx, by in va_ld:
                v_loss += criterion(model(bx.to(device)), by.to(device)).item()
        v_loss /= max(len(va_ld), 1)

        is_best = v_loss < best_val_loss
        
        # Save Checkpoints to models/svm_baseline directory as requested
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "best_val_loss": min(v_loss, best_val_loss),
        }, cp_path)

        if is_best:
            best_val_loss = v_loss
            no_improve = 0
            torch.save(model.state_dict(), best_path)
            print(f"  Ep {epoch+1:03d} | Train: {t_loss:.4f} | Val: {v_loss:.4f} ✓ Best")
        else:
            no_improve += 1
            print(f"  Ep {epoch+1:03d} | Train: {t_loss:.4f} | Val: {v_loss:.4f}")
            if no_improve >= PATIENCE:
                print(f"  [EARLY STOP] No improvement for {PATIENCE} epochs.")
                break

    # Evaluate
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    all_preds, all_trues = [], []
    with torch.no_grad():
        for bx, by in te_ld:
            all_preds.append(model(bx.to(device)).cpu().numpy())
            all_trues.append(by.numpy())

    if not all_preds: return None

    preds_sc = np.concatenate(all_preds, 0)
    trues_sc = np.concatenate(all_trues, 0)

    p_inv = np.clip(scaler.inverse_transform(preds_sc.reshape(-1, 2)), 0, 100)
    t_inv = np.clip(scaler.inverse_transform(trues_sc.reshape(-1, 2)), 0, 100)

    metrics = {}
    for i, name in enumerate(["cpu", "mem"]):
        pt, tt = p_inv[:, i], t_inv[:, i]
        metrics[f"{name}_rmse"]  = float(np.sqrt(mean_squared_error(tt, pt)))
        metrics[f"{name}_mape"]  = float(safe_mape(tt, pt))
        metrics[f"{name}_acc10"] = float(within_k_pct(tt, pt, 10.0))
        metrics[f"{name}_r2"]    = float(r2_score_np(tt, pt))

    print(f"  [SVM BASELINE METRICS]")
    print(f"  CPU Metric: RMSE={metrics['cpu_rmse']:.3f} | MAPE={metrics['cpu_mape']:.2f}% | ACC10={metrics['cpu_acc10']:.2f}% | R²={metrics['cpu_r2']:.4f}")
    print(f"  MEM Metric: RMSE={metrics['mem_rmse']:.3f} | MAPE={metrics['mem_mape']:.2f}% | ACC10={metrics['mem_acc10']:.2f}% | R²={metrics['mem_r2']:.4f}")

    return metrics

def main():
    sep("CloudFit — Linear SVM Baseline Forecasting", ch="=")
    os.makedirs(MODEL_DIR, exist_ok=True)
    df_all, clusters = load_data()

    records = []
    for c in clusters:
        if c in SKIP_CLUSTERS:
            continue
        metrics = train_svm_cluster(c, df_all[df_all["cluster"] == c].copy())
        if metrics:
            row = {"cluster": c}
            row.update(metrics)
            records.append(row)

    if records:
        df_res = pd.DataFrame(records)
        df_res.to_csv(os.path.join(MODEL_DIR, "svm_metrics.csv"), index=False)
        print(f"\n  Done! SVM metrics saved to {MODEL_DIR}")

if __name__ == "__main__":
    main()
