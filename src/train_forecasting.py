"""
================================================================================
CloudFit — Stage 2 v2: Workload Forecasting (Wavelet-Enhanced LSTM + Prophet)
================================================================================

ARCHITECTURE:
  Raw Time-Series → DWT denoise (db4, lvl 3)
    → MinMaxScaler → Windowed Sequences (SEQ_LEN=1008 → PRED_LEN=72)
    → 3-Layer Attention-LSTM (256→128→64)
    → FC Head → (72 × 2) output  [CPU + Memory, 6-hour forecast]

  Prophet (CPU + Memory separately, seasonality capture)
  Inverse-Error Ensemble → Final Forecast

v2 IMPROVEMENTS:
  - SEQ_LEN  : 336 → 1008  (3.5 days lookback instead of 28h)
  - PRED_LEN : 288 → 72    (6h forecast instead of 24h) → 14:1 ratio
  - LSTM     : 2-layer 128 → 3-layer 256/128/64 with attention
  - EPOCHS   : 30 → 150    with patience=25
  - LR       : 5e-4 → 1e-3 with 5-epoch linear warmup + cosine annealing
  - MAPE eps : 0.5 → 2.0   (filters near-zero CPU that inflated MAPE)
  - Prophet  : 15K → 30K samples for better seasonal fit
  - Cluster 1: SKIPPED (only 1 row per VM = no time series)
  - Output   : models/v2/ subfolder (keeps v1 intact)

OUTPUT PER CLUSTER:
  models/v2/lstm_cluster_{c}_best.pt
  models/v2/lstm_cluster_{c}_cp.pt
  models/v2/scaler_cluster_{c}.pkl
  models/v2/prophet_cpu_cluster_{c}.pkl
  models/v2/prophet_mem_cluster_{c}.pkl
  models/v2/ensemble_weights_cluster_{c}.pkl
  models/v2/forecasting_metrics.csv
"""

import os
import sys
import warnings
import logging

import numpy as np
import pandas as pd
import joblib
import pywt

from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from prophet import Prophet

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data")
MODEL_DIR   = os.path.join(PROJECT_DIR, "models", "v2")   # v2 subfolder
PLOT_DIR    = os.path.join(PROJECT_DIR, "plots")

# ── Forecasting Horizons ────────────────────────────────────────────
# 5-min intervals → 72 steps = 6 h forecast
# 1008 steps lookback = 3.5 days = 84 hours
PRED_LEN     = 72                 # 6 hours ahead
SEQ_LEN      = 1008               # 3.5 days lookback (14:1 ratio)

# ── LSTM Hyperparameters ────────────────────────────────────────────
BATCH_SIZE   = 256
HIDDEN_1     = 256                # Layer 1
HIDDEN_2     = 128                # Layer 2
HIDDEN_3     = 64                 # Layer 3 (attention input)
DROPOUT_1    = 0.25
DROPOUT_2    = 0.20
DROPOUT_3    = 0.15
LR           = 1e-3
EPOCHS       = 150
PATIENCE     = 25
GRAD_CLIP    = 0.5                # tighter clipping
WARMUP_EP    = 5                  # linear LR warmup epochs

# ── Wavelet ─────────────────────────────────────────────────────────
WAVELET      = "db4"
WAVELET_LVL  = 3

# ── Train/Val/Test split fractions ──────────────────────────────────
TRAIN_FRAC   = 0.70
VAL_FRAC     = 0.10
# TEST  = 0.20

# ── Cluster skip list ──────────────────────────────────────────────
SKIP_CLUSTERS = {1}               # cluster 1: only 1 row/VM, no time series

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

def safe_mape(y_true, y_pred, eps=5.0):
    """MAPE filtering actuals < eps (avoids near-zero inflation)."""
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

def smape_score(y_true, y_pred):
    """Symmetric MAPE — handles near-zero values gracefully."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask  = denom > 0.01
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)

def within_k_pct(y_true, y_pred, k=10.0):
    """Custom accuracy: % of predictions within ±k absolute units."""
    return float(np.mean(np.abs(y_true - y_pred) < k) * 100.0)

def r2_score_np(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / (ss_tot + 1e-10)

# ============================================================================
# STEP 1: DATA LOADING
# ============================================================================

def load_data():
    sep("STEP 1 — LOADING DATA")

    traces_path = os.path.join(DATA_DIR, "combined_traces.csv")
    labels_path = os.path.join(PROJECT_DIR, "models", "cluster_labels.csv")

    for p in [traces_path, labels_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}\nRun Stage 1 first.")

    df_traces = pd.read_csv(traces_path)
    df_labels = pd.read_csv(labels_path)

    label_cols = ["provider", "vm_id", "cluster"]
    df_merged  = df_traces.merge(
        df_labels[label_cols], on=["provider", "vm_id"], how="inner"
    )
    df_merged  = df_merged.sort_values(["vm_id", "timestamp"]).reset_index(drop=True)

    clusters   = sorted(df_merged["cluster"].unique())
    print(f"  Traces       : {len(df_merged):,} rows")
    print(f"  Unique VMs   : {df_merged['vm_id'].nunique():,}")
    print(f"  Clusters     : {clusters}  (total = {len(clusters)})")
    print(f"  Skip list    : {SKIP_CLUSTERS}")

    return df_merged, clusters

# ============================================================================
# STEP 2: WAVELET TRANSFORM
# ============================================================================

def wavelet_denoise(series: np.ndarray) -> np.ndarray:
    """DWT denoising: zero finest detail coefficient for smoother signal."""
    coeffs    = pywt.wavedec(series, WAVELET, level=WAVELET_LVL)
    coeffs[-1] = np.zeros_like(coeffs[-1])
    smoothed  = pywt.waverec(coeffs, WAVELET)
    return smoothed[: len(series)]

# ============================================================================
# STEP 3: DATASET
# ============================================================================

class WorkloadDataset(Dataset):
    """Sliding-window: x (SEQ_LEN, 2) → y (PRED_LEN, 2)"""
    def __init__(self, arr: np.ndarray, seq_len: int, pred_len: int):
        self.arr      = arr.astype(np.float32)
        self.seq_len  = seq_len
        self.pred_len = pred_len
        self.n_windows = max(0, len(arr) - seq_len - pred_len + 1)

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        x = self.arr[idx : idx + self.seq_len]
        y = self.arr[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)

# ============================================================================
# STEP 4: 3-LAYER ATTENTION-ENHANCED LSTM
# ============================================================================

class TemporalAttention(nn.Module):
    """Bahdanau-style additive attention over LSTM hidden sequence."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h_seq: torch.Tensor) -> torch.Tensor:
        scores  = self.v(torch.tanh(self.W(h_seq)))
        weights = torch.softmax(scores, dim=1)
        context = (weights * h_seq).sum(dim=1)
        return context


class WaveletLSTM(nn.Module):
    """
    3-Layer Attention-LSTM:
      Input (B, SEQ, 2)
        → LSTM-1 (256) → Dropout(0.25)
        → LSTM-2 (128) → Dropout(0.20)
        → LSTM-3 (64)  → Dropout(0.15)
        → TemporalAttention → LayerNorm → ReLU
        → FC → (PRED_LEN × 2)
    """
    def __init__(self, pred_len: int = PRED_LEN):
        super().__init__()
        self.pred_len = pred_len

        self.lstm1 = nn.LSTM(2,        HIDDEN_1, batch_first=True)
        self.drop1 = nn.Dropout(DROPOUT_1)

        self.lstm2 = nn.LSTM(HIDDEN_1, HIDDEN_2, batch_first=True)
        self.drop2 = nn.Dropout(DROPOUT_2)

        self.lstm3 = nn.LSTM(HIDDEN_2, HIDDEN_3, batch_first=True)
        self.drop3 = nn.Dropout(DROPOUT_3)

        self.attn  = TemporalAttention(HIDDEN_3)
        self.norm  = nn.LayerNorm(HIDDEN_3)

        self.fc    = nn.Sequential(
            nn.Linear(HIDDEN_3, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, pred_len * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1, _ = self.lstm1(x);  h1 = self.drop1(h1)
        h2, _ = self.lstm2(h1); h2 = self.drop2(h2)
        h3, _ = self.lstm3(h2); h3 = self.drop3(h3)

        ctx   = self.attn(h3)
        ctx   = self.norm(ctx)

        out   = self.fc(ctx)
        return out.view(-1, self.pred_len, 2)

# ============================================================================
# STEP 5: LR SCHEDULER WITH WARMUP
# ============================================================================

class WarmupCosineScheduler:
    """Linear warmup for `warmup_epochs`, then cosine annealing to eta_min."""
    def __init__(self, optimizer, warmup_epochs, total_epochs, eta_min=1e-6):
        self.optimizer     = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs  = total_epochs
        self.base_lr       = optimizer.param_groups[0]["lr"]
        self.eta_min       = eta_min
        self._step_count   = 0

    def step(self):
        self._step_count += 1
        epoch = self._step_count
        if epoch <= self.warmup_epochs:
            lr = self.base_lr * (epoch / self.warmup_epochs)
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1 + np.cos(np.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def get_lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self):
        return {"step_count": self._step_count}

    def load_state_dict(self, d):
        self._step_count = d["step_count"]
        # Replay to set correct LR
        saved = self._step_count
        self._step_count = 0
        for _ in range(saved):
            self.step()

# ============================================================================
# STEP 6: TRAIN LSTM FOR ONE CLUSTER
# ============================================================================

def _make_loaders(scaled: np.ndarray):
    """Creates train / val / test DataLoaders from a scaled (N,2) array."""
    n         = len(scaled)
    train_end = int(n * TRAIN_FRAC)
    val_end   = train_end + int(n * VAL_FRAC)

    tr = WorkloadDataset(scaled[:train_end],        SEQ_LEN, PRED_LEN)
    va = WorkloadDataset(scaled[train_end:val_end], SEQ_LEN, PRED_LEN)
    te = WorkloadDataset(scaled[val_end:],          SEQ_LEN, PRED_LEN)

    kwargs = dict(pin_memory=(device.type == "cuda"), num_workers=0)
    tr_ld  = DataLoader(tr, BATCH_SIZE, shuffle=True,  **kwargs)
    va_ld  = DataLoader(va, BATCH_SIZE, shuffle=False, **kwargs)
    te_ld  = DataLoader(te, BATCH_SIZE, shuffle=False, **kwargs)

    sizes = {"train": len(tr), "val": len(va), "test": len(te)}
    return tr_ld, va_ld, te_ld, sizes


def train_lstm_cluster(cluster_id: int, df_cluster: pd.DataFrame):
    """
    Full LSTM training pipeline for one cluster.
    Returns (model, scaler, metrics_dict) or (None, None, None).
    """
    sep(f"LSTM — Cluster {cluster_id}", ch="-")

    # ── Prepare raw arrays ───────────────────────────────────────────
    cpu_arr = df_cluster["cpu_usage_pct"].values.astype(np.float64)
    mem_arr = df_cluster["memory_usage_pct"].values.astype(np.float64)

    print(f"  Raw samples  : {len(cpu_arr):,}")

    # ── Wavelet denoise ──────────────────────────────────────────────
    print(f"  Wavelet      : {WAVELET}, level={WAVELET_LVL}")
    cpu_sm = wavelet_denoise(cpu_arr)
    mem_sm = wavelet_denoise(mem_arr)

    raw = np.stack([cpu_sm, mem_sm], axis=1)   # (N, 2)

    # ── Fit scaler on TRAINING portion only ─────────────────────────
    train_cut = int(len(raw) * TRAIN_FRAC)
    scaler    = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(raw[:train_cut])
    scaled    = scaler.transform(raw)

    scaler_path = os.path.join(MODEL_DIR, f"scaler_cluster_{cluster_id}.pkl")
    joblib.dump(scaler, scaler_path)

    # ── Minimum data guard ───────────────────────────────────────────
    min_len = SEQ_LEN + PRED_LEN + 2
    if len(scaled) < min_len:
        print(f"  [SKIP] Not enough timesteps ({len(scaled)} < {min_len})")
        return None, None, None

    tr_ld, va_ld, te_ld, sizes = _make_loaders(scaled)

    if sizes["train"] == 0 or sizes["val"] == 0:
        print(f"  [SKIP] Empty loader(s): {sizes}")
        return None, None, None

    print(f"  Windows      : train={sizes['train']:,}, val={sizes['val']:,}, test={sizes['test']:,}")

    # ── Build model + optimiser ──────────────────────────────────────
    model     = WaveletLSTM(pred_len=PRED_LEN).to(device)
    criterion = nn.HuberLoss(delta=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = WarmupCosineScheduler(optimizer, WARMUP_EP, EPOCHS, eta_min=LR * 0.01)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model params : {n_params:,}")

    # ── Paths ────────────────────────────────────────────────────────
    cp_path   = os.path.join(MODEL_DIR, f"lstm_cluster_{cluster_id}_cp.pt")
    best_path = os.path.join(MODEL_DIR, f"lstm_cluster_{cluster_id}_best.pt")

    # ── Resume from checkpoint ───────────────────────────────────────
    start_epoch    = 0
    best_val_loss  = float("inf")
    no_improve     = 0

    if os.path.exists(cp_path):
        print(f"  [RESUME] Loading checkpoint: {cp_path}")
        try:
            ckpt = torch.load(cp_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optim_state"])
            scheduler.load_state_dict(ckpt["sched_state"])
            start_epoch   = ckpt["epoch"] + 1
            best_val_loss = ckpt["best_val_loss"]
            no_improve    = ckpt.get("no_improve", 0)
            print(f"  [RESUME] Epoch {start_epoch}, best_val={best_val_loss:.6f}, "
                  f"no_improve={no_improve}")
        except Exception as e:
            print(f"  [WARN] Checkpoint load failed ({e}). Starting fresh.")
            start_epoch = 0

    # ── Training loop ────────────────────────────────────────────────
    print(f"\n  Training: epochs {start_epoch+1}→{EPOCHS}, patience={PATIENCE}")

    for epoch in range(start_epoch, EPOCHS):
        # --- Train ---
        model.train()
        t_loss = 0.0
        pbar   = tqdm(tr_ld, desc=f"  Ep {epoch+1:03d}/{EPOCHS} [Train]",
                       leave=False, ncols=90)
        for bx, by in pbar:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred   = model(bx)
            loss   = criterion(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            t_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.5f}")
        t_loss /= max(len(tr_ld), 1)

        # --- Validate ---
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for bx, by in va_ld:
                bx, by = bx.to(device), by.to(device)
                v_loss += criterion(model(bx), by).item()
        v_loss /= max(len(va_ld), 1)

        scheduler.step()
        lr_now = scheduler.get_lr()

        is_best = v_loss < best_val_loss
        print(
            f"  Ep {epoch+1:03d}/{EPOCHS}  "
            f"train={t_loss:.5f}  val={v_loss:.5f}  lr={lr_now:.2e}"
            + ("  ✓ BEST" if is_best else f"  ({no_improve}/{PATIENCE})")
        )

        # --- Checkpoint EVERY epoch ---
        torch.save(
            {
                "epoch"         : epoch,
                "model_state"   : model.state_dict(),
                "optim_state"   : optimizer.state_dict(),
                "sched_state"   : scheduler.state_dict(),
                "best_val_loss" : min(v_loss, best_val_loss),
                "no_improve"    : 0 if is_best else no_improve + 1,
            },
            cp_path,
        )

        if is_best:
            best_val_loss = v_loss
            no_improve    = 0
            torch.save(model.state_dict(), best_path)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  [EARLY STOP] No improvement for {PATIENCE} epochs.")
                break

    # ── Load best weights for evaluation ────────────────────────────
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    # ── Test evaluation ─────────────────────────────────────────────
    all_preds, all_trues = [], []
    with torch.no_grad():
        for bx, by in te_ld:
            p = model(bx.to(device)).cpu().numpy()
            all_preds.append(p)
            all_trues.append(by.numpy())

    if not all_preds:
        print("  [WARN] Empty test set.")
        return model, scaler, None

    preds_sc = np.concatenate(all_preds, 0)
    trues_sc = np.concatenate(all_trues, 0)

    B, T, F = preds_sc.shape
    p_inv   = scaler.inverse_transform(preds_sc.reshape(-1, F))
    t_inv   = scaler.inverse_transform(trues_sc.reshape(-1, F))
    p_inv   = np.clip(p_inv, 0, 100)
    t_inv   = np.clip(t_inv, 0, 100)

    metrics = {}
    for i, name in enumerate(["cpu", "mem"]):
        pt, tt = p_inv[:, i], t_inv[:, i]
        metrics[f"{name}_rmse"]  = float(np.sqrt(mean_squared_error(tt, pt)))
        metrics[f"{name}_mae"]   = float(mean_absolute_error(tt, pt))
        metrics[f"{name}_mape"]  = float(safe_mape(tt, pt))
        metrics[f"{name}_smape"] = float(smape_score(tt, pt))
        metrics[f"{name}_acc10"] = float(within_k_pct(tt, pt, k=10.0))
        metrics[f"{name}_acc5"]  = float(within_k_pct(tt, pt, k=5.0))
        metrics[f"{name}_r2"]    = float(r2_score_np(tt, pt))

    pt_all, tt_all = p_inv.flatten(), t_inv.flatten()
    metrics["rmse"]   = float(np.sqrt(mean_squared_error(tt_all, pt_all)))
    metrics["mae"]    = float(mean_absolute_error(tt_all, pt_all))
    metrics["mape"]   = float(safe_mape(tt_all, pt_all))
    metrics["smape"]  = float(smape_score(tt_all, pt_all))
    metrics["acc10"]  = float(within_k_pct(tt_all, pt_all, k=10.0))
    metrics["acc5"]   = float(within_k_pct(tt_all, pt_all, k=5.0))
    metrics["r2"]     = float(r2_score_np(tt_all, pt_all))
    metrics["n_test"] = B * T

    print(
        f"\n  ── LSTM Test Results (6h forecast) ─────────────────────────────\n"
        f"  CPU   RMSE={metrics['cpu_rmse']:.3f}  MAE={metrics['cpu_mae']:.3f}"
        f"  MAPE={metrics['cpu_mape']:.2f}%  Acc±10={metrics['cpu_acc10']:.1f}%"
        f"  R²={metrics['cpu_r2']:.4f}\n"
        f"  MEM   RMSE={metrics['mem_rmse']:.3f}  MAE={metrics['mem_mae']:.3f}"
        f"  MAPE={metrics['mem_mape']:.2f}%  Acc±10={metrics['mem_acc10']:.1f}%"
        f"  R²={metrics['mem_r2']:.4f}\n"
        f"  COMB  RMSE={metrics['rmse']:.3f}  MAE={metrics['mae']:.3f}"
        f"  MAPE={metrics['mape']:.2f}%  Acc±10={metrics['acc10']:.1f}%"
        f"  R²={metrics['r2']:.4f}"
    )

    return model, scaler, metrics

# ============================================================================
# STEP 7: PROPHET TRAINING (CPU + MEMORY)
# ============================================================================

def _fit_prophet(df_cluster: pd.DataFrame, target_col: str,
                 cluster_id: int, suffix: str):
    """Fit a single Prophet model, evaluate on held-out test set."""
    n_sample = min(30_000, len(df_cluster))   # v2: increased from 15K
    df_s     = (
        df_cluster
        .sample(n=n_sample, random_state=42)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    df_p = pd.DataFrame({"ds": pd.to_datetime(df_s["timestamp"]),
                          "y": df_s[target_col].clip(lower=0.01)})

    train_end = int(len(df_p) * 0.80)
    df_train  = df_p.iloc[:train_end].copy()
    df_test   = df_p.iloc[train_end:].copy()

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False,
        changepoint_prior_scale=0.1,
        seasonality_prior_scale=10.0,
        seasonality_mode="multiplicative",
        uncertainty_samples=0,
    )
    model.fit(df_train)

    save_path = os.path.join(MODEL_DIR, f"prophet_{suffix}_cluster_{cluster_id}.pkl")
    joblib.dump(model, save_path)

    fc    = model.predict(df_test[["ds"]])
    preds = fc["yhat"].values
    trues = df_test["y"].values

    m = {
        "rmse" : float(np.sqrt(mean_squared_error(trues, preds))),
        "mae"  : float(mean_absolute_error(trues, preds)),
        "mape" : float(safe_mape(trues, preds)),
        "acc10": float(within_k_pct(trues, preds, k=10.0)),
        "r2"   : float(r2_score_np(trues, preds)),
    }
    return model, m


def train_prophet_cluster(cluster_id: int, df_cluster: pd.DataFrame):
    """Train Prophet for CPU + Memory."""
    sep(f"Prophet — Cluster {cluster_id}", ch="-")

    print("  Fitting Prophet (CPU)...")
    cpu_model, cpu_m = _fit_prophet(df_cluster, "cpu_usage_pct",    cluster_id, "cpu")

    print("  Fitting Prophet (Memory)...")
    mem_model, mem_m = _fit_prophet(df_cluster, "memory_usage_pct", cluster_id, "mem")

    print(
        f"  CPU   RMSE={cpu_m['rmse']:.3f}  MAE={cpu_m['mae']:.3f}"
        f"  MAPE={cpu_m['mape']:.2f}%  Acc±10={cpu_m['acc10']:.1f}%\n"
        f"  MEM   RMSE={mem_m['rmse']:.3f}  MAE={mem_m['mae']:.3f}"
        f"  MAPE={mem_m['mape']:.2f}%  Acc±10={mem_m['acc10']:.1f}%"
    )
    return cpu_model, mem_model, cpu_m, mem_m

# ============================================================================
# STEP 8: ENSEMBLE WEIGHTING
# ============================================================================

def compute_ensemble_weights(lstm_mape, prophet_cpu_mape) -> dict:
    """Inverse-Error Weighting."""
    eps = 1e-6
    safe_l = max(float(lstm_mape), eps) if lstm_mape is not None and not np.isnan(lstm_mape) else None
    safe_p = max(float(prophet_cpu_mape), eps) if prophet_cpu_mape is not None and not np.isnan(prophet_cpu_mape) else None

    if safe_l is None and safe_p is None:
        w_lstm, w_prop = 0.5, 0.5
    elif safe_l is None:
        w_lstm, w_prop = 0.0, 1.0
    elif safe_p is None:
        w_lstm, w_prop = 1.0, 0.0
    else:
        inv_l = 1.0 / safe_l
        inv_p = 1.0 / safe_p
        total = inv_l + inv_p
        w_lstm = inv_l / total
        w_prop = inv_p / total

    return {"lstm": round(w_lstm, 4), "prophet": round(w_prop, 4)}

# ============================================================================
# MAIN
# ============================================================================

def main():
    sep("CloudFit — Stage 2 v2: Wavelet-LSTM + Prophet Forecasting", ch="=")
    print(f"  Device       : {device}")
    print(f"  SEQ_LEN      : {SEQ_LEN}  ({SEQ_LEN*5/60:.1f} h lookback)")
    print(f"  PRED_LEN     : {PRED_LEN}  ({PRED_LEN*5/60:.1f} h ahead)")
    print(f"  Epochs (max) : {EPOCHS}  |  Patience: {PATIENCE}  |  Warmup: {WARMUP_EP}")
    print(f"  Batch size   : {BATCH_SIZE}  |  LR: {LR}")
    print(f"  Architecture : LSTM {HIDDEN_1}→{HIDDEN_2}→{HIDDEN_3} + Attention")
    print(f"  Output dir   : {MODEL_DIR}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    df_all, clusters = load_data()

    records = []

    for c in clusters:
        sep(f"CLUSTER {c}", ch="*")
        df_c = df_all[df_all["cluster"] == c].copy()
        print(f"  Rows in cluster : {len(df_c):,}")
        print(f"  Unique VMs      : {df_c['vm_id'].nunique():,}")

        row = {"cluster": c, "n_rows": len(df_c)}

        # ── Skip cluster if in skip list ──────────────────────────────
        if c in SKIP_CLUSTERS:
            print(f"  [SKIP] Cluster {c} is on the skip list (insufficient data).")
            row["lstm_note"] = "SKIPPED"

            # Still train Prophet (it can work with few samples)
            if len(df_c) > 20:
                _, _, cpu_pm, mem_pm = train_prophet_cluster(c, df_c)
                row.update({f"prophet_cpu_{k}": v for k, v in cpu_pm.items()})
                row.update({f"prophet_mem_{k}": v for k, v in mem_pm.items()})
                weights = {"lstm": 0.0, "prophet": 1.0}
            else:
                weights = {"lstm": 0.0, "prophet": 1.0}

            ens_path = os.path.join(MODEL_DIR, f"ensemble_weights_cluster_{c}.pkl")
            joblib.dump(weights, ens_path)
            row.update({"ens_lstm": 0.0, "ens_prophet": 1.0})
            records.append(row)
            continue

        # ── 1. LSTM ───────────────────────────────────────────────────
        _, scaler, lstm_m = train_lstm_cluster(c, df_c)
        if lstm_m:
            row.update({f"lstm_{k}": v for k, v in lstm_m.items()})
        else:
            lstm_m = {}

        # ── 2. Prophet ───────────────────────────────────────────────
        _, _, cpu_pm, mem_pm = train_prophet_cluster(c, df_c)
        row.update({f"prophet_cpu_{k}": v for k, v in cpu_pm.items()})
        row.update({f"prophet_mem_{k}": v for k, v in mem_pm.items()})

        # ── 3. Ensemble weights ──────────────────────────────────────
        lstm_mape = lstm_m.get("cpu_mape", np.nan)
        prop_mape = cpu_pm.get("mape",    np.nan)
        weights   = compute_ensemble_weights(lstm_mape, prop_mape)
        ens_path  = os.path.join(MODEL_DIR, f"ensemble_weights_cluster_{c}.pkl")
        joblib.dump(weights, ens_path)
        row.update({"ens_lstm": weights["lstm"], "ens_prophet": weights["prophet"]})

        print(
            f"\n  Ensemble Weights (Cluster {c}): "
            f"LSTM={weights['lstm']:.3f}, Prophet={weights['prophet']:.3f}"
        )

        records.append(row)

    # ── FINAL METRICS SUMMARY ─────────────────────────────────────────
    sep("FINAL METRICS SUMMARY", ch="=")

    df_res = pd.DataFrame(records)

    # TABLE 1: LSTM
    lstm_cols = ["cluster", "lstm_rmse", "lstm_mae", "lstm_mape",
                 "lstm_acc10", "lstm_r2",
                 "lstm_cpu_rmse", "lstm_cpu_mape", "lstm_cpu_r2",
                 "lstm_mem_rmse", "lstm_mem_mape", "lstm_mem_r2"]
    avail_lstm = [c2 for c2 in lstm_cols if c2 in df_res.columns]

    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│                  LSTM  Per-Cluster Results  (v2)                │")
    print("└─────────────────────────────────────────────────────────────────┘")
    with pd.option_context("display.float_format", "{:.4f}".format,
                           "display.max_columns", 20, "display.width", 140):
        print(df_res[avail_lstm].to_string(index=False))

    # TABLE 2: Prophet
    prophet_cols = ["cluster",
                    "prophet_cpu_rmse", "prophet_cpu_mae", "prophet_cpu_mape",
                    "prophet_cpu_acc10", "prophet_cpu_r2",
                    "prophet_mem_rmse", "prophet_mem_mae", "prophet_mem_mape",
                    "prophet_mem_acc10", "prophet_mem_r2"]
    avail_prop = [c2 for c2 in prophet_cols if c2 in df_res.columns]

    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│                  Prophet Per-Cluster Results  (v2)              │")
    print("└─────────────────────────────────────────────────────────────────┘")
    with pd.option_context("display.float_format", "{:.4f}".format,
                           "display.max_columns", 20, "display.width", 140):
        print(df_res[avail_prop].to_string(index=False))

    # TABLE 3: Ensemble
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│               Ensemble Weights per Cluster  (v2)               │")
    print("└─────────────────────────────────────────────────────────────────┘")
    ens_cols = ["cluster", "ens_lstm", "ens_prophet"]
    avail_ens = [c2 for c2 in ens_cols if c2 in df_res.columns]
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(df_res[avail_ens].to_string(index=False))

    # TABLE 4: Global weighted averages
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│               Global Weighted-Average Metrics  (v2)            │")
    print("└─────────────────────────────────────────────────────────────────┘")

    key_metrics = {
        "LSTM Combined" : ("lstm_rmse", "lstm_mae", "lstm_mape", "lstm_acc10", "lstm_r2"),
        "LSTM CPU"      : ("lstm_cpu_rmse", "lstm_cpu_mae", "lstm_cpu_mape", None, "lstm_cpu_r2"),
        "LSTM Memory"   : ("lstm_mem_rmse", "lstm_mem_mae", "lstm_mem_mape", None, "lstm_mem_r2"),
        "Prophet CPU"   : ("prophet_cpu_rmse", "prophet_cpu_mae", "prophet_cpu_mape", "prophet_cpu_acc10", "prophet_cpu_r2"),
        "Prophet Mem"   : ("prophet_mem_rmse", "prophet_mem_mae", "prophet_mem_mape", "prophet_mem_acc10", "prophet_mem_r2"),
    }

    weight_col = "lstm_n_test" if "lstm_n_test" in df_res.columns else None

    print(f"\n  {'Model':<18}  {'RMSE':>8}  {'MAE':>8}  {'MAPE%':>8}  {'Acc±10%':>9}  {'R²':>8}")
    print(f"  {'-'*18}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*9}  {'-'*8}")

    for label, cols_tuple in key_metrics.items():
        check_cols = [c2 for c2 in cols_tuple if c2 is not None and c2 in df_res.columns]
        sub = df_res[check_cols].dropna()
        if sub.empty:
            print(f"  {label:<18}  {'N/A':>8}")
            continue

        if weight_col and weight_col in df_res.columns:
            w  = df_res.loc[sub.index, weight_col].fillna(1.0)
            wt = w / w.sum() if w.sum() > 0 else pd.Series(1.0/len(sub), index=sub.index)
        else:
            wt = pd.Series(1.0 / len(sub), index=sub.index)

        def wavg(col):
            if col is None or col not in sub.columns:
                return float("nan")
            return float((sub[col] * wt.loc[sub.index]).sum())

        r_col, m_col, p_col, a_col, r2_col = cols_tuple
        a_val = wavg(a_col) if a_col else float("nan")
        print(
            f"  {label:<18}  {wavg(r_col):>8.3f}  {wavg(m_col):>8.3f}"
            f"  {wavg(p_col):>8.2f}  {a_val:>9.1f}  {wavg(r2_col):>8.4f}"
        )

    # ── Save results ──────────────────────────────────────────────────
    results_path = os.path.join(MODEL_DIR, "forecasting_metrics.csv")
    df_res.to_csv(results_path, index=False)
    print(f"\n  Full metrics saved → {results_path}")

    sep("STAGE 2 v2 COMPLETE", ch="=")
    print(
        f"  Models saved to : {MODEL_DIR}\n"
        f"  Clusters trained: {len(records)} ({len(SKIP_CLUSTERS)} skipped)\n"
        f"\n  Per-cluster artefacts:\n"
        f"    lstm_cluster_{{c}}_best.pt          ← best LSTM weights\n"
        f"    lstm_cluster_{{c}}_cp.pt            ← resume checkpoint\n"
        f"    scaler_cluster_{{c}}.pkl            ← MinMaxScaler\n"
        f"    prophet_cpu_cluster_{{c}}.pkl       ← Prophet (CPU)\n"
        f"    prophet_mem_cluster_{{c}}.pkl       ← Prophet (Memory)\n"
        f"    ensemble_weights_cluster_{{c}}.pkl  ← blend weights\n"
        f"    forecasting_metrics.csv            ← all metrics"
    )
    sep(ch="=")


if __name__ == "__main__":
    main()
