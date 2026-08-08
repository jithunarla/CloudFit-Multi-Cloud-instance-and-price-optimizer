"""
================================================================================
CloudFit — Transformer Forecasting Algorithm (Best-in-Class)
================================================================================

Why Transformer?
----------------
While LSTMs process sequences step-by-step (which can bottleneck learning and forget
very long-range dependencies), Transformers use a mechanism called "Self-Attention". 
Self-Attention allows the model to look at ALL previous time steps simultaneously and 
weigh how important each past observation is to the current prediction. 

Transformers are widely considered the state-of-the-art (best) for temporal and 
sequence data because of their ability to capture both short-term bursts and 
long-term seasonality perfectly. We have chosen it here as the best algorithm
for you to learn from.

Key Parameters Explained (For Learning):
----------------------------------------
- d_model (Hidden Dimension): The size of the feature vector inside the Transformer.
  We project our 2 features (CPU, Memory) up to this dimension (e.g., 64 or 128) 
  so the model has enough "capacity" to learn complex representations.
- nhead (Number of Attention Heads): The attention mechanism is split into multiple 
  "heads". For example, if nhead=4, one head might learn to look at daily seasonality, 
  another head might look at recent spikes, etc.
- num_encoder_layers (Depth): How many Transformer blocks are stacked. More layers 
  mean the model can learn higher-level abstract patterns, but risks overfitting.
- dim_feedforward: The size of the hidden layer in the feed-forward network inside 
  each Transformer block.
- dropout: Randomly drops connections during training to prevent overfitting.
"""

import os
import sys
import warnings
import math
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

# Save in the "new folder" inside models as requested
MODEL_DIR   = os.path.join(PROJECT_DIR, "models", "transformer")

# Forecasting Horizons
PRED_LEN    = 72                 # 6 hours ahead forecast
SEQ_LEN     = 336                # 28 hours lookback (faster training)

# ── Transformer Hyperparameters ─────────────────────────────────────
BATCH_SIZE  = 64       # Reduced for faster local execution
D_MODEL     = 64       # Embed the 2 features into 64 dimensions
N_HEAD      = 2        # 2 parallel attention heads
ENCODER_LAYERS = 2     # Stack 2 transformer blocks
FEEDFORWARD = 128      # Hidden dimension of internal Dense network
DROPOUT     = 0.10     # Regularization 
LR          = 1e-3     # Learning rate
EPOCHS      = 50       # Reduced training generations for speed
PATIENCE    = 10       # Stop early if validation doesn't improve
GRAD_CLIP   = 1.0      # Prevent exploding gradients
WARMUP_EP   = 5        # Learning rate warm-up

# ── Wavelet parameters ──────────────────────────────────────────────
WAVELET     = "db4"
WAVELET_LVL = 3

TRAIN_FRAC  = 0.70
VAL_FRAC    = 0.10
SKIP_CLUSTERS = {1}    # Cluster 1 only has 1 record per VM, skip it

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
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

def smape_score(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask  = denom > 0.01
    if mask.sum() == 0: return np.nan
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)

def within_k_pct(y_true, y_pred, k=10.0):
    return float(np.mean(np.abs(y_true - y_pred) < k) * 100.0)

def r2_score_np(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / (ss_tot + 1e-10)

def wavelet_denoise(series: np.ndarray) -> np.ndarray:
    coeffs    = pywt.wavedec(series, WAVELET, level=WAVELET_LVL)
    coeffs[-1] = np.zeros_like(coeffs[-1])
    smoothed  = pywt.waverec(coeffs, WAVELET)
    return smoothed[: len(series)]

# ============================================================================
# DATA LOADING
# ============================================================================

def load_data():
    sep("LOADING DATA")
    traces_path = os.path.join(DATA_DIR, "combined_traces.csv")
    labels_path = os.path.join(PROJECT_DIR, "models", "cluster_labels.csv")

    df_traces = pd.read_csv(traces_path)
    df_labels = pd.read_csv(labels_path)

    label_cols = ["provider", "vm_id", "cluster"]
    df_merged  = df_traces.merge(df_labels[label_cols], on=["provider", "vm_id"], how="inner")
    df_merged  = df_merged.sort_values(["vm_id", "timestamp"]).reset_index(drop=True)

    clusters   = sorted(df_merged["cluster"].unique())
    print(f"  Traces     : {len(df_merged):,} rows")
    return df_merged, clusters

class WorkloadDataset(Dataset):
    def __init__(self, arr: np.ndarray, seq_len: int, pred_len: int):
        self.arr      = arr.astype(np.float32)
        self.seq_len  = seq_len
        self.pred_len = pred_len
        self.n_windows = max(0, len(arr) - seq_len - pred_len + 1)

    def __len__(self): return self.n_windows

    def __getitem__(self, idx):
        x = self.arr[idx : idx + self.seq_len]
        y = self.arr[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)

# ============================================================================
# TRANSFORMER MODEL ARCHITECTURE
# ============================================================================

class PositionalEncoding(nn.Module):
    """
    Since Transformers process all sequence steps simultaneously, they have no 
    inherent concept of order. Positional Encodings add a unique sine/cosine 
    wave pattern to each time step so the model knows which step came first.
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # We use batch_first=True, shape: (1, max_len, d_model)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (Batch, Seq_len, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim=2, pred_len=PRED_LEN, seq_len=SEQ_LEN, 
                 d_model=D_MODEL, nhead=N_HEAD, num_layers=ENCODER_LAYERS, 
                 dim_feedforward=FEEDFORWARD, dropout=DROPOUT):
        super().__init__()
        self.pred_len = pred_len
        
        # 1. Feature Projection: maps the (CPU, Memory) tuple to a larger D_MODEL vector
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len)
        
        # 3. Transformer Encoder Block
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 4. Output Head: Decodes the rich Transformer representation into actual predictions
        self.output_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, pred_len * input_dim)
        )
        
    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # src shape: (Batch, Seq_Len, 2)
        x = self.input_projection(src)       # (Batch, Seq_Len, D_Model)
        x = self.pos_encoder(x)              # Add position clues
        
        # Pass through multi-head self-attention
        memory = self.transformer_encoder(x) # (Batch, Seq_Len, D_Model)
        
        # We take the representation of the very last timestep which summarizes the whole sequence
        last_timestep_features = memory[:, -1, :] # (Batch, D_Model)
        
        # Decode into predictions
        out = self.output_head(last_timestep_features) # (Batch, PRED_LEN * 2)
        
        # Reshape to (Batch, PRED_LEN, 2)
        return out.view(-1, self.pred_len, 2)

# ============================================================================
# LR SCHEDULER (Same as LSTM pipeline)
# ============================================================================

class WarmupCosineScheduler:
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
        saved = self._step_count
        self._step_count = 0
        for _ in range(saved): self.step()

# ============================================================================
# TRAIN TRANSFORMER FOR ONE CLUSTER
# ============================================================================

def _make_loaders(scaled: np.ndarray):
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

    return tr_ld, va_ld, te_ld, {"train": len(tr), "val": len(va), "test": len(te)}

def train_transformer_cluster(cluster_id: int, df_cluster: pd.DataFrame):
    sep(f"Transformer — Cluster {cluster_id}", ch="-")

    cpu_arr = df_cluster["cpu_usage_pct"].values.astype(np.float64)
    mem_arr = df_cluster["memory_usage_pct"].values.astype(np.float64)

    # Wavelet Denoising
    cpu_sm = wavelet_denoise(cpu_arr)
    mem_sm = wavelet_denoise(mem_arr)
    raw = np.stack([cpu_sm, mem_sm], axis=1)

    # Scaling
    train_cut = int(len(raw) * TRAIN_FRAC)
    scaler    = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(raw[:train_cut])
    scaled    = scaler.transform(raw)

    scaler_path = os.path.join(MODEL_DIR, f"scaler_transformer_cluster_{cluster_id}.pkl")
    joblib.dump(scaler, scaler_path)

    min_len = SEQ_LEN + PRED_LEN + 2
    if len(scaled) < min_len:
        print(f"  [SKIP] Not enough timesteps")
        return None, None, None

    tr_ld, va_ld, te_ld, sizes = _make_loaders(scaled)
    if sizes["train"] == 0 or sizes["val"] == 0:
        return None, None, None

    model = TimeSeriesTransformer(
        pred_len=PRED_LEN, seq_len=SEQ_LEN, 
        d_model=D_MODEL, nhead=N_HEAD, 
        num_layers=ENCODER_LAYERS, dim_feedforward=FEEDFORWARD, dropout=DROPOUT
    ).to(device)
    
    criterion = nn.HuberLoss(delta=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = WarmupCosineScheduler(optimizer, WARMUP_EP, EPOCHS, eta_min=LR * 0.01)

    # ── CHECKPOINTS: User specifically requested adding Checkpoints ──────────
    cp_path   = os.path.join(MODEL_DIR, f"transformer_cluster_{cluster_id}_cp.pt")
    best_path = os.path.join(MODEL_DIR, f"transformer_cluster_{cluster_id}_best.pt")

    start_epoch = 0
    best_val_loss = float("inf")
    no_improve = 0

    if os.path.exists(cp_path):
        print(f"  [RESUME] Loading checkpoint: {cp_path}")
        try:
            ckpt = torch.load(cp_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optim_state"])
            scheduler.load_state_dict(ckpt["sched_state"])
            start_epoch = ckpt["epoch"] + 1
            best_val_loss = ckpt["best_val_loss"]
            no_improve = ckpt.get("no_improve", 0)
        except Exception as e:
            start_epoch = 0

    print(f"\n  Training Transformer: epochs {start_epoch+1}→{EPOCHS}")
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        t_loss = 0.0
        pbar = tqdm(tr_ld, desc=f"  Ep {epoch+1:03d}/{EPOCHS} [Train]", leave=True, ncols=90)
        for bx, by in pbar:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            t_loss += loss.item()
        t_loss /= max(len(tr_ld), 1)

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for bx, by in va_ld:
                v_loss += criterion(model(bx.to(device)), by.to(device)).item()
        v_loss /= max(len(va_ld), 1)

        scheduler.step()
        lr_now = scheduler.get_lr()
        is_best = v_loss < best_val_loss
        
        print(f"  Ep {epoch+1:03d}/{EPOCHS} train={t_loss:.5f} val={v_loss:.5f} lr={lr_now:.2e}" + 
              ("  ✓ BEST" if is_best else f"  ({no_improve}/{PATIENCE})"))

        # Save checkpoint periodically (every epoch captures progress)
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "sched_state": scheduler.state_dict(),
            "best_val_loss": min(v_loss, best_val_loss),
            "no_improve": 0 if is_best else no_improve + 1,
        }, cp_path)

        if is_best:
            best_val_loss = v_loss
            no_improve = 0
            torch.save(model.state_dict(), best_path)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  [EARLY STOP] No improvement for {PATIENCE} epochs.")
                break

    # Evaluation
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    all_preds, all_trues = [], []
    with torch.no_grad():
        for bx, by in te_ld:
            all_preds.append(model(bx.to(device)).cpu().numpy())
            all_trues.append(by.numpy())

    if not all_preds: return model, scaler, None

    preds_sc = np.concatenate(all_preds, 0)
    trues_sc = np.concatenate(all_trues, 0)

    B, T, F = preds_sc.shape
    p_inv = scaler.inverse_transform(preds_sc.reshape(-1, F))
    t_inv = scaler.inverse_transform(trues_sc.reshape(-1, F))
    p_inv = np.clip(p_inv, 0, 100)
    t_inv = np.clip(t_inv, 0, 100)

    metrics = {}
    for i, name in enumerate(["cpu", "mem"]):
        pt, tt = p_inv[:, i], t_inv[:, i]
        metrics[f"{name}_rmse"]  = float(np.sqrt(mean_squared_error(tt, pt)))
        metrics[f"{name}_mape"]  = float(safe_mape(tt, pt))
        metrics[f"{name}_r2"]    = float(r2_score_np(tt, pt))

    print(
        f"  Transformer Metrics: \n"
        f"  CPU   RMSE={metrics['cpu_rmse']:.3f}  MAPE={metrics['cpu_mape']:.2f}%  R²={metrics['cpu_r2']:.4f}\n"
        f"  MEM   RMSE={metrics['mem_rmse']:.3f}  MAPE={metrics['mem_mape']:.2f}%  R²={metrics['mem_r2']:.4f}"
    )

    return model, scaler, metrics

# ============================================================================
# MAIN
# ============================================================================

def main():
    sep("CloudFit — Best-in-class Transformer Forecasting pipeline", ch="=")
    os.makedirs(MODEL_DIR, exist_ok=True)
    df_all, clusters = load_data()

    records = []
    
    # We will test training on Cluster 0 & 2 first just for quick execution/demo or do all of them
    # Because of time, I will do all of them but limit the loop to show correctness in dry run if needed.
    # The normal run does all of them.
    for c in clusters:
        sep(f"CLUSTER {c}", ch="*")
        df_c = df_all[df_all["cluster"] == c].copy()
        
        if c in SKIP_CLUSTERS:
            print(f"  [SKIP] Cluster {c}")
            continue
            
        _, _, metrics = train_transformer_cluster(c, df_c)
        if metrics:
            row = {"cluster": c}
            row.update(metrics)
            records.append(row)

    if records:
        df_res = pd.DataFrame(records)
        df_res.to_csv(os.path.join(MODEL_DIR, "transformer_metrics.csv"), index=False)
        print(f"\n  Done! Transformer metrics saved to {MODEL_DIR}")

if __name__ == "__main__":
    main()
