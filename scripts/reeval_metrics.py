"""
CloudFit — Re-evaluate v2 Forecasting Metrics
===============================================
Loads saved v2 LSTM best models + Prophet, re-computes metrics with:
  - MAPE eps=5.0  (filters near-zero actuals more aggressively)
  - SMAPE          (symmetric, handles near-zero gracefully)
  - MAE / RMSE     (primary metrics for research)

No retraining — just inference on the same test split.
"""

import os, sys, warnings, logging
import numpy as np
import pandas as pd
import joblib
import pywt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

# ── Paths ─────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data")
MODEL_DIR   = os.path.join(PROJECT_DIR, "models", "v2")

# ── Same hyperparams as training ──────────────────────────────────────
PRED_LEN  = 72
SEQ_LEN   = 1008
WAVELET   = "db4"
WAV_LVL   = 3
HIDDEN_1  = 256
HIDDEN_2  = 128
HIDDEN_3  = 64
BATCH_SIZE = 256

TRAIN_FRAC = 0.70
VAL_FRAC   = 0.10

SKIP_CLUSTERS = {1}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Metrics ───────────────────────────────────────────────────────────

def safe_mape(y_true, y_pred, eps=5.0):
    """MAPE filtering actuals < eps (avoids near-zero inflation)."""
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

def smape(y_true, y_pred):
    """Symmetric MAPE — handles near-zero values gracefully."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask  = denom > 0.01      # avoid 0/0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)

def within_k(y_true, y_pred, k=10.0):
    return float(np.mean(np.abs(y_true - y_pred) < k) * 100.0)

def r2_np(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / (ss_tot + 1e-10)

# ── Model Architecture (must match training) ─────────────────────────

class TemporalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, 1,   bias=False)
    def forward(self, h):
        return (torch.softmax(self.v(torch.tanh(self.W(h))), dim=1) * h).sum(dim=1)

class WaveletLSTM(nn.Module):
    def __init__(self, pred_len=PRED_LEN):
        super().__init__()
        self.pred_len = pred_len
        self.lstm1 = nn.LSTM(2,        HIDDEN_1, batch_first=True)
        self.drop1 = nn.Dropout(0.25)
        self.lstm2 = nn.LSTM(HIDDEN_1, HIDDEN_2, batch_first=True)
        self.drop2 = nn.Dropout(0.20)
        self.lstm3 = nn.LSTM(HIDDEN_2, HIDDEN_3, batch_first=True)
        self.drop3 = nn.Dropout(0.15)
        self.attn  = TemporalAttention(HIDDEN_3)
        self.norm  = nn.LayerNorm(HIDDEN_3)
        self.fc    = nn.Sequential(
            nn.Linear(HIDDEN_3, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, pred_len * 2))
    def forward(self, x):
        h1, _ = self.lstm1(x);  h1 = self.drop1(h1)
        h2, _ = self.lstm2(h1); h2 = self.drop2(h2)
        h3, _ = self.lstm3(h2); h3 = self.drop3(h3)
        ctx   = self.norm(self.attn(h3))
        return self.fc(ctx).view(-1, self.pred_len, 2)

# ── Dataset ───────────────────────────────────────────────────────────

class WorkloadDataset(Dataset):
    def __init__(self, arr, seq_len, pred_len):
        self.arr = arr.astype(np.float32)
        self.seq_len, self.pred_len = seq_len, pred_len
        self.n = max(0, len(arr) - seq_len - pred_len + 1)
    def __len__(self): return self.n
    def __getitem__(self, i):
        x = self.arr[i:i+self.seq_len]
        y = self.arr[i+self.seq_len:i+self.seq_len+self.pred_len]
        return torch.from_numpy(x), torch.from_numpy(y)

def wavelet_denoise(s):
    c = pywt.wavedec(s, WAVELET, level=WAV_LVL)
    c[-1] = np.zeros_like(c[-1])
    return pywt.waverec(c, WAVELET)[:len(s)]

# ── Compute all metrics for a pair of arrays ──────────────────────────

def compute_metrics(y_true, y_pred, prefix=""):
    d = {}
    d[f"{prefix}rmse"]   = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    d[f"{prefix}mae"]    = float(mean_absolute_error(y_true, y_pred))
    d[f"{prefix}mape"]   = safe_mape(y_true, y_pred, eps=5.0)
    d[f"{prefix}smape"]  = smape(y_true, y_pred)
    d[f"{prefix}acc10"]  = within_k(y_true, y_pred, 10.0)
    d[f"{prefix}acc5"]   = within_k(y_true, y_pred, 5.0)
    d[f"{prefix}r2"]     = r2_np(y_true, y_pred)
    return d

# ── Main ──────────────────────────────────────────────────────────────

def main():
    print("=" * 72)
    print("CloudFit — Re-evaluation with SMAPE + MAPE(eps=5.0)")
    print(f"Device: {device}")
    print("=" * 72)

    # Load data
    df_traces = pd.read_csv(os.path.join(DATA_DIR, "combined_traces.csv"))
    df_labels = pd.read_csv(os.path.join(PROJECT_DIR, "models", "cluster_labels.csv"))
    df = df_traces.merge(df_labels[["provider", "vm_id", "cluster"]],
                         on=["provider", "vm_id"], how="inner")
    df = df.sort_values(["vm_id", "timestamp"]).reset_index(drop=True)
    clusters = sorted(df["cluster"].unique())

    records = []

    for c in clusters:
        print(f"\n{'='*72}")
        print(f"CLUSTER {c}")
        print(f"{'='*72}")

        df_c = df[df["cluster"] == c].copy()
        row  = {"cluster": c, "n_rows": len(df_c)}

        # ── LSTM Re-evaluation ────────────────────────────────────────
        best_path   = os.path.join(MODEL_DIR, f"lstm_cluster_{c}_best.pt")
        scaler_path = os.path.join(MODEL_DIR, f"scaler_cluster_{c}.pkl")

        if c in SKIP_CLUSTERS or not os.path.exists(best_path):
            print(f"  LSTM: SKIPPED (cluster {c})")
            row["lstm_note"] = "SKIPPED"
        else:
            scaler = joblib.load(scaler_path)
            cpu_sm = wavelet_denoise(df_c["cpu_usage_pct"].values.astype(np.float64))
            mem_sm = wavelet_denoise(df_c["memory_usage_pct"].values.astype(np.float64))
            raw    = np.stack([cpu_sm, mem_sm], axis=1)
            scaled = scaler.transform(raw)

            # Test split (same as training)
            n = len(scaled)
            val_end = int(n * TRAIN_FRAC) + int(n * VAL_FRAC)
            te_ds   = WorkloadDataset(scaled[val_end:], SEQ_LEN, PRED_LEN)

            if len(te_ds) == 0:
                print(f"  LSTM: Empty test set")
            else:
                te_ld = DataLoader(te_ds, BATCH_SIZE, shuffle=False, num_workers=0)

                model = WaveletLSTM(pred_len=PRED_LEN).to(device)
                model.load_state_dict(torch.load(best_path, map_location=device))
                model.eval()

                all_p, all_t = [], []
                with torch.no_grad():
                    for bx, by in te_ld:
                        p = model(bx.to(device)).cpu().numpy()
                        all_p.append(p); all_t.append(by.numpy())

                preds = np.concatenate(all_p, 0)
                trues = np.concatenate(all_t, 0)
                B, T, F = preds.shape

                p_inv = np.clip(scaler.inverse_transform(preds.reshape(-1, F)), 0, 100)
                t_inv = np.clip(scaler.inverse_transform(trues.reshape(-1, F)), 0, 100)

                # Per-feature metrics
                for i, name in enumerate(["cpu", "mem"]):
                    m = compute_metrics(t_inv[:, i], p_inv[:, i], f"lstm_{name}_")
                    row.update(m)
                    print(f"  LSTM {name.upper():3s}  RMSE={m[f'lstm_{name}_rmse']:.3f}  "
                          f"MAE={m[f'lstm_{name}_mae']:.3f}  "
                          f"MAPE={m[f'lstm_{name}_mape']:.2f}%  "
                          f"SMAPE={m[f'lstm_{name}_smape']:.2f}%  "
                          f"Acc±10={m[f'lstm_{name}_acc10']:.1f}%  "
                          f"Acc±5={m[f'lstm_{name}_acc5']:.1f}%  "
                          f"R²={m[f'lstm_{name}_r2']:.4f}")

                # Combined
                m_all = compute_metrics(t_inv.flatten(), p_inv.flatten(), "lstm_")
                m_all["lstm_n_test"] = B * T
                row.update(m_all)
                print(f"  LSTM COMB RMSE={m_all['lstm_rmse']:.3f}  "
                      f"MAE={m_all['lstm_mae']:.3f}  "
                      f"MAPE={m_all['lstm_mape']:.2f}%  "
                      f"SMAPE={m_all['lstm_smape']:.2f}%  "
                      f"Acc±10={m_all['lstm_acc10']:.1f}%  "
                      f"R²={m_all['lstm_r2']:.4f}")

        # ── Prophet Re-evaluation ─────────────────────────────────────
        for target, col_name in [("cpu", "cpu_usage_pct"), ("mem", "memory_usage_pct")]:
            pkl_path = os.path.join(MODEL_DIR, f"prophet_{target}_cluster_{c}.pkl")
            if not os.path.exists(pkl_path):
                print(f"  Prophet {target.upper()}: not found")
                continue

            prophet_model = joblib.load(pkl_path)

            n_sample = min(30_000, len(df_c))
            df_s = (df_c.sample(n=n_sample, random_state=42)
                    .sort_values("timestamp").reset_index(drop=True))
            df_p = pd.DataFrame({"ds": pd.to_datetime(df_s["timestamp"]),
                                 "y":  df_s[col_name].clip(lower=0.01)})
            train_end = int(len(df_p) * 0.80)
            df_test   = df_p.iloc[train_end:].copy()

            fc    = prophet_model.predict(df_test[["ds"]])
            preds = fc["yhat"].values
            trues = df_test["y"].values

            m_p = compute_metrics(trues, preds, f"prophet_{target}_")
            row.update(m_p)
            print(f"  Prophet {target.upper():3s}  RMSE={m_p[f'prophet_{target}_rmse']:.3f}  "
                  f"MAE={m_p[f'prophet_{target}_mae']:.3f}  "
                  f"MAPE={m_p[f'prophet_{target}_mape']:.2f}%  "
                  f"SMAPE={m_p[f'prophet_{target}_smape']:.2f}%  "
                  f"Acc±10={m_p[f'prophet_{target}_acc10']:.1f}%  "
                  f"R²={m_p[f'prophet_{target}_r2']:.4f}")

        # ── Ensemble weights ──────────────────────────────────────────
        ens_path = os.path.join(MODEL_DIR, f"ensemble_weights_cluster_{c}.pkl")
        if os.path.exists(ens_path):
            w = joblib.load(ens_path)
            row["ens_lstm"]    = w.get("lstm", 0)
            row["ens_prophet"] = w.get("prophet", 1)

        records.append(row)

    # ── Global Summary ────────────────────────────────────────────────
    df_res = pd.DataFrame(records)

    print("\n" + "=" * 72)
    print("GLOBAL WEIGHTED-AVERAGE METRICS  (v2 — re-evaluated)")
    print("=" * 72)

    w_col = "lstm_n_test"
    w = df_res[w_col].fillna(0) if w_col in df_res.columns else pd.Series(1, index=df_res.index)
    w = w / w.sum() if w.sum() > 0 else pd.Series(1/len(df_res), index=df_res.index)

    header = f"  {'Model':<20s}  {'RMSE':>7s}  {'MAE':>7s}  {'MAPE%':>7s}  {'SMAPE%':>7s}  {'Acc±10':>7s}  {'Acc±5':>7s}  {'R²':>7s}"
    sep_line = f"  {'-'*20}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}"
    print(header)
    print(sep_line)

    for label, pfx in [
        ("LSTM Combined",  "lstm_"),
        ("LSTM CPU",       "lstm_cpu_"),
        ("LSTM Memory",    "lstm_mem_"),
        ("Prophet CPU",    "prophet_cpu_"),
        ("Prophet Memory", "prophet_mem_"),
    ]:
        cols = [f"{pfx}{m}" for m in ["rmse","mae","mape","smape","acc10","acc5","r2"]]
        avail = [c2 for c2 in cols if c2 in df_res.columns]
        sub   = df_res[avail].dropna()
        if sub.empty:
            print(f"  {label:<20s}  {'N/A':>7s}")
            continue

        vals = []
        for c2 in cols:
            if c2 in sub.columns:
                v = float((df_res.loc[sub.index, c2] * w.loc[sub.index]).sum() / w.loc[sub.index].sum())
                vals.append(f"{v:>7.2f}")
            else:
                vals.append(f"{'—':>7s}")
        print(f"  {label:<20s}  " + "  ".join(vals))

    # Save
    out_path = os.path.join(MODEL_DIR, "forecasting_metrics.csv")
    df_res.to_csv(out_path, index=False)
    print(f"\n  Saved → {out_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
