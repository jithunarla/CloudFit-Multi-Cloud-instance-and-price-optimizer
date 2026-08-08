"""
CloudFit — Interactive Demo Dashboard
Run with: streamlit run app.py
"""

import os
import sys
import warnings
import logging
import io

import numpy as np
import pandas as pd
import joblib
import pywt
import torch
import torch.nn as nn
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
MODEL_V2    = os.path.join(BASE_DIR, "models", "v2")
SVM_DIR     = os.path.join(BASE_DIR, "models", "svm_baseline")
DATA_DIR    = os.path.join(BASE_DIR, "data")

sys.path.insert(0, BASE_DIR)

# ── Streamlit page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="CloudFit — Multi-Cloud Optimizer",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ──────────────────────────────────────────────────────────────────
SEQ_LEN   = 1008
PRED_LEN  = 72
SVM_SEQ   = 336          # SVM uses shorter lookback
WAVELET   = "db4"
WAV_LVL   = 3
HIDDEN_1  = 256
HIDDEN_2  = 128
HIDDEN_3  = 64

TIMESTAMP_FORMATS = [
    "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M:%S",
    "%Y/%m/%d %H:%M", "%Y-%m-%dT%H:%M:%S",
]

WORKLOAD_ICONS = {
    "web_server"       : "🌐",
    "microservices"    : "⚙️",
    "ml_training"      : "🤖",
    "batch_hpc"        : "🔬",
    "batch_processing" : "🔬",
    "database"         : "🗄️",
    "stream_processing": "📡",
    "hpc_compute"      : "🖥️",
    "idle_devtest"     : "🧪",
}

# Meaningful cluster type names based on workload profiles
CLUSTER_TYPE_MAP = {
    0: "Web Server",
    1: "Idle / Dev-Test",
    2: "Microservices",
    3: "Batch Processing",
    4: "Database",
    5: "Stream Processing",
    6: "HPC Compute",
}

CLUSTER_ICON_MAP = {
    0: "🌐", 1: "🧪", 2: "⚙️", 3: "🔬", 4: "🗄️", 5: "📡", 6: "🖥️",
}

def cluster_display(c):
    """Returns '1 — Web Server' style display label (1-indexed)."""
    ctype = CLUSTER_TYPE_MAP.get(c, "General Purpose")
    return f"{c + 1} — {ctype}"

PROVIDER_COLORS = {"AWS": "#FF9900", "AZURE": "#0078D4", "Azure": "#0078D4", "GCP": "#4285F4"}

# ── LSTM Architecture (must match training) ────────────────────────────────────
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)
    def forward(self, h):
        scores  = self.v(torch.tanh(self.W(h)))
        weights = torch.softmax(scores, dim=1)
        return (weights * h).sum(dim=1)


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
            nn.Linear(128, pred_len * 2),
        )
    def forward(self, x):
        h1, _ = self.lstm1(x);  h1 = self.drop1(h1)
        h2, _ = self.lstm2(h1); h2 = self.drop2(h2)
        h3, _ = self.lstm3(h2); h3 = self.drop3(h3)
        ctx    = self.attn(h3);  ctx = self.norm(ctx)
        return self.fc(ctx).view(-1, self.pred_len, 2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── SVM Architecture (must match train_svm_baseline.py) ─────────────────────
class LinearSVR(nn.Module):
    def __init__(self, input_features, output_features):
        super().__init__()
        self.linear = nn.Linear(input_features, output_features)
    def forward(self, x):
        B = x.size(0)
        x_flat = x.view(B, -1)
        out_flat = self.linear(x_flat)
        return out_flat.view(B, PRED_LEN, 2)

# ── Cached model loaders ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_clustering_models():
    km     = joblib.load(os.path.join(MODEL_DIR, "kmeans_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    meta   = joblib.load(os.path.join(MODEL_DIR, "clustering_meta.pkl"))
    return km, scaler, meta["feature_cols"]

@st.cache_resource(show_spinner=False)
def load_lstm(cluster_id):
    path = os.path.join(MODEL_V2, f"lstm_cluster_{cluster_id}_best.pt")
    if not os.path.exists(path):
        path = os.path.join(MODEL_DIR, f"lstm_cluster_{cluster_id}_best.pt")
    if not os.path.exists(path):
        return None
    m = WaveletLSTM(pred_len=PRED_LEN).to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    return m

@st.cache_resource(show_spinner=False)
def load_svm(cluster_id):
    """Load the SVM baseline model for memory forecasting."""
    path = os.path.join(SVM_DIR, f"svm_cluster_{cluster_id}_best.pt")
    if not os.path.exists(path):
        return None
    m = LinearSVR(input_features=SVM_SEQ * 2, output_features=PRED_LEN * 2).to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    return m

@st.cache_resource(show_spinner=False)
def load_svm_scaler(cluster_id):
    path = os.path.join(SVM_DIR, f"scaler_svm_cluster_{cluster_id}.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_resource(show_spinner=False)
def load_prophet(cluster_id, target):
    path = os.path.join(MODEL_V2, f"prophet_{target}_cluster_{cluster_id}.pkl")
    if not os.path.exists(path):
        path = os.path.join(MODEL_DIR, f"prophet_{target}_cluster_{cluster_id}.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_resource(show_spinner=False)
def load_forecast_scaler(cluster_id):
    path = os.path.join(MODEL_V2, f"scaler_cluster_{cluster_id}.pkl")
    if not os.path.exists(path):
        path = os.path.join(MODEL_DIR, f"scaler_cluster_{cluster_id}.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_data(show_spinner=False)
def load_cost_report():
    path = os.path.join(MODEL_DIR, "cost_report.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_forecasting_metrics():
    path = os.path.join(MODEL_V2, "forecasting_metrics.csv")
    if not os.path.exists(path):
        path = os.path.join(MODEL_DIR, "forecasting_metrics.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_xgboost_metrics():
    path = os.path.join(MODEL_DIR, "xgboost_cost_metrics.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

@st.cache_resource(show_spinner=False)
def load_xgboost_model():
    path = os.path.join(MODEL_DIR, "xgboost_cost_model.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_resource(show_spinner=False)
def load_xgboost_classifier():
    path = os.path.join(MODEL_DIR, "xgboost_savings_model.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_data(show_spinner=False)
def load_pricing_catalogue():
    """Load and clean the unified pricing catalogue."""
    path = os.path.join(DATA_DIR, "unified_pricing.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["provider"] = df["provider"].str.strip().str.upper()
    df["vcpus"] = pd.to_numeric(df["vcpus"], errors="coerce")
    df["memory_gb"] = pd.to_numeric(df["memory_gb"], errors="coerce")
    df["on_demand_price"] = pd.to_numeric(df["on_demand_price"], errors="coerce")
    df = df.dropna(subset=["vcpus", "memory_gb", "on_demand_price"])
    df = df[df["on_demand_price"] > 0]
    return df


def compute_dynamic_cost_savings(vm_features: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cost recommendations DYNAMICALLY from uploaded data.
    Uses XGBoost pricing model + unified pricing catalogue.
    Builds cluster profiles from the live vm_features, not a static file.
    """
    HEADROOM = 1.20
    HOURS_PER_MONTH = 730
    REFERENCE_RAM_GB = 16.0
    OVER_PROV_THRESHOLD = 0.40
    BASELINE_INSTANCES = {
        "AWS":   {"type": "m5.xlarge",       "vcpus": 4, "mem_gb": 16.0, "price": 0.1920},
        "AZURE": {"type": "Standard_D4s_v3", "vcpus": 4, "mem_gb": 16.0, "price": 0.1920},
        "GCP":   {"type": "n2-standard-4",   "vcpus": 4, "mem_gb": 16.0, "price": 0.1906},
    }

    # Load models and pricing catalogue
    xgb_bundle = load_xgboost_model()
    clf_bundle = load_xgboost_classifier()
    df_pricing = load_pricing_catalogue()
    if df_pricing.empty:
        return pd.DataFrame()

    has_xgb = xgb_bundle is not None
    if has_xgb:
        pricing_model = xgb_bundle["model"]
        le_provider   = xgb_bundle["le_provider"]
        le_family     = xgb_bundle["le_family"]

    # Build cluster profiles from the UPLOADED data
    cluster_profiles = vm_features.groupby("cluster").agg(
        avg_cpu=("avg_cpu", "mean"),
        std_cpu=("std_cpu", "mean"),
        max_cpu=("max_cpu", "max"),
        avg_mem=("avg_mem", "mean"),
        std_mem=("std_mem", "mean"),
        max_mem=("max_mem", "max"),
        n_vms=("vm_id", "nunique"),
    ).reset_index()

    providers = ["AWS", "AZURE", "GCP"]
    records = []

    for _, row in cluster_profiles.iterrows():
        c       = int(row["cluster"])
        avg_cpu = float(row["avg_cpu"])
        avg_mem = float(row["avg_mem"])
        std_cpu = float(row["std_cpu"])
        std_mem = float(row["std_mem"])
        max_cpu = float(row["max_cpu"])
        max_mem = float(row["max_mem"])
        n_vms   = int(row["n_vms"])

        # Forecast peak using statistical approach
        peak_cpu = min(100, max(avg_cpu + 2 * std_cpu, max_cpu))
        peak_mem = min(100, max(avg_mem + 2 * std_mem, max_mem))

        # Required resources with headroom
        need_vcpus  = max(1, int(np.ceil((peak_cpu / 100) * 4 * HEADROOM)))
        need_mem_gb = max(0.5, (peak_mem / 100) * REFERENCE_RAM_GB * HEADROOM)

        # Classify workload family
        ratio = avg_cpu / (avg_mem + 1e-3)
        if ratio > 2.5 and avg_cpu > 20:
            family = "compute_optimized"
        elif ratio < 0.4 and avg_mem > 30:
            family = "memory_optimized"
        else:
            family = "general_purpose"

        # Over-provisioning detection using XGBoost classifier
        if clf_bundle is not None:
            clf = clf_bundle["model"]
            cpu_util_ratio  = avg_cpu / (max_cpu + 1e-6)
            mem_util_ratio  = avg_mem / (max_mem + 1e-6)
            cpu_volatility  = std_cpu / (avg_cpu + 1e-6)
            mem_volatility  = std_mem / (avg_mem + 1e-6)
            cpu_mem_ratio   = avg_cpu / (avg_mem + 1e-6)
            peak_headroom_v = (max_cpu + max_mem) / 2.0
            clf_features = np.array([[avg_cpu, std_cpu, max_cpu, avg_mem, std_mem, max_mem,
                                       cpu_util_ratio, mem_util_ratio, cpu_volatility,
                                       mem_volatility, cpu_mem_ratio, peak_headroom_v]])
            over_prov = bool(clf.predict(clf_features)[0])
        else:
            over_prov = (avg_cpu / 100.0 < OVER_PROV_THRESHOLD and
                         avg_mem / 100.0 < OVER_PROV_THRESHOLD)

        rec = {
            "cluster": c, "n_vms": n_vms,
            "avg_cpu_pct": round(avg_cpu, 2), "avg_mem_pct": round(avg_mem, 2),
            "forecast_peak_cpu": round(peak_cpu, 2), "forecast_peak_mem": round(peak_mem, 2),
            "need_vcpus": need_vcpus, "need_mem_gb": round(need_mem_gb, 1),
            "workload_family": family, "over_provisioned": over_prov,
        }

        total_cur = 0.0
        total_rec = 0.0

        for prov in providers:
            bl        = BASELINE_INSTANCES[prov]
            cur_price = bl["price"]
            cur_type  = bl["type"]

            # XGBoost price prediction (for validation)
            xgb_price = cur_price
            if has_xgb:
                try:
                    prov_enc   = le_provider.transform([prov])[0]
                    family_enc = le_family.transform([family])[0]
                except ValueError:
                    prov_enc   = 0
                    family_enc = 0
                mem_per_vcpu = need_mem_gb / (need_vcpus + 1e-6)
                vcpu_x_mem   = need_vcpus * need_mem_gb
                x_pred = np.array([[need_vcpus, need_mem_gb, prov_enc, family_enc,
                                    mem_per_vcpu, vcpu_x_mem]])
                xgb_price = max(0.001, float(pricing_model.predict(x_pred)[0]))

            # Find actual cheapest from pricing catalogue
            sub = df_pricing[
                (df_pricing["provider"].str.upper() == prov) &
                (df_pricing["vcpus"] >= need_vcpus) &
                (df_pricing["memory_gb"] >= need_mem_gb)
            ]
            capped = sub[
                (sub["vcpus"] <= need_vcpus * 4) &
                (sub["memory_gb"] <= need_mem_gb * 4)
            ]
            if not capped.empty:
                sub = capped
            sub = sub.sort_values("on_demand_price")

            if len(sub) > 0:
                final_price = float(sub.iloc[0]["on_demand_price"])
                rec_type    = sub.iloc[0]["instance_type"]
                rec_vcpus   = int(sub.iloc[0]["vcpus"])
                rec_mem     = float(sub.iloc[0]["memory_gb"])
            else:
                final_price = cur_price
                rec_type    = "unknown"
                rec_vcpus   = need_vcpus
                rec_mem     = need_mem_gb

            savings_hr    = (cur_price - final_price) * n_vms
            savings_month = savings_hr * HOURS_PER_MONTH
            total_cur += cur_price * n_vms
            total_rec += final_price * n_vms

            p = prov.lower()
            rec[f"{p}_current_type"]  = cur_type
            rec[f"{p}_current_price"] = round(cur_price, 4)
            rec[f"{p}_rec_type"]      = rec_type
            rec[f"{p}_rec_vcpus"]     = rec_vcpus
            rec[f"{p}_rec_mem_gb"]    = round(rec_mem, 1)
            rec[f"{p}_rec_price"]     = round(final_price, 4)
            rec[f"{p}_savings_hr"]    = round(savings_hr, 4)
            rec[f"{p}_savings_month"] = round(savings_month, 2)

        rec["total_current_hr"]    = round(total_cur, 4)
        rec["total_rec_hr"]        = round(total_rec, 4)
        rec["total_savings_hr"]    = round(total_cur - total_rec, 4)
        rec["total_savings_month"] = round((total_cur - total_rec) * HOURS_PER_MONTH, 2)
        records.append(rec)

    return pd.DataFrame(records)


SKIP_CLUSTERS_DEMO = {1}  # Cluster 1 excluded (insufficient data)

# ── Cleaning helpers ───────────────────────────────────────────────────────────
def parse_ts(s):
    if pd.isna(s): return pd.NaT
    for fmt in TIMESTAMP_FORMATS:
        try: return datetime.strptime(str(s).strip(), fmt)
        except: pass
    return pd.NaT

def clean_df(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    r = {}
    n_raw = len(df_raw)

    df = df_raw.dropna(how="all")
    r["empty_rows"] = n_raw - len(df)

    str_cols = df.select_dtypes("object").columns
    df[str_cols] = df[str_cols].apply(lambda c: c.str.strip() if c.dtype == object else c)

    before = len(df)
    df = df[df["vm_id"].notna() & (df["vm_id"].astype(str) != "")]
    r["missing_vm_id"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates()
    r["duplicates"] = before - len(df)

    df["timestamp_parsed"] = df["timestamp"].apply(parse_ts)
    r["bad_timestamps"] = df["timestamp_parsed"].isna().sum()
    df = df[df["timestamp_parsed"].notna()]
    df["timestamp"]     = df["timestamp_parsed"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["timestamp_sec"] = df["timestamp_parsed"].astype(np.int64) // 10**9
    df.drop(columns=["timestamp_parsed"], inplace=True)

    for col in ["cpu_usage_pct", "memory_usage_pct"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    r["cpu_clipped"] = int(((df["cpu_usage_pct"] < 0) | (df["cpu_usage_pct"] > 100)).sum())
    r["mem_clipped"] = int(((df["memory_usage_pct"] < 0) | (df["memory_usage_pct"] > 100)).sum())
    df["cpu_usage_pct"]    = df["cpu_usage_pct"].clip(0, 100)
    df["memory_usage_pct"] = df["memory_usage_pct"].clip(0, 100)

    nan_before = df[["cpu_usage_pct","memory_usage_pct"]].isna().sum().sum()
    df = df.sort_values(["vm_id","timestamp_sec"])
    df[["cpu_usage_pct","memory_usage_pct"]] = (
        df.groupby("vm_id")[["cpu_usage_pct","memory_usage_pct"]]
        .transform(lambda s: s.ffill().bfill())
    )
    r["nan_filled"] = int(nan_before - df[["cpu_usage_pct","memory_usage_pct"]].isna().sum().sum())

    keep = ["provider","vm_id","workload_type","timestamp","timestamp_sec",
            "cpu_usage_pct","memory_usage_pct"]
    extra = [c for c in df.columns if c not in keep]
    r["extra_cols"] = extra
    df = df[[c for c in keep if c in df.columns]].copy()

    prov_map = {"AZURE": "Azure", "AWS": "AWS", "GCP": "GCP"}
    df["provider"]      = df["provider"].str.upper().map(prov_map).fillna(df["provider"])
    df["workload_type"] = df["workload_type"].str.lower()

    r["clean_rows"] = len(df)
    r["raw_rows"]   = n_raw
    return df, r

def assign_clusters(df_clean: pd.DataFrame, km, scaler, feature_cols) -> pd.DataFrame:
    feat = df_clean.groupby(["provider","vm_id","workload_type"]).agg(
        avg_cpu=("cpu_usage_pct","mean"), std_cpu=("cpu_usage_pct","std"),
        max_cpu=("cpu_usage_pct","max"), avg_mem=("memory_usage_pct","mean"),
        std_mem=("memory_usage_pct","std"), max_mem=("memory_usage_pct","max"),
    ).reset_index().fillna(0)
    X = scaler.transform(feat[feature_cols])
    feat["cluster"] = km.predict(X)
    return feat

def wavelet_denoise(series):
    coeffs = pywt.wavedec(series, WAVELET, level=WAV_LVL)
    coeffs[-1] = np.zeros_like(coeffs[-1])
    return pywt.waverec(coeffs, WAVELET)[:len(series)]

def run_lstm_forecast(cluster_id, df_cluster):
    model  = load_lstm(cluster_id)
    fscaler= load_forecast_scaler(cluster_id)
    if model is None or fscaler is None:
        return None, None

    # Aggregate per-timestamp means across VMs for a proper time series
    df_agg = df_cluster.sort_values("timestamp_sec")
    df_agg = df_agg.groupby("timestamp_sec").agg(
        cpu_usage_pct=("cpu_usage_pct", "mean"),
        memory_usage_pct=("memory_usage_pct", "mean"),
    ).reset_index().sort_values("timestamp_sec")

    cpu_raw = df_agg["cpu_usage_pct"].values.astype(float)
    mem_raw = df_agg["memory_usage_pct"].values.astype(float)

    # Pad if needed (demo data may have fewer than SEQ_LEN timesteps)
    n_ts = len(cpu_raw)
    if n_ts < 32:
        return None, None  # too short even for padding

    if n_ts < SEQ_LEN:
        # Tile (repeat) data to fill SEQ_LEN window
        repeats = (SEQ_LEN // n_ts) + 1
        cpu_raw = np.tile(cpu_raw, repeats)[:SEQ_LEN]
        mem_raw = np.tile(mem_raw, repeats)[:SEQ_LEN]
    else:
        cpu_raw = cpu_raw[-SEQ_LEN:]
        mem_raw = mem_raw[-SEQ_LEN:]

    cpu = wavelet_denoise(cpu_raw)
    mem = wavelet_denoise(mem_raw)
    raw = np.stack([cpu, mem], axis=1)

    scaled = fscaler.transform(raw)
    seq    = scaled[-SEQ_LEN:]
    x      = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_sc = model(x).cpu().numpy()[0]
    pred = fscaler.inverse_transform(pred_sc.reshape(-1, 2))
    pred = np.clip(pred, 0, 100)

    # Original data for "actual" comparison
    orig = np.stack([df_agg["cpu_usage_pct"].values[-PRED_LEN:].astype(float),
                     df_agg["memory_usage_pct"].values[-PRED_LEN:].astype(float)], axis=1)
    actual = np.clip(orig, 0, 100) if len(orig) >= PRED_LEN else None
    return pred, actual

def run_svm_forecast(cluster_id, df_cluster):
    """Run SVM baseline prediction for memory forecasting."""
    model  = load_svm(cluster_id)
    fscaler= load_svm_scaler(cluster_id)
    if model is None or fscaler is None:
        return None

    df_agg = df_cluster.sort_values("timestamp_sec")
    df_agg = df_agg.groupby("timestamp_sec").agg(
        cpu_usage_pct=("cpu_usage_pct", "mean"),
        memory_usage_pct=("memory_usage_pct", "mean"),
    ).reset_index().sort_values("timestamp_sec")

    cpu_raw = df_agg["cpu_usage_pct"].values.astype(float)
    mem_raw = df_agg["memory_usage_pct"].values.astype(float)

    n_ts = len(cpu_raw)
    if n_ts < 32:
        return None

    if n_ts < SVM_SEQ:
        repeats = (SVM_SEQ // n_ts) + 1
        cpu_raw = np.tile(cpu_raw, repeats)[:SVM_SEQ]
        mem_raw = np.tile(mem_raw, repeats)[:SVM_SEQ]
    else:
        cpu_raw = cpu_raw[-SVM_SEQ:]
        mem_raw = mem_raw[-SVM_SEQ:]

    cpu = wavelet_denoise(cpu_raw)
    mem = wavelet_denoise(mem_raw)
    raw = np.stack([cpu, mem], axis=1)

    scaled = fscaler.transform(raw)
    seq    = scaled[-SVM_SEQ:]
    x      = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_sc = model(x).cpu().numpy()[0]
    pred = fscaler.inverse_transform(pred_sc.reshape(-1, 2))
    pred = np.clip(pred, 0, 100)
    return pred

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0a0e1a; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #0f1629; border-right: 1px solid #1e2d4e; }
.main-title {
    font-size: 2.6rem; font-weight: 800; letter-spacing: -1px;
    background: linear-gradient(135deg, #00d4ff, #0078ff, #7b2ff7);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}
.sub-title { color: #8899bb; font-size: 1rem; margin-top: 0; }
.metric-card {
    background: linear-gradient(135deg, #0f1a2e, #162040);
    border: 1px solid #1e3060; border-radius: 12px;
    padding: 1.2rem 1.5rem; text-align: center;
}
.metric-val  { font-size: 2rem; font-weight: 700; color: #00d4ff; }
.metric-label{ font-size: 0.8rem; color: #8899bb; margin-top: 4px; }
.cluster-card {
    background: #0f1a2e; border: 1px solid #1e3060;
    border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 0.6rem;
}
.tag-save  { background: #0d3b2e; color: #00e676; border-radius: 6px; padding: 2px 8px; font-size:0.8rem; }
.tag-upsize{ background: #3b1a0d; color: #ff9800; border-radius: 6px; padding: 2px 8px; font-size:0.8rem; }
.tag-same  { background: #1a1a2e; color: #aaa;    border-radius: 6px; padding: 2px 8px; font-size:0.8rem; }
.clean-stat{ background:#111927; border-radius:8px; padding:0.7rem 1rem; margin:4px 0; font-size:0.85rem; color:#cdd5f0; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ☁️ CloudFit")
    st.markdown("**Multi-Cloud Workload Optimizer**")
    st.markdown("---")
    st.markdown("### Pipeline")
    st.markdown("✅ Stage 1 · K-Means Clustering")
    st.markdown("✅ Stage 2 · Wavelet-LSTM + Prophet")
    st.markdown("✅ Stage 3 · Cost Recommendation")
    st.markdown("✅ Stage 3.5 · XGBoost Cost Regressor")
    st.markdown("---")
    st.caption(f"Device: `{device}`")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">☁️ CloudFit</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Multi-Cloud Workload Intelligence · Forecast · Right-size · Save</p>', unsafe_allow_html=True)
st.markdown("---")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📤 Upload & Clean",
    "🔍 Cluster Assignment",
    "📈 Forecasting",
    "💰 Cost Savings",
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — UPLOAD & CLEAN
# ════════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Upload VM Log Files")
    st.markdown("Upload 1–3 CSV monitoring logs. The pipeline auto-cleans them before analysis.")

    uploaded = st.file_uploader(
        "Drop CSV files here", type="csv",
        accept_multiple_files=True,
        help="Use the 3 demo logs from data/demo_logs/ — or bring your own!"
    )

    if not uploaded:
        st.info("👆 Upload at least one CSV file to begin. Use the demo logs from `data/demo_logs/`.")
        st.stop()

    all_clean, all_reports = [], []
    cols = st.columns(min(len(uploaded), 3))

    for i, f in enumerate(uploaded):
        raw_df = pd.read_csv(f, dtype=str)
        clean, report = clean_df(raw_df)
        all_clean.append(clean)
        all_reports.append((f.name, report))

        with cols[i % 3]:
            pct_kept = report["clean_rows"] / max(report["raw_rows"], 1) * 100
            provider  = clean["provider"].iloc[0] if len(clean) else "?"
            color     = PROVIDER_COLORS.get(provider, "#aaa")

            st.markdown(f"""
            <div class="cluster-card" style="border-color:{color}44">
              <b style="color:{color}">{provider}</b> &nbsp;
              <span style="color:#cdd5f0;font-size:0.95rem">{f.name}</span>
              <br><br>
              <span class="metric-val" style="font-size:1.4rem">{report['clean_rows']:,}</span>
              <span style="color:#8899bb;font-size:0.8rem"> rows kept ({pct_kept:.1f}%)</span>
              <br>
            </div>""", unsafe_allow_html=True)

            with st.expander("Cleaning Report"):
                items = [
                    ("Empty rows dropped",   report["empty_rows"]),
                    ("Missing vm_id dropped",report["missing_vm_id"]),
                    ("Duplicates removed",   report["duplicates"]),
                    ("Bad timestamps",       report["bad_timestamps"]),
                    ("CPU values clipped",   report["cpu_clipped"]),
                    ("Mem values clipped",   report["mem_clipped"]),
                    ("NaN values filled",    report["nan_filled"]),
                    ("Extra cols removed",   len(report["extra_cols"])),
                ]
                for label, val in items:
                    badge = "🔴" if val > 0 else "🟢"
                    st.markdown(f'<div class="clean-stat">{badge} {label}: <b>{val}</b></div>',
                                unsafe_allow_html=True)
                if report["extra_cols"]:
                    st.caption(f"Removed: {report['extra_cols']}")

    combined = pd.concat(all_clean, ignore_index=True)
    st.session_state["combined_df"] = combined

    st.markdown("---")
    st.markdown("### Combined Dataset Preview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows",    f"{len(combined):,}")
    c2.metric("Unique VMs",    f"{combined['vm_id'].nunique():,}")
    c3.metric("Providers",     f"{combined['provider'].nunique()}")
    c4.metric("NaN Remaining", f"{combined.isnull().sum().sum()}")

    # Provider distribution pie
    prov_counts = combined["provider"].value_counts().reset_index()
    prov_counts.columns = ["provider", "rows"]
    fig_pie = px.pie(prov_counts, names="provider", values="rows",
                     color="provider",
                     color_discrete_map=PROVIDER_COLORS,
                     hole=0.5, title="Rows by Provider")
    fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#cdd5f0", showlegend=True)
    st.plotly_chart(fig_pie, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — CLUSTER ASSIGNMENT
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🔍 Cluster Assignment")
    combined = st.session_state.get("combined_df")
    if combined is None:
        st.warning("Upload files first.")
        st.stop()

    with st.spinner("Loading K-Means model and assigning clusters..."):
        try:
            km, clust_scaler, feat_cols = load_clustering_models()
            vm_feat = assign_clusters(combined, km, clust_scaler, feat_cols)
            st.session_state["vm_features"] = vm_feat
        except Exception as e:
            st.error(f"Clustering error: {e}")
            st.stop()

    clusters_found = sorted(vm_feat["cluster"].unique())
    display_clusters = [f"Cluster {c+1}" for c in clusters_found]
    st.success(f"✅ {len(vm_feat)} VMs assigned to {len(clusters_found)} cluster(s): {display_clusters}")

    # Summary cards
    cols = st.columns(len(clusters_found))
    cl_profiles = pd.read_csv(os.path.join(MODEL_DIR, "cluster_profiles.csv")) \
                  if os.path.exists(os.path.join(MODEL_DIR, "cluster_profiles.csv")) else pd.DataFrame()

    for i, c in enumerate(clusters_found):
        sub = vm_feat[vm_feat["cluster"] == c]
        ctype = CLUSTER_TYPE_MAP.get(c, "General Purpose")
        icon = CLUSTER_ICON_MAP.get(c, "⚡")
        avg_cpu = sub["avg_cpu"].mean()
        avg_mem = sub["avg_mem"].mean()
        with cols[i]:
            st.markdown(f"""
            <div class="cluster-card">
              <b style="color:#00d4ff">Cluster {c+1}</b> &nbsp; {icon}<br>
              <span style="color:#8899bb;font-size:0.8rem">{ctype}</span><br><br>
              <span style="color:#fff;font-size:0.9rem">🖥️ {len(sub)} VMs</span><br>
              <span style="color:#fff;font-size:0.9rem">CPU avg: {avg_cpu:.1f}%</span><br>
              <span style="color:#fff;font-size:0.9rem">MEM avg: {avg_mem:.1f}%</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Scatter: avg_cpu vs avg_mem coloured by cluster
    vm_feat_disp = vm_feat.copy()
    vm_feat_disp["cluster_label"] = vm_feat_disp["cluster"].apply(lambda c: f"Cluster {c+1}")
    fig_sc = px.scatter(vm_feat_disp, x="avg_cpu", y="avg_mem", color="cluster_label",
                        symbol="provider" if "provider" in vm_feat_disp.columns else None,
                        size="max_cpu", hover_data=["vm_id","workload_type"],
                        title="VM Cluster Map — CPU vs Memory Utilisation",
                        labels={"avg_cpu":"Avg CPU %", "avg_mem":"Avg Memory %", "cluster_label":"Cluster"},
                        color_continuous_scale="Viridis")
    fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0a1020",
                         font_color="#cdd5f0")
    st.plotly_chart(fig_sc, use_container_width=True)

    with st.expander("Full VM → Cluster Table"):
        st.dataframe(vm_feat.round(2), use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — FORECASTING
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📈 6-Hour Ensemble Forecast")
    combined  = st.session_state.get("combined_df")
    vm_feat   = st.session_state.get("vm_features")
    if combined is None or vm_feat is None:
        st.warning("Complete Upload and Clustering first.")
        st.stop()

    clusters_found = sorted([c for c in vm_feat["cluster"].unique() if c not in SKIP_CLUSTERS_DEMO])
    if not clusters_found:
        st.warning("No forecastable clusters found (Cluster 1 excluded due to insufficient data).")
        st.stop()
    sel_cluster = st.selectbox("Select Cluster to Forecast", clusters_found,
                               format_func=lambda c: f"Cluster {c+1} — {CLUSTER_TYPE_MAP.get(c, 'General')}")

    vm_sub = vm_feat[vm_feat["cluster"] == sel_cluster]["vm_id"]
    df_c   = combined[combined["vm_id"].isin(vm_sub)].sort_values("timestamp")

    # Try v2 ensemble weights first, then v1
    ens_path_v2 = os.path.join(MODEL_V2, f"ensemble_weights_cluster_{sel_cluster}.pkl")
    ens_path_v1 = os.path.join(MODEL_DIR, f"ensemble_weights_cluster_{sel_cluster}.pkl")
    ens_path = ens_path_v2 if os.path.exists(ens_path_v2) else ens_path_v1
    ens_weights = joblib.load(ens_path) if os.path.exists(ens_path) else {"lstm": 0.5, "prophet": 0.5}

    col_w1, col_w2, col_w3 = st.columns(3)
    col_w1.metric("LSTM Weight (CPU)",    f"{ens_weights['lstm']:.1%}")
    col_w2.metric("Prophet Weight (CPU)", f"{ens_weights['prophet']:.1%}")
    col_w3.metric("SVM (Memory)", "100%")

    with st.spinner(f"Running Wavelet-LSTM inference for Cluster {sel_cluster+1}..."):
        lstm_pred, lstm_actual = run_lstm_forecast(sel_cluster, df_c)

    with st.spinner(f"Running SVM baseline inference for memory..."):
        svm_pred = run_svm_forecast(sel_cluster, df_c)

    # Timestamps for forecast horizon
    last_ts = pd.to_datetime(df_c["timestamp"].max())
    future_ts = pd.date_range(last_ts, periods=PRED_LEN + 1, freq="5min")[1:]

    has_lstm = lstm_pred is not None
    has_svm  = svm_pred is not None

    # ═══ CPU Forecast Chart (LSTM + Prophet Ensemble) ═══
    fig_cpu = go.Figure()
    if has_lstm:
        if lstm_actual is not None:
            fig_cpu.add_trace(go.Scatter(
                x=future_ts, y=lstm_actual[:len(future_ts), 0],
                name="Actual CPU", line=dict(color="#ffffff", width=1.5, dash="dot"),
                opacity=0.6))
        fig_cpu.add_trace(go.Scatter(
            x=future_ts, y=lstm_pred[:, 0],
            name="LSTM Wavelet Forecast", line=dict(color="#00d4ff", width=2.5)))

    p_cpu = load_prophet(sel_cluster, "cpu")
    if p_cpu is not None:
        try:
            future_df = pd.DataFrame({"ds": pd.date_range(last_ts, periods=PRED_LEN+1, freq="5min")[1:]})
            fc = p_cpu.predict(future_df)
            fig_cpu.add_trace(go.Scatter(
                x=future_ts, y=fc["yhat"].values,
                name="Prophet Seasonality", line=dict(color="#ff9800", width=2, dash="dash")))
            if has_lstm:
                ensemble_cpu = (ens_weights["lstm"] * lstm_pred[:, 0] +
                                ens_weights["prophet"] * fc["yhat"].values[:PRED_LEN])
                fig_cpu.add_trace(go.Scatter(
                    x=future_ts, y=ensemble_cpu,
                    name="Ensemble Forecast", line=dict(color="#7b2ff7", width=3)))
        except:
            pass

    fig_cpu.update_layout(
        title=f"Cluster {sel_cluster+1} — CPU Forecast (LSTM+Prophet Ensemble, Next 6h)",
        xaxis_title="Time", yaxis_title="CPU Usage (%)",
        yaxis=dict(range=[0, 105]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0a1020",
        font_color="#cdd5f0", legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_cpu, use_container_width=True)

    # ═══ Memory Forecast Chart (SVM Baseline — Best Accuracy) ═══
    fig_mem = go.Figure()
    if has_lstm and lstm_actual is not None:
        fig_mem.add_trace(go.Scatter(
            x=future_ts, y=lstm_actual[:len(future_ts), 1],
            name="Actual Memory", line=dict(color="#ffffff", width=1.5, dash="dot"), opacity=0.6))

    if has_svm:
        fig_mem.add_trace(go.Scatter(
            x=future_ts, y=svm_pred[:, 1],
            name="SVM Baseline (Best Accuracy)", line=dict(color="#00e676", width=3)))
    elif has_lstm:
        # Fallback to LSTM if SVM not available
        fig_mem.add_trace(go.Scatter(
            x=future_ts, y=lstm_pred[:, 1],
            name="LSTM Wavelet (Fallback)", line=dict(color="#00ff88", width=2.5)))

    fig_mem.update_layout(
        title=f"Cluster {sel_cluster+1} — Memory Forecast (SVM Baseline, Next 6h)",
        xaxis_title="Time", yaxis_title="Memory Usage (%)",
        yaxis=dict(range=[0, 105]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0a1020",
        font_color="#cdd5f0", legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_mem, use_container_width=True)

    if not has_lstm and not has_svm:
        st.info(f"ℹ️ No models found for Cluster {sel_cluster+1}.")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — COST SAVINGS
# ════════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("💰 Instance Recommendations & Cost Savings")
    combined = st.session_state.get("combined_df")
    vm_feat  = st.session_state.get("vm_features")

    if combined is None or vm_feat is None:
        st.warning("⬆️ Complete **Upload** and **Clustering** first (Tabs 1 & 2).")
        st.stop()

    with st.spinner("🔄 Computing dynamic cost recommendations from your uploaded data..."):
        df_cost = compute_dynamic_cost_savings(vm_feat)

    if df_cost.empty:
        st.warning("Could not compute cost recommendations. Ensure `unified_pricing.csv` exists in `data/`.")
        st.stop()

    st.success(f"✅ Dynamic cost analysis computed for **{len(df_cost)} cluster(s)** from your uploaded data")

    # Grand total banner
    total_save = df_cost["total_savings_month"].sum() if "total_savings_month" in df_cost.columns else 0
    total_cur  = df_cost["total_current_hr"].sum()    if "total_current_hr"    in df_cost.columns else 0
    total_rec  = df_cost["total_rec_hr"].sum()        if "total_rec_hr"        in df_cost.columns else 0
    over_count = df_cost["over_provisioned"].sum()    if "over_provisioned"    in df_cost.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Monthly Savings",   f"${total_save:,.0f}", delta=f"${total_save/730:.0f}/hr")
    c2.metric("Current Cost/hr",   f"${total_cur:.2f}")
    c3.metric("Optimised Cost/hr", f"${total_rec:.2f}",   delta=f"-${total_cur-total_rec:.2f}")
    c4.metric("Over-provisioned",  f"{int(over_count)} / {len(df_cost)} clusters")

    st.markdown("---")

    # Per-cluster recommendation cards
    st.markdown("### Per-Cluster Recommendations")
    for _, row in df_cost.iterrows():
        c      = int(row["cluster"])
        save   = row.get("total_savings_month", 0)
        over   = row.get("over_provisioned", False)
        ctype  = CLUSTER_TYPE_MAP.get(c, "General Purpose")
        cicon  = CLUSTER_ICON_MAP.get(c, "⚡")
        n_vms  = int(row.get("n_vms", 0))
        family = row.get("workload_family", "general_purpose")
        p_cpu  = row.get("forecast_peak_cpu", 0)
        p_mem  = row.get("forecast_peak_mem", 0)
        nv     = row.get("need_vcpus", 0)
        nm     = row.get("need_mem_gb", 0)

        if save > 0:
            tag_text = f"💰 Save ${save:,.0f}/mo"
        else:
            tag_text = f"↑ Upfront ${abs(save):,.0f}/mo"

        badge = "⚠️" if over else "✅"

        with st.expander(f"{badge} Cluster {c+1} — {cicon} {ctype}  |  {tag_text}", expanded=False):
            # Cluster profile summary (computed from uploaded data)
            st.markdown(f"""
            <div class="cluster-card" style="border-color:#00d4ff44; margin-bottom:1rem;">
              <b style="color:#00d4ff">Cluster Profile (from your data)</b><br>
              <span style="color:#cdd5f0">
                🖥️ <b>{n_vms}</b> VMs &nbsp;|&nbsp;
                📊 Peak CPU: <b>{p_cpu:.1f}%</b> &nbsp;|&nbsp;
                Peak MEM: <b>{p_mem:.1f}%</b> &nbsp;|&nbsp;
                Need: <b>{nv}</b> vCPUs, <b>{nm:.1f}</b> GB &nbsp;|&nbsp;
                Family: <b>{family}</b>
              </span>
            </div>""", unsafe_allow_html=True)

            pc1, pc2, pc3 = st.columns(3)
            for prov, col in [("aws", pc1), ("azure", pc2), ("gcp", pc3)]:
                cur_t = row.get(f"{prov}_current_type", "m5.xlarge")
                cur_p = row.get(f"{prov}_current_price", 0)
                rec_t = row.get(f"{prov}_rec_type", "—")
                rec_p = row.get(f"{prov}_rec_price", 0)
                rec_v = row.get(f"{prov}_rec_vcpus", 0)
                rec_m = row.get(f"{prov}_rec_mem_gb", 0)
                sav_m = row.get(f"{prov}_savings_month", 0)
                prov_label = prov.upper()
                p_color = PROVIDER_COLORS.get(prov_label, "#aaa")
                direction = "💰" if sav_m > 0 else "↑"
                col.markdown(f"""
                <div class="cluster-card" style="border-color:{p_color}55">
                  <b style="color:{p_color}">{prov_label}</b><br>
                  <span style="color:#8899bb;font-size:0.75rem">Current</span><br>
                  <span style="color:#fff">{cur_t}</span>
                  <span style="color:#8899bb"> ${cur_p:.4f}/hr</span><br><br>
                  <span style="color:#8899bb;font-size:0.75rem">Recommended</span><br>
                  <span style="color:#00d4ff">{rec_t}</span>
                  <span style="color:#8899bb"> ${rec_p:.4f}/hr</span><br>
                  <span style="color:#8899bb;font-size:0.7rem">{rec_v}v / {rec_m:.0f}GB</span><br><br>
                  <span style="font-size:0.9rem">{direction} <b>${abs(sav_m):,.0f}/mo</b></span>
                </div>""", unsafe_allow_html=True)

    # Detailed cost report table
    st.markdown("---")
    st.markdown("### 📊 Detailed Cost Report")
    display_cols = ["cluster", "n_vms", "avg_cpu_pct", "avg_mem_pct",
                    "forecast_peak_cpu", "forecast_peak_mem",
                    "need_vcpus", "need_mem_gb", "workload_family",
                    "over_provisioned", "total_savings_month"]
    avail = [c for c in display_cols if c in df_cost.columns]
    st.dataframe(df_cost[avail].round(2), use_container_width=True)
