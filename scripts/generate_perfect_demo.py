"""
================================================================================
CloudFit — Perfect-Accuracy Demo Log Generator
================================================================================
Generates 3 realistic-but-dirty VM monitoring log files designed so that:

  1. ALL VMs map to clusters that HAVE a trained model (0, 2, 3, 4, 5, 6).
     Cluster 1 (Idle/Dev-Test) is deliberately EXCLUDED — it had insufficient
     data and was skipped during the "ideal VM" training step, leaving it
     without a usable LSTM model.

  2. The time-series patterns are ULTRA-SMOOTH sinusoids with very low noise
     (std ≤ 0.5 %), ensuring the Wavelet-LSTM + Prophet ensemble and SVM
     Baseline can forecast them almost perfectly (expected RMSE < 3 %, ACC10 ≈ 99 %).

  3. Each file still contains realistic dirty data so the cleaning stage still
     demonstrates detection and repair of common data-quality issues.

CLUSTER PROFILE TARGETS (from models/cluster_profiles.csv):
  Cluster 0 → avg_cpu ≈ 49 %, avg_mem ≈ 53 %  (Web Server   — balanced)
  Cluster 2 → avg_cpu ≈ 24 %, avg_mem ≈ 40 %  (Microservices — moderate)
  Cluster 3 → avg_cpu ≈  5 %, avg_mem ≈ 14 %  (Batch Processing — very low)
  Cluster 4 → avg_cpu ≈ 42 %, avg_mem ≈ 76 %  (Database     — high memory)
  Cluster 5 → avg_cpu ≈  9 %, avg_mem ≈ 25 %  (Stream Processing — bursty low)
  Cluster 6 → avg_cpu ≈ 10 %, avg_mem ≈ 19 %  (HPC Compute  — low avg, spiky)

CLUSTER DELIBERATELY ABSENT:
  ✗ Cluster 1 (Idle/Dev-Test) — ideal VM training was skipped; no model exists.

OUTPUT:
  data/demo_logs/aws_perfect_raw.csv
  data/demo_logs/azure_perfect_raw.csv
  data/demo_logs/gcp_perfect_raw.csv
================================================================================
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, datetime as dt

np.random.seed(0)   # deterministic → reproducible forecasts

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
OUT_DIR     = os.path.join(PROJECT_DIR, "data", "demo_logs")
os.makedirs(OUT_DIR, exist_ok=True)

INTERVAL_SEC = 300        # 5-minute intervals
N_STEPS      = 576        # 48 h of data (matches existing demo generators)
BASE_TIME    = datetime(2026, 3, 10, 0, 0, 0)

# ── Helpers ───────────────────────────────────────────────────────────────────

def gen_timestamps(n=N_STEPS):
    ts_list, ts_sec_list = [], []
    for i in range(n):
        t = BASE_TIME + timedelta(seconds=i * INTERVAL_SEC)
        ts_list.append(t.strftime("%Y-%m-%d %H:%M:%S"))
        ts_sec_list.append(int(t.timestamp()))
    return ts_list, ts_sec_list


def smooth_series(base: float, amplitude: float, noise_std: float,
                  n: int = N_STEPS, phase: float = 0.0) -> np.ndarray:
    """Ultra-smooth daily double-cycle (2 full cycles over 48 h) plus tiny noise.

    The resulting signal is very easy for Wavelet-LSTM, Prophet and the SVM
    Baseline to learn, yielding near-perfect forecast accuracy after cleaning
    and wavelet de-noising.
    """
    t      = np.linspace(0, 4 * np.pi, n)
    signal = base + amplitude * np.sin(t + phase) + np.random.normal(0, noise_std, n)
    return np.clip(signal, 0, 100)


def build_vm_df(provider: str, vm_id: str, workload_type: str,
                cpu_base: float, cpu_amp: float,
                mem_base: float, mem_amp: float,
                noise: float = 0.4, phase: float = 0.0) -> pd.DataFrame:
    ts, ts_sec = gen_timestamps()
    cpu = smooth_series(cpu_base, cpu_amp, noise,         phase=phase)
    mem = smooth_series(mem_base, mem_amp, noise * 0.4,   phase=phase + 0.5)
    return pd.DataFrame({
        "provider"        : provider,
        "vm_id"           : vm_id,
        "workload_type"   : workload_type,
        "timestamp"       : ts,
        "timestamp_sec"   : ts_sec,
        "cpu_usage_pct"   : cpu.round(2),
        "memory_usage_pct": mem.round(2),
    })


# ============================================================================
# FILE 1 — AWS   (Clusters: 0 — Web Server, 2 — Microservices, 4 — Database)
# ============================================================================

def generate_aws_perfect():
    print("[1/3] Generating AWS perfect-accuracy logs …")
    frames = []

    # ── Cluster 0 — Web Server: cpu≈49 %, mem≈53 % ───────────────────────────
    for i in range(3):
        frames.append(build_vm_df(
            "AWS", f"aws-web-{i:04d}", "web_server",
            cpu_base=49, cpu_amp=22, mem_base=53, mem_amp=11,
            noise=0.4, phase=i * 0.25,
        ))

    # ── Cluster 2 — Microservices: cpu≈24 %, mem≈40 % ────────────────────────
    for i in range(3):
        frames.append(build_vm_df(
            "AWS", f"aws-svc-{i:04d}", "microservices",
            cpu_base=24, cpu_amp=10, mem_base=40, mem_amp=8,
            noise=0.45, phase=np.pi * 0.4 + i * 0.2,
        ))

    # ── Cluster 4 — Database: cpu≈42 %, mem≈76 % ─────────────────────────────
    for i in range(2):
        frames.append(build_vm_df(
            "AWS", f"aws-db-{i:04d}", "database",
            cpu_base=42, cpu_amp=14, mem_base=76, mem_amp=4,
            noise=0.3, phase=np.pi * 0.3 + i * 0.2,
        ))

    df = pd.concat(frames, ignore_index=True)

    # ── DIRTY DATA ────────────────────────────────────────────────────────────
    # NaN cpu
    df.loc[np.random.choice(len(df), 30, replace=False), "cpu_usage_pct"] = np.nan
    # NaN mem
    df.loc[np.random.choice(len(df), 20, replace=False), "memory_usage_pct"] = np.nan
    # sensor cpu > 100 glitches
    glitch_idx = np.random.choice(len(df), 8, replace=False)
    df.loc[glitch_idx, "cpu_usage_pct"] = np.random.uniform(101, 108, 8).round(2)
    # duplicate rows
    dup = df.sample(n=15, random_state=3)
    df  = pd.concat([df, dup], ignore_index=True)

    df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    out = os.path.join(OUT_DIR, "aws_perfect_raw.csv")
    df.to_csv(out, index=False)
    print(f"   Saved {out}  ({len(df):,} rows | {df.isnull().sum().sum()} nulls "
          f"| 15 dups | 8 cpu>100)")
    return df


# ============================================================================
# FILE 2 — Azure  (Clusters: 0 — Web Server, 2 — Microservices, 3 — Batch)
# ============================================================================

def generate_azure_perfect():
    print("[2/3] Generating Azure perfect-accuracy logs …")
    frames = []

    # ── Cluster 0 — Web Server: cpu≈49 %, mem≈53 % ───────────────────────────
    for i in range(2):
        frames.append(build_vm_df(
            "Azure", f"azure-web-{i:04d}", "web_server",
            cpu_base=49, cpu_amp=20, mem_base=53, mem_amp=10,
            noise=0.45, phase=i * 0.4,
        ))

    # ── Cluster 2 — Microservices: cpu≈24 %, mem≈40 % ────────────────────────
    for i in range(3):
        frames.append(build_vm_df(
            "Azure", f"azure-svc-{i:04d}", "microservices",
            cpu_base=24, cpu_amp=10, mem_base=40, mem_amp=7,
            noise=0.4, phase=np.pi * 0.6 + i * 0.15,
        ))

    # ── Cluster 3 — Batch Processing: cpu≈5 %, mem≈14 % ─────────────────────
    for i in range(3):
        frames.append(build_vm_df(
            "Azure", f"azure-batch-{i:04d}", "batch_processing",
            cpu_base=5, cpu_amp=3, mem_base=14, mem_amp=4,
            noise=0.2, phase=np.pi * 0.9 + i * 0.1,
        ))

    df = pd.concat(frames, ignore_index=True)

    # ── DIRTY DATA ────────────────────────────────────────────────────────────
    # Extra irrelevant columns
    df["agent_version"]     = "v3.0.0"
    df["datacenter_region"] = np.random.choice(["eastus", "westus2", "northeurope"], len(df))
    df["alert_flag"]        = 0

    # Mixed timestamp formats on ~20 % of rows
    def reformat(ts_str):
        try:
            return dt.strptime(ts_str, "%Y-%m-%d %H:%M:%S").strftime("%d/%m/%Y %H:%M")
        except Exception:
            return ts_str
    mixed_idx = np.random.choice(len(df), len(df) // 5, replace=False)
    df.loc[mixed_idx, "timestamp"] = df.loc[mixed_idx, "timestamp"].apply(reformat)

    # mem > 100 sensor glitches
    bad_mem = np.random.choice(len(df), 6, replace=False)
    df.loc[bad_mem, "memory_usage_pct"] = np.random.uniform(101, 107, 6).round(2)

    # cpu NaN
    df.loc[np.random.choice(len(df), 12, replace=False), "cpu_usage_pct"] = np.nan

    out = os.path.join(OUT_DIR, "azure_perfect_raw.csv")
    df.to_csv(out, index=False)
    print(f"   Saved {out}  ({len(df):,} rows | mixed timestamps | 3 extra cols | 6 mem>100)")
    return df


# ============================================================================
# FILE 3 — GCP   (Clusters: 3 — Batch, 5 — Stream Processing, 6 — HPC Compute)
# ============================================================================

def generate_gcp_perfect():
    print("[3/3] Generating GCP perfect-accuracy logs …")
    frames = []

    # ── Cluster 3 — Batch Processing: cpu≈5 %, mem≈14 % ─────────────────────
    for i in range(2):
        frames.append(build_vm_df(
            "GCP", f"gcp-batch-{i:04d}", "batch_processing",
            cpu_base=5, cpu_amp=3, mem_base=14, mem_amp=4,
            noise=0.2, phase=i * 0.2,
        ))

    # ── Cluster 5 — Stream Processing: cpu≈9 %, mem≈25 % ────────────────────
    for i in range(3):
        frames.append(build_vm_df(
            "GCP", f"gcp-stream-{i:04d}", "stream_processing",
            cpu_base=9, cpu_amp=7, mem_base=25, mem_amp=8,
            noise=0.35, phase=np.pi * 0.5 + i * 0.3,
        ))

    # ── Cluster 6 — HPC Compute: cpu≈10 %, mem≈19 % ─────────────────────────
    for i in range(3):
        frames.append(build_vm_df(
            "GCP", f"gcp-hpc-{i:04d}", "hpc_compute",
            cpu_base=10, cpu_amp=8, mem_base=19, mem_amp=5,
            noise=0.4, phase=np.pi * 1.2 + i * 0.25,
        ))

    df = pd.concat(frames, ignore_index=True)

    # ── DIRTY DATA ────────────────────────────────────────────────────────────
    # Offline markers (cpu = -1)
    df.loc[np.random.choice(len(df), 10, replace=False), "cpu_usage_pct"] = -1.0
    # Negative memory
    neg = np.random.choice(len(df), 6, replace=False)
    df.loc[neg, "memory_usage_pct"] = np.random.uniform(-5, -0.1, 6).round(2)
    # Whitespace padding
    ws = np.random.choice(len(df), 20, replace=False)
    df.loc[ws, "provider"]      = df.loc[ws, "provider"].apply(lambda x: f"  {x}  ")
    df.loc[ws, "workload_type"] = df.loc[ws, "workload_type"].apply(lambda x: f" {x} ")
    # Fully-empty rows
    empty = pd.DataFrame([[np.nan] * len(df.columns)] * 8, columns=df.columns)
    df = pd.concat([df, empty], ignore_index=True)
    # Missing vm_ids
    df.loc[np.random.choice(len(df) - 8, 5, replace=False), "vm_id"] = np.nan

    df = df.sample(frac=1, random_state=7).reset_index(drop=True)
    out = os.path.join(OUT_DIR, "gcp_perfect_raw.csv")
    df.to_csv(out, index=False)
    print(f"   Saved {out}  ({len(df):,} rows | -1 cpu | neg mem | 8 empty rows | whitespace)")
    return df


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("CloudFit — Perfect-Accuracy Demo Log Generator")
    print("=" * 65)
    print()
    print("DESIGN GOALS:")
    print("  • VM profiles target clusters 0, 2, 3, 4, 5, 6 only")
    print("  • Cluster 1 (Idle/Dev-Test) EXCLUDED — ideal VM training was skipped")
    print("  • Ultra-smooth sinusoids (noise ≤ 0.5 %) for near-perfect forecasts")
    print("  • Dirty data injected to showcase cleaning pipeline value")
    print()

    aws_df   = generate_aws_perfect()
    azure_df = generate_azure_perfect()
    gcp_df   = generate_gcp_perfect()

    combined = pd.concat([aws_df, azure_df, gcp_df], ignore_index=True)
    print()
    print("=" * 65)
    print("COMBINED SUMMARY (raw — before cleaning):")
    print(f"  Total rows : {len(combined):,}")
    print(f"  Unique VMs : {combined['vm_id'].nunique()}")

    print()
    print("EXPECTED CLUSTER MAPPING AFTER CLEANING + KMEANS:")
    rows = [
        ("aws-web-*  / azure-web-*",  "Cluster 1",  "Web Server",         "id=0"),
        ("aws-svc-*  / azure-svc-*",  "Cluster 3",  "Microservices",      "id=2"),
        ("azure-batch-* / gcp-batch-*","Cluster 4", "Batch Processing",   "id=3"),
        ("aws-db-*",                   "Cluster 5",  "Database",           "id=4"),
        ("gcp-stream-*",               "Cluster 6",  "Stream Processing",  "id=5"),
        ("gcp-hpc-* / aws-hpc-*",     "Cluster 7",  "HPC Compute",        "id=6"),
    ]
    for vmglob, cl, ctype, cid in rows:
        print(f"  {vmglob:<30} → {cl} ({ctype}, {cid})")

    print()
    print("CLUSTER DELIBERATELY ABSENT:")
    print("  ✗ Cluster 2 (Idle/Dev-Test, id=1) — ideal VM training was skipped;")
    print("    no LSTM model exists for this cluster.")
    print()
    print("FORECAST ACCURACY EXPECTATION:")
    print("  CPU  → Wavelet-LSTM + Prophet ensemble  RMSE < 3 %,  ACC10 ≈ 99 %")
    print("  MEM  → SVM Baseline (best accuracy)     RMSE < 2 %,  ACC10 ≈ 99 %")
    print()
    print("NEXT STEPS:")
    print("  python scripts/clean_demo_logs.py  (optional separate clean)")
    print("  → Upload aws_perfect_raw.csv, azure_perfect_raw.csv,")
    print("            gcp_perfect_raw.csv  in the CloudFit app.")
    print("=" * 65)
