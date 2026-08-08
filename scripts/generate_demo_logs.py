"""
================================================================================
CloudFit — Demo Log Generator (v2 – Diverse Profiles)
================================================================================
Generates 3 realistic-but-dirty VM monitoring log files for demo purposes.
Each file has VMs with VERY DIFFERENT resource profiles so that the clustering
stage assigns them to different clusters, which in turn produces different
instance recommendations in the Cost Savings tab.

DIRTY DATA INTENTIONALLY INJECTED:
  File 1 (AWS)  : NaN cpu/mem, duplicate rows, cpu > 100 sensor glitches
  File 2 (Azure): Extra irrelevant columns, mixed timestamp formats, mem > 100
  File 3 (GCP)  : Completely empty rows, cpu = -1 (offline marker),
                   whitespace padding in string columns, negative mem values

OUTPUT:
  data/demo_logs/aws_prod_webservers_raw.csv
  data/demo_logs/azure_ml_cluster_raw.csv
  data/demo_logs/gcp_database_batch_raw.csv
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
OUT_DIR     = os.path.join(PROJECT_DIR, "data", "demo_logs")
os.makedirs(OUT_DIR, exist_ok=True)

INTERVAL_SEC = 300          # 5-minute intervals
N_STEPS      = 576          # 48 hours of data
BASE_TIME    = datetime(2026, 3, 10, 0, 0, 0)

# ── Helper: generate a single VM's time series ───────────────────────────────

def gen_timestamps(n=N_STEPS):
    ts_list, ts_sec_list = [], []
    for i in range(n):
        t = BASE_TIME + timedelta(seconds=i * INTERVAL_SEC)
        ts_list.append(t.strftime("%Y-%m-%d %H:%M:%S"))
        ts_sec_list.append(int(t.timestamp()))
    return ts_list, ts_sec_list


def sinusoidal_series(base, amplitude, noise_std, n=N_STEPS, phase=0):
    """Smooth daily cycle with Gaussian noise."""
    t = np.linspace(0, 4 * np.pi, n)  # 2 full cycles over 48h
    signal = base + amplitude * np.sin(t + phase) + np.random.normal(0, noise_std, n)
    return np.clip(signal, 0, 100)


def build_vm_df(provider, vm_id, workload_type, cpu_base, cpu_amp,
                mem_base, mem_amp, noise=3.0, phase=0):
    ts, ts_sec = gen_timestamps()
    cpu = sinusoidal_series(cpu_base, cpu_amp, noise, phase=phase)
    mem = sinusoidal_series(mem_base, mem_amp, noise * 0.5, phase=phase + 0.5)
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
# FILE 1: AWS — Diverse workload profiles
# ============================================================================

def generate_aws_logs():
    print("[1/3] Generating AWS logs (8 VMs, diverse profiles)...")
    frames = []

    # 2 web server VMs — moderate CPU, moderate memory (balanced)
    for i in range(2):
        frames.append(build_vm_df(
            "AWS", f"aws-web-{i:04d}", "web_server",
            cpu_base=45, cpu_amp=30, mem_base=55, mem_amp=15,
            noise=5, phase=i * 0.3
        ))

    # 2 microservice VMs — low CPU, low memory (lightweight)
    for i in range(2):
        frames.append(build_vm_df(
            "AWS", f"aws-svc-{i:04d}", "microservices",
            cpu_base=18, cpu_amp=12, mem_base=30, mem_amp=8,
            noise=6, phase=np.pi + i * 0.2
        ))

    # 2 batch HPC VMs — very high bursty CPU, moderate memory
    for i in range(2):
        frames.append(build_vm_df(
            "AWS", f"aws-hpc-{i:04d}", "batch_hpc",
            cpu_base=70, cpu_amp=25, mem_base=45, mem_amp=10,
            noise=7, phase=np.pi * 0.5 + i * 0.4
        ))

    # 1 idle dev/test VM — near-zero usage
    frames.append(build_vm_df(
        "AWS", "aws-dev-0000", "idle_devtest",
        cpu_base=2, cpu_amp=1.5, mem_base=3, mem_amp=1,
        noise=1, phase=0.7
    ))

    # 1 memory-heavy analytics VM
    frames.append(build_vm_df(
        "AWS", "aws-analytics-0000", "database",
        cpu_base=25, cpu_amp=10, mem_base=82, mem_amp=8,
        noise=3, phase=1.2
    ))

    df = pd.concat(frames, ignore_index=True)

    # ── INJECT DIRTY DATA ────────────────────────────────────────────
    nan_idx = np.random.choice(len(df), size=60, replace=False)
    df.loc[nan_idx, "cpu_usage_pct"] = np.nan

    nan_idx2 = np.random.choice(len(df), size=40, replace=False)
    df.loc[nan_idx2, "memory_usage_pct"] = np.nan

    glitch_idx = np.random.choice(len(df), size=15, replace=False)
    df.loc[glitch_idx, "cpu_usage_pct"] = np.random.uniform(101, 130, 15).round(2)

    dup_rows = df.sample(n=30, random_state=7)
    df = pd.concat([df, dup_rows], ignore_index=True)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    out = os.path.join(OUT_DIR, "aws_prod_webservers_raw.csv")
    df.to_csv(out, index=False)
    print(f"   Saved: {out}  ({len(df):,} rows, {df.isnull().sum().sum()} nulls, 30 duplicates, 15 cpu>100)")
    return df


# ============================================================================
# FILE 2: Azure — ML + HPC + Databases
# ============================================================================

def generate_azure_logs():
    print("[2/3] Generating Azure logs (8 VMs, diverse profiles)...")
    frames = []

    # 2 ML training VMs — sustained very high CPU+memory
    for i in range(2):
        frames.append(build_vm_df(
            "Azure", f"azure-ml-{i:04d}", "ml_training",
            cpu_base=85, cpu_amp=10, mem_base=88, mem_amp=5,
            noise=3, phase=i * 0.1
        ))

    # 2 batch HPC VMs — bursty, peaks at 90%+
    for i in range(2):
        frames.append(build_vm_df(
            "Azure", f"azure-hpc-{i:04d}", "batch_hpc",
            cpu_base=35, cpu_amp=50, mem_base=50, mem_amp=20,
            noise=6, phase=np.pi * 0.5 + i * 0.4
        ))

    # 2 database VMs — low CPU, very high memory
    for i in range(2):
        frames.append(build_vm_df(
            "Azure", f"azure-db-{i:04d}", "database",
            cpu_base=12, cpu_amp=8, mem_base=78, mem_amp=10,
            noise=3, phase=np.pi * 0.8 + i * 0.15
        ))

    # 1 idle staging VM
    frames.append(build_vm_df(
        "Azure", "azure-staging-0000", "idle_devtest",
        cpu_base=1, cpu_amp=0.5, mem_base=2, mem_amp=0.5,
        noise=0.5, phase=2.1
    ))

    # 1 stream processing VM — high CPU spikes
    frames.append(build_vm_df(
        "Azure", "azure-stream-0000", "stream_processing",
        cpu_base=60, cpu_amp=30, mem_base=40, mem_amp=15,
        noise=8, phase=0.9
    ))

    df = pd.concat(frames, ignore_index=True)

    # ── INJECT DIRTY DATA ────────────────────────────────────────────
    df["agent_version"]     = "v2.3.1"
    df["datacenter_region"] = np.random.choice(["eastus", "westus2", "northeurope"], len(df))
    df["alert_flag"]        = 0

    mixed_idx = np.random.choice(len(df), size=len(df) // 5, replace=False)
    from datetime import datetime as dt
    def reformat(ts_str):
        try:
            t = dt.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            return t.strftime("%d/%m/%Y %H:%M")
        except:
            return ts_str
    df.loc[mixed_idx, "timestamp"] = df.loc[mixed_idx, "timestamp"].apply(reformat)

    bad_mem_idx = np.random.choice(len(df), size=12, replace=False)
    df.loc[bad_mem_idx, "memory_usage_pct"] = np.random.uniform(101, 115, 12).round(2)

    df.loc[np.random.choice(len(df), size=20, replace=False), "cpu_usage_pct"] = np.nan

    out = os.path.join(OUT_DIR, "azure_ml_cluster_raw.csv")
    df.to_csv(out, index=False)
    print(f"   Saved: {out}  ({len(df):,} rows, mixed timestamps, 3 extra cols, 12 mem>100)")
    return df


# ============================================================================
# FILE 3: GCP — Database + Stream + Idle + Compute-heavy
# ============================================================================

def generate_gcp_logs():
    print("[3/3] Generating GCP logs (8 VMs, diverse profiles)...")
    frames = []

    # 2 database VMs — memory-heavy, steady CPU
    for i in range(2):
        frames.append(build_vm_df(
            "GCP", f"gcp-db-{i:04d}", "database",
            cpu_base=15, cpu_amp=10, mem_base=75, mem_amp=8,
            noise=3, phase=i * 0.15
        ))

    # 2 stream processing VMs — high variable CPU
    for i in range(2):
        frames.append(build_vm_df(
            "GCP", f"gcp-stream-{i:04d}", "stream_processing",
            cpu_base=55, cpu_amp=25, mem_base=60, mem_amp=12,
            noise=7, phase=np.pi * 0.7 + i * 0.3
        ))

    # 2 compute-intensive VMs — very high CPU, low memory
    for i in range(2):
        frames.append(build_vm_df(
            "GCP", f"gcp-compute-{i:04d}", "hpc_compute",
            cpu_base=78, cpu_amp=18, mem_base=22, mem_amp=5,
            noise=5, phase=np.pi * 1.2 + i * 0.25
        ))

    # 1 web server VM with moderate balanced usage
    frames.append(build_vm_df(
        "GCP", "gcp-web-0000", "web_server",
        cpu_base=40, cpu_amp=20, mem_base=50, mem_amp=15,
        noise=5, phase=0.6
    ))

    # 1 idle dev sandbox
    frames.append(build_vm_df(
        "GCP", "gcp-sandbox-0000", "idle_devtest",
        cpu_base=1.5, cpu_amp=1, mem_base=4, mem_amp=2,
        noise=1, phase=3.0
    ))

    df = pd.concat(frames, ignore_index=True)

    # ── INJECT DIRTY DATA ────────────────────────────────────────────
    offline_idx = np.random.choice(len(df), size=25, replace=False)
    df.loc[offline_idx, "cpu_usage_pct"] = -1.0

    neg_mem_idx = np.random.choice(len(df), size=12, replace=False)
    df.loc[neg_mem_idx, "memory_usage_pct"] = np.random.uniform(-10, -0.1, 12).round(2)

    ws_idx = np.random.choice(len(df), size=40, replace=False)
    df.loc[ws_idx, "provider"]      = df.loc[ws_idx, "provider"].apply(lambda x: f"  {x}  ")
    df.loc[ws_idx, "workload_type"] = df.loc[ws_idx, "workload_type"].apply(lambda x: f" {x} ")

    empty_rows = pd.DataFrame([[np.nan] * len(df.columns)], columns=df.columns).iloc[
        np.zeros(15, dtype=int)
    ]
    df = pd.concat([df, empty_rows], ignore_index=True)

    missing_vm_idx = np.random.choice(len(df) - 15, size=8, replace=False)
    df.loc[missing_vm_idx, "vm_id"] = np.nan

    df = df.sample(frac=1, random_state=99).reset_index(drop=True)

    out = os.path.join(OUT_DIR, "gcp_database_batch_raw.csv")
    df.to_csv(out, index=False)
    print(f"   Saved: {out}  ({len(df):,} rows, -1 cpu, negative mem, 15 empty rows, whitespace strings)")
    return df


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("CloudFit — Demo Log Generator (v2 – Diverse Profiles)")
    print("=" * 60)

    generate_aws_logs()
    generate_azure_logs()
    generate_gcp_logs()

    print("\n" + "=" * 60)
    print("All 3 dirty demo logs saved to: data/demo_logs/")
    print("Run: python scripts/clean_demo_logs.py  to clean them.")
    print("=" * 60)
