"""
Generate a single large raw demo log (~2000 rows) with diverse VM profiles
and intentional dirty data for testing the CloudFit pipeline at scale.
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(123)

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
OUT_DIR     = os.path.join(PROJECT_DIR, "data", "demo_logs")
os.makedirs(OUT_DIR, exist_ok=True)

INTERVAL_SEC = 300
BASE_TIME    = datetime(2026, 3, 10, 0, 0, 0)

def gen_timestamps(n):
    ts, sec = [], []
    for i in range(n):
        t = BASE_TIME + timedelta(seconds=i * INTERVAL_SEC)
        ts.append(t.strftime("%Y-%m-%d %H:%M:%S"))
        sec.append(int(t.timestamp()))
    return ts, sec

def sinusoidal(base, amp, noise, n, phase=0):
    t = np.linspace(0, 4 * np.pi, n)
    return np.clip(base + amp * np.sin(t + phase) + np.random.normal(0, noise, n), 0, 100)

def make_vm(provider, vm_id, wtype, cpu_b, cpu_a, mem_b, mem_a, noise, n, phase=0):
    ts, sec = gen_timestamps(n)
    return pd.DataFrame({
        "provider": provider, "vm_id": vm_id, "workload_type": wtype,
        "timestamp": ts, "timestamp_sec": sec,
        "cpu_usage_pct": sinusoidal(cpu_b, cpu_a, noise, n, phase).round(2),
        "memory_usage_pct": sinusoidal(mem_b, mem_a, noise * 0.5, n, phase + 0.5).round(2),
    })

# ── Define 20 VMs with diverse profiles ───────────────────────────────────────
vm_specs = [
    # provider, vm_id, workload, cpu_base, cpu_amp, mem_base, mem_amp, noise, n_steps, phase
    ("AWS",   "vm-aws-web-001",       "web_server",        45, 30, 55, 15,  5, 120, 0.0),
    ("AWS",   "vm-aws-web-002",       "web_server",        50, 25, 60, 12,  4, 120, 0.3),
    ("AWS",   "vm-aws-micro-001",     "microservices",     15, 10, 25,  8,  6, 100, 1.0),
    ("AWS",   "vm-aws-micro-002",     "microservices",     22, 15, 32, 10,  5, 100, 1.5),
    ("AWS",   "vm-aws-hpc-001",       "batch_hpc",         72, 22, 40, 10,  7, 100, 2.0),
    ("AWS",   "vm-aws-idle-001",      "idle_devtest",       2,  1,  3,  1,  1,  80, 0.7),
    ("AWS",   "vm-aws-analytics-001", "database",          20, 10, 80,  8,  3, 100, 1.2),
    ("Azure", "vm-az-ml-001",         "ml_training",       85, 10, 90,  5,  3, 120, 0.1),
    ("Azure", "vm-az-ml-002",         "ml_training",       80, 12, 85,  7,  4, 120, 0.4),
    ("Azure", "vm-az-hpc-001",        "batch_hpc",         35, 50, 50, 20,  6, 100, 2.5),
    ("Azure", "vm-az-db-001",         "database",          10,  6, 78, 10,  3, 100, 3.0),
    ("Azure", "vm-az-db-002",         "database",          14,  8, 82,  8,  3, 100, 3.2),
    ("Azure", "vm-az-stream-001",     "stream_processing", 60, 30, 42, 15,  8, 100, 0.9),
    ("Azure", "vm-az-idle-001",       "idle_devtest",       1,  0.5, 2, 0.5, 0.5, 80, 2.1),
    ("GCP",   "vm-gcp-db-001",        "database",          12,  8, 76, 10,  3, 100, 0.15),
    ("GCP",   "vm-gcp-stream-001",    "stream_processing", 55, 25, 58, 12,  7, 100, 4.0),
    ("GCP",   "vm-gcp-stream-002",    "stream_processing", 50, 20, 65, 10,  6, 100, 4.3),
    ("GCP",   "vm-gcp-compute-001",   "hpc_compute",       78, 18, 20,  5,  5, 100, 5.0),
    ("GCP",   "vm-gcp-web-001",       "web_server",        42, 22, 48, 15,  5, 100, 0.6),
    ("GCP",   "vm-gcp-sandbox-001",   "idle_devtest",       1,  1,  4,  2,  1,  80, 3.0),
]

print("Generating large demo log (~2000 rows, 20 VMs)...")
frames = [make_vm(*spec) for spec in vm_specs]
df = pd.concat(frames, ignore_index=True)
print(f"  Clean rows: {len(df):,}")

# ── INJECT DIRTY DATA ────────────────────────────────────────────────────────
# NaN CPU (sensor dropout)
nan_cpu = np.random.choice(len(df), size=50, replace=False)
df.loc[nan_cpu, "cpu_usage_pct"] = np.nan

# NaN Memory
nan_mem = np.random.choice(len(df), size=35, replace=False)
df.loc[nan_mem, "memory_usage_pct"] = np.nan

# CPU > 100 glitches
glitch = np.random.choice(len(df), size=12, replace=False)
df.loc[glitch, "cpu_usage_pct"] = np.random.uniform(101, 125, 12).round(2)

# Memory > 100
bad_mem = np.random.choice(len(df), size=8, replace=False)
df.loc[bad_mem, "memory_usage_pct"] = np.random.uniform(101, 115, 8).round(2)

# CPU = -1 (offline marker)
offline = np.random.choice(len(df), size=15, replace=False)
df.loc[offline, "cpu_usage_pct"] = -1.0

# Negative memory
neg_mem = np.random.choice(len(df), size=6, replace=False)
df.loc[neg_mem, "memory_usage_pct"] = np.random.uniform(-8, -0.1, 6).round(2)

# Duplicate rows
dups = df.sample(n=25, random_state=42)
df = pd.concat([df, dups], ignore_index=True)

# Mixed timestamp formats (20% rows)
mixed_idx = np.random.choice(len(df), size=len(df) // 5, replace=False)
def reformat_ts(ts_str):
    try:
        t = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
        return t.strftime("%d/%m/%Y %H:%M")
    except:
        return ts_str
df.loc[mixed_idx, "timestamp"] = df.loc[mixed_idx, "timestamp"].apply(reformat_ts)

# Whitespace in strings
ws = np.random.choice(len(df), size=30, replace=False)
df.loc[ws, "provider"] = df.loc[ws, "provider"].apply(lambda x: f"  {x}  ")
df.loc[ws, "workload_type"] = df.loc[ws, "workload_type"].apply(lambda x: f" {x} ")

# Extra columns (monitoring noise)
df["agent_version"] = "v3.1.0"
df["region"] = np.random.choice(["us-east-1", "eu-west-1", "asia-south-1", "eastus", "westus2"], len(df))

# Empty rows
empty = pd.DataFrame([[np.nan] * len(df.columns)], columns=df.columns).iloc[np.zeros(10, dtype=int)]
df = pd.concat([df, empty], ignore_index=True)

# Missing vm_id
miss_vm = np.random.choice(len(df) - 10, size=5, replace=False)
df.loc[miss_vm, "vm_id"] = np.nan

# Shuffle
df = df.sample(frac=1, random_state=77).reset_index(drop=True)

out = os.path.join(OUT_DIR, "large_multicloud_raw.csv")
df.to_csv(out, index=False)

print(f"  Total rows (with dirty data): {len(df):,}")
print(f"  NaN cells: {df.isnull().sum().sum()}")
print(f"  Unique VMs: {df['vm_id'].nunique()}")
print(f"  Providers: {df['provider'].dropna().str.strip().unique().tolist()}")
print(f"  Saved: {out}")
