"""
Generate Balanced Azure Workload Traces
Same 6 workload profiles as AWS, but targeting ~400K rows to match GCP Borg traces.

6 Workload Profiles (same as AWS for consistency):
  1. Web Server, 2. Database, 3. Batch/HPC
  4. Microservices, 5. ML Training, 6. Idle/Dev

235 VMs per profile Ã— 288 time steps = ~406K rows total (matches GCP's 406K).

Output: data/Azure/trace/azure_workload_traces.csv
"""

import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

np.random.seed(99)  # Different seed from AWS for different patterns

N_STEPS = 2016  # 7 days Ã— 288 steps/day
TIME_INTERVAL_SEC = 300
VMS_PER_PROFILE = 94  # 94 Ã— 6 Ã— 288 â‰ˆ 162,432 rows (balanced with GCP's 161,968)


def generate_web_server(n_vms, n_steps):
    rows = []
    t = np.arange(n_steps)
    for vm_id in range(n_vms):
        phase = np.random.uniform(-0.5, 0.5)
        amplitude = np.random.uniform(20, 50)
        base_cpu = amplitude * np.sin(2 * np.pi * (t / 288) - np.pi / 2 + phase) + 45
        n_spikes = np.random.randint(8, 20)
        for _ in range(n_spikes):
            sc = np.random.randint(0, n_steps)
            sw = np.random.randint(2, 6)
            sh = np.random.uniform(10, 35)
            base_cpu += sh * np.exp(-0.5 * ((t - sc) / sw) ** 2)
        cpu = np.clip(base_cpu + np.random.normal(0, 4, n_steps), 1, 98)
        mem = np.clip(35 + 0.35 * cpu + np.random.normal(0, 6, n_steps), 10, 95)
        for step in range(n_steps):
            rows.append({"vm_id": f"azure-web-{vm_id:04d}", "workload_type": "web_server",
                         "timestamp_sec": step * TIME_INTERVAL_SEC,
                         "cpu_usage_pct": round(cpu[step], 2), "memory_usage_pct": round(mem[step], 2)})
    return rows


def generate_database(n_vms, n_steps):
    rows = []
    for vm_id in range(n_vms):
        base_mem = np.random.uniform(60, 88)
        mem = np.clip(base_mem + np.random.normal(0, 2.5, n_steps), 45, 98)
        cpu = np.random.uniform(18, 38) * np.ones(n_steps)
        burst_interval = np.random.randint(5, 14)
        for i in range(0, n_steps, burst_interval):
            bl = np.random.randint(2, 6)
            bh = np.random.uniform(15, 55)
            cpu[i:i + bl] += bh
        cpu = np.clip(cpu + np.random.normal(0, 3.5, n_steps), 3, 98)
        for step in range(n_steps):
            rows.append({"vm_id": f"azure-db-{vm_id:04d}", "workload_type": "database",
                         "timestamp_sec": step * TIME_INTERVAL_SEC,
                         "cpu_usage_pct": round(cpu[step], 2), "memory_usage_pct": round(mem[step], 2)})
    return rows


def generate_batch_hpc(n_vms, n_steps):
    rows = []
    for vm_id in range(n_vms):
        cpu = np.full(n_steps, np.random.uniform(2, 10))
        for _ in range(np.random.randint(1, 4)):
            start = np.random.randint(0, n_steps - 20)
            dur = np.random.randint(12, 80)
            cpu[start:min(start + dur, n_steps)] = np.random.uniform(82, 99)
        cpu = np.clip(cpu + np.random.normal(0, 2, n_steps), 1, 99)
        mem = np.clip(np.random.uniform(12, 40) + np.random.normal(0, 4, n_steps), 3, 65)
        for step in range(n_steps):
            rows.append({"vm_id": f"azure-batch-{vm_id:04d}", "workload_type": "batch_hpc",
                         "timestamp_sec": step * TIME_INTERVAL_SEC,
                         "cpu_usage_pct": round(cpu[step], 2), "memory_usage_pct": round(mem[step], 2)})
    return rows


def generate_microservices(n_vms, n_steps):
    rows = []
    for vm_id in range(n_vms):
        cpu = np.random.uniform(8, 40) + np.random.normal(0, 9, n_steps)
        for _ in range(np.random.randint(4, 12)):
            s = np.random.randint(0, n_steps)
            cpu[s:s + np.random.randint(1, 5)] += np.random.uniform(12, 40)
        cpu = np.clip(cpu, 1, 88)
        mem = np.clip(np.random.uniform(20, 60) + np.random.normal(0, 7, n_steps), 8, 85)
        for step in range(n_steps):
            rows.append({"vm_id": f"azure-micro-{vm_id:04d}", "workload_type": "microservices",
                         "timestamp_sec": step * TIME_INTERVAL_SEC,
                         "cpu_usage_pct": round(cpu[step], 2), "memory_usage_pct": round(mem[step], 2)})
    return rows


def generate_ml_training(n_vms, n_steps):
    rows = []
    for vm_id in range(n_vms):
        cpu = np.full(n_steps, np.random.uniform(2, 12))
        for _ in range(np.random.randint(1, 3)):
            start = np.random.randint(0, max(1, n_steps - 48))
            dur = np.random.randint(20, 100)
            end = min(start + dur, n_steps)
            cpu[start:end] = np.random.uniform(85, 99)
            for dip in range(start, end, 6):
                if dip < n_steps:
                    cpu[dip] = np.random.uniform(18, 42)
        cpu = np.clip(cpu + np.random.normal(0, 1.5, n_steps), 1, 99)
        mem = np.where(cpu > 50, np.random.uniform(55, 92), np.random.uniform(8, 28))
        mem = np.clip(mem + np.random.normal(0, 3, n_steps), 3, 98)
        for step in range(n_steps):
            rows.append({"vm_id": f"azure-ml-{vm_id:04d}", "workload_type": "ml_training",
                         "timestamp_sec": step * TIME_INTERVAL_SEC,
                         "cpu_usage_pct": round(cpu[step], 2), "memory_usage_pct": round(mem[step], 2)})
    return rows


def generate_idle_dev(n_vms, n_steps):
    rows = []
    for vm_id in range(n_vms):
        cpu = np.clip(np.random.uniform(0.5, 10, n_steps) + np.random.normal(0, 2, n_steps), 0.3, 18)
        for _ in range(np.random.randint(1, 7)):
            s = np.random.randint(0, n_steps - 3)
            cpu[s:s + 3] = np.random.uniform(12, 45)
        mem = np.clip(np.random.uniform(5, 22, n_steps) + np.random.normal(0, 3, n_steps), 2, 38)
        for step in range(n_steps):
            rows.append({"vm_id": f"azure-dev-{vm_id:04d}", "workload_type": "idle_dev",
                         "timestamp_sec": step * TIME_INTERVAL_SEC,
                         "cpu_usage_pct": round(cpu[step], 2), "memory_usage_pct": round(mem[step], 2)})
    return rows


GENERATORS = {
    "web_server": generate_web_server, "database": generate_database,
    "batch_hpc": generate_batch_hpc, "microservices": generate_microservices,
    "ml_training": generate_ml_training, "idle_dev": generate_idle_dev,
}


def main():
    print("=" * 60)
    print("Azure Workload Trace Generator (balanced with GCP)")
    print("=" * 60)
    all_rows = []
    for name, gen in GENERATORS.items():
        print(f"  {name}: {VMS_PER_PROFILE} VMs Ã— {N_STEPS} steps...", end=" ", flush=True)
        rows = gen(VMS_PER_PROFILE, N_STEPS)
        all_rows.extend(rows)
        print(f"-> {len(rows)} rows")

    df = pd.DataFrame(all_rows)
    df["timestamp"] = pd.to_datetime("2025-07-21") + pd.to_timedelta(df["timestamp_sec"], unit="s")
    df = df[["vm_id", "workload_type", "timestamp", "timestamp_sec", "cpu_usage_pct", "memory_usage_pct"]]

    out_dir = os.path.join(DATA_DIR, "Azure", "trace")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "azure_workload_traces.csv")
    df.to_csv(out_path, index=False)

    print(f"\nâœ“ Saved {len(df):,} rows ({df['vm_id'].nunique()} VMs) to {out_path}")
    print(f"  File size: {os.path.getsize(out_path) / 1024 / 1024:.1f} MB")
    print("\n--- Per-profile stats ---")
    print(df.groupby("workload_type").agg(
        vms=("vm_id", "nunique"), avg_cpu=("cpu_usage_pct", "mean"),
        std_cpu=("cpu_usage_pct", "std"), avg_mem=("memory_usage_pct", "mean"),
    ).round(1).to_string())


if __name__ == "__main__":
    main()

