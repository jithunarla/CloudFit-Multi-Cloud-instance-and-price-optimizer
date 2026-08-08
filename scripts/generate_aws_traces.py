"""
Generate Realistic AWS Workload Traces
Creates diverse, multi-profile synthetic traces that mimic real-world AWS workloads.

6 Workload Profiles:
  1. Web Server     â€” diurnal CPU pattern, moderate memory, bursty
  2. Database       â€” steady high memory, moderate CPU with query spikes
  3. Batch/HPC      â€” sustained high CPU, low memory, periodic jobs
  4. Microservices  â€” low-medium CPU, variable memory, high frequency noise
  5. ML Training    â€” GPU-like: long high-CPU bursts then idle
  6. Idle/Dev       â€” low everything with occasional small spikes

Each profile generates 500 VM traces Ã— 24 hours at 5-min intervals = 288 readings/VM.
Total: 3,000 VMs Ã— 288 = 864,000 rows.

Output: data/AWS/trace/aws_workload_traces.csv
"""

import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

np.random.seed(42)

# 5-minute intervals over 7 days = 2016 time steps
N_STEPS = 2016
TIME_INTERVAL_SEC = 300  # 5 minutes
VMS_PER_PROFILE = 94  # 94 Ã— 6 Ã— 288 â‰ˆ 162,432 rows (balanced with GCP's 161,968)

PROFILES = {
    "web_server": {
        "count": VMS_PER_PROFILE,
        "description": "Diurnal CPU + moderate memory, bursty traffic",
    },
    "database": {
        "count": VMS_PER_PROFILE,
        "description": "High steady memory, moderate CPU with query spikes",
    },
    "batch_hpc": {
        "count": VMS_PER_PROFILE,
        "description": "Sustained high CPU during jobs, then idle",
    },
    "microservices": {
        "count": VMS_PER_PROFILE,
        "description": "Low-medium CPU, variable memory, noisy",
    },
    "ml_training": {
        "count": VMS_PER_PROFILE,
        "description": "Long high-CPU bursts, then idle between jobs",
    },
    "idle_dev": {
        "count": VMS_PER_PROFILE,
        "description": "Low usage with occasional small spikes",
    },
}


def generate_web_server(n_vms, n_steps):
    """Web server: diurnal pattern â€” peaks during business hours, low at night."""
    rows = []
    t = np.arange(n_steps)

    for vm_id in range(n_vms):
        # Diurnal base: repeats daily (288 steps = 1 day), peak at noon
        phase = np.random.uniform(-0.3, 0.3)
        amplitude = np.random.uniform(25, 45)
        base_cpu = amplitude * np.sin(2 * np.pi * (t / 288) - np.pi / 2 + phase) + 50

        # Add bursty traffic spikes
        n_spikes = np.random.randint(5, 15)
        for _ in range(n_spikes):
            spike_center = np.random.randint(0, n_steps)
            spike_width = np.random.randint(2, 8)
            spike_height = np.random.uniform(10, 30)
            base_cpu += spike_height * np.exp(-0.5 * ((t - spike_center) / spike_width) ** 2)

        cpu = np.clip(base_cpu + np.random.normal(0, 3, n_steps), 1, 98)
        mem = np.clip(40 + 0.3 * cpu + np.random.normal(0, 5, n_steps), 10, 95)

        for step in range(n_steps):
            rows.append({
                "vm_id": f"aws-web-{vm_id:04d}",
                "workload_type": "web_server",
                "timestamp_sec": step * TIME_INTERVAL_SEC,
                "cpu_usage_pct": round(cpu[step], 2),
                "memory_usage_pct": round(mem[step], 2),
            })
    return rows


def generate_database(n_vms, n_steps):
    """Database: high steady memory, moderate CPU with periodic query bursts."""
    rows = []
    t = np.arange(n_steps)

    for vm_id in range(n_vms):
        base_mem = np.random.uniform(65, 85)
        mem = np.clip(base_mem + np.random.normal(0, 2, n_steps), 50, 98)

        base_cpu = np.random.uniform(20, 40)
        cpu = base_cpu * np.ones(n_steps)

        # Query bursts every ~30-60 minutes
        burst_interval = np.random.randint(6, 12)
        for i in range(0, n_steps, burst_interval):
            burst_len = np.random.randint(2, 5)
            burst_height = np.random.uniform(20, 50)
            cpu[i:i + burst_len] += burst_height

        cpu = np.clip(cpu + np.random.normal(0, 3, n_steps), 5, 98)

        for step in range(n_steps):
            rows.append({
                "vm_id": f"aws-db-{vm_id:04d}",
                "workload_type": "database",
                "timestamp_sec": step * TIME_INTERVAL_SEC,
                "cpu_usage_pct": round(cpu[step], 2),
                "memory_usage_pct": round(mem[step], 2),
            })
    return rows


def generate_batch_hpc(n_vms, n_steps):
    """Batch/HPC: sustained high CPU during job windows, then idle."""
    rows = []

    for vm_id in range(n_vms):
        cpu = np.full(n_steps, np.random.uniform(3, 8))  # idle baseline

        # 1-3 job windows
        n_jobs = np.random.randint(1, 4)
        for _ in range(n_jobs):
            start = np.random.randint(0, n_steps - 20)
            duration = np.random.randint(12, 72)  # 1-6 hours
            end = min(start + duration, n_steps)
            cpu[start:end] = np.random.uniform(85, 98)

        cpu = np.clip(cpu + np.random.normal(0, 2, n_steps), 1, 99)
        mem = np.clip(np.random.uniform(15, 35) + np.random.normal(0, 3, n_steps), 5, 60)

        for step in range(n_steps):
            rows.append({
                "vm_id": f"aws-batch-{vm_id:04d}",
                "workload_type": "batch_hpc",
                "timestamp_sec": step * TIME_INTERVAL_SEC,
                "cpu_usage_pct": round(cpu[step], 2),
                "memory_usage_pct": round(mem[step], 2),
            })
    return rows


def generate_microservices(n_vms, n_steps):
    """Microservices: low-medium CPU, variable memory, noisy patterns."""
    rows = []

    for vm_id in range(n_vms):
        # Noisy baseline
        base_cpu = np.random.uniform(10, 35)
        cpu = base_cpu + np.random.normal(0, 8, n_steps)

        # Occasional container scaling spikes
        for _ in range(np.random.randint(3, 10)):
            spike = np.random.randint(0, n_steps)
            width = np.random.randint(1, 4)
            cpu[spike:spike + width] += np.random.uniform(15, 35)

        cpu = np.clip(cpu, 2, 85)

        base_mem = np.random.uniform(25, 55)
        mem = np.clip(base_mem + np.random.normal(0, 6, n_steps), 10, 80)

        for step in range(n_steps):
            rows.append({
                "vm_id": f"aws-micro-{vm_id:04d}",
                "workload_type": "microservices",
                "timestamp_sec": step * TIME_INTERVAL_SEC,
                "cpu_usage_pct": round(cpu[step], 2),
                "memory_usage_pct": round(mem[step], 2),
            })
    return rows


def generate_ml_training(n_vms, n_steps):
    """ML Training: long high-CPU bursts (training epochs), then idle between jobs."""
    rows = []

    for vm_id in range(n_vms):
        cpu = np.full(n_steps, np.random.uniform(2, 10))  # idle

        # 1-2 training runs (each 2-8 hours)
        n_runs = np.random.randint(1, 3)
        for _ in range(n_runs):
            start = np.random.randint(0, max(1, n_steps - 48))
            duration = np.random.randint(24, 96)  # 2-8 hours
            end = min(start + duration, n_steps)
            # Training: sustained ~90-99% CPU
            cpu[start:end] = np.random.uniform(88, 99)
            # Short data loading dips every ~30 min
            for dip in range(start, end, 6):
                if dip < n_steps:
                    cpu[dip] = np.random.uniform(20, 40)

        cpu = np.clip(cpu + np.random.normal(0, 1.5, n_steps), 1, 99)
        # ML training: high memory during runs
        mem = np.where(cpu > 50, np.random.uniform(60, 90), np.random.uniform(10, 25))
        mem = np.clip(mem + np.random.normal(0, 3, n_steps), 5, 98)

        for step in range(n_steps):
            rows.append({
                "vm_id": f"aws-ml-{vm_id:04d}",
                "workload_type": "ml_training",
                "timestamp_sec": step * TIME_INTERVAL_SEC,
                "cpu_usage_pct": round(cpu[step], 2),
                "memory_usage_pct": round(mem[step], 2),
            })
    return rows


def generate_idle_dev(n_vms, n_steps):
    """Idle/Dev: very low usage with occasional small spikes."""
    rows = []

    for vm_id in range(n_vms):
        cpu = np.clip(np.random.uniform(1, 8, n_steps) + np.random.normal(0, 2, n_steps), 0.5, 15)

        # Occasional developer activity
        for _ in range(np.random.randint(2, 6)):
            start = np.random.randint(0, n_steps - 3)
            cpu[start:start + 3] = np.random.uniform(15, 40)

        mem = np.clip(np.random.uniform(8, 20, n_steps) + np.random.normal(0, 3, n_steps), 3, 35)

        for step in range(n_steps):
            rows.append({
                "vm_id": f"aws-dev-{vm_id:04d}",
                "workload_type": "idle_dev",
                "timestamp_sec": step * TIME_INTERVAL_SEC,
                "cpu_usage_pct": round(cpu[step], 2),
                "memory_usage_pct": round(mem[step], 2),
            })
    return rows


GENERATORS = {
    "web_server": generate_web_server,
    "database": generate_database,
    "batch_hpc": generate_batch_hpc,
    "microservices": generate_microservices,
    "ml_training": generate_ml_training,
    "idle_dev": generate_idle_dev,
}


def main():
    print("=" * 60)
    print("AWS Workload Trace Generator")
    print("=" * 60)

    all_rows = []
    for profile_name, profile_cfg in PROFILES.items():
        n_vms = profile_cfg["count"]
        print(f"\n  Generating {profile_name}: {n_vms} VMs Ã— {N_STEPS} steps...", end=" ", flush=True)
        rows = GENERATORS[profile_name](n_vms, N_STEPS)
        all_rows.extend(rows)
        print(f"-> {len(rows)} rows")

    df = pd.DataFrame(all_rows)

    # Add readable timestamp
    df["timestamp"] = pd.to_datetime("2025-07-21") + pd.to_timedelta(df["timestamp_sec"], unit="s")

    # Reorder columns
    df = df[["vm_id", "workload_type", "timestamp", "timestamp_sec", "cpu_usage_pct", "memory_usage_pct"]]

    out_dir = os.path.join(DATA_DIR, "AWS", "trace")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "aws_workload_traces.csv")
    df.to_csv(out_path, index=False)

    print(f"\nâœ“ Saved {len(df)} rows ({df['vm_id'].nunique()} VMs) to {out_path}")
    print(f"  File size: {os.path.getsize(out_path) / 1024 / 1024:.1f} MB")

    # Summary stats per workload type
    print("\n--- Summary per Workload Type ---")
    summary = df.groupby("workload_type").agg(
        vms=("vm_id", "nunique"),
        avg_cpu=("cpu_usage_pct", "mean"),
        std_cpu=("cpu_usage_pct", "std"),
        avg_mem=("memory_usage_pct", "mean"),
        std_mem=("memory_usage_pct", "std"),
    ).round(1)
    print(summary.to_string())


if __name__ == "__main__":
    main()

