"""
Clean and Preprocess All Datasets for ML Pipeline

WHAT THIS SCRIPT DOES:
======================

1. GCP BORG TRACES (the big one):
   - Parses 'average_usage' dict strings → extracts numeric cpu/memory values
   - Parses 'resource_request' dict strings → extracts requested cpu/memory
   - Converts machine fractions (0.0-1.0) → percentages (0-100%)
   - Creates vm_id from machine_id + collection_id
   - Drops 124K rows with null hardware counters
   - Drops unnecessary columns (34 → 6 clean columns)
   - Filters only SCHEDULE/FINISH events (active workloads)
   - Output schema matches AWS/Azure: vm_id, workload_type, timestamp, cpu_usage_pct, memory_usage_pct

2. UNIFIED PRICING:
   - Fills 502 null spot_price values with on_demand_price (conservative estimate)
   - Recalculates spot_savings_pct

3. AWS & AZURE TRACES:
   - Already clean — no changes needed

OUTPUT FILES:
   data/Google/trace/gcp_traces_clean.csv
   data/unified_pricing.csv (overwritten with nulls fixed)
"""

import pandas as pd
import numpy as np
import ast
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def clean_gcp_borg_traces():
    """
    Clean GCP Borg traces — the main preprocessing task.

    Problems found:
      1. average_usage, maximum_usage, resource_request are STRING columns
         containing Python dicts like "{'cpus': 0.024, 'memory': 0.003}"
      2. CPU/memory values are machine FRACTIONS (0.0 = 0%, 1.0 = 100% of machine)
      3. 124,688 nulls in cycles_per_instruction and memory_accesses_per_instruction
      4. 34 columns, most irrelevant for our clustering
      5. No vm_id column — need to create from machine_id/collection_id
      6. Event types include FAIL, LOST, EVICT — we only want active workloads

    Steps:
      1. Parse dict strings into numeric columns
      2. Convert fractions → percentages (multiply by 100)
      3. Create vm_id from machine_id + collection_id
      4. Filter to SCHEDULE + FINISH events only
      5. Assign workload_type based on scheduling_class
      6. Keep only the 6 columns matching AWS/Azure schema
    """
    print("[GCP] Loading Borg traces (this may take a moment)...")
    df = pd.read_csv(os.path.join(DATA_DIR, "Google", "trace", "borg_traces_data.csv"))
    print(f"  Raw: {len(df):,} rows, {len(df.columns)} columns")
    print(f"  Nulls in average_usage: {df['average_usage'].isnull().sum():,}")

    # --- Step 1: Parse average_usage dict strings ---
    print("[GCP] Parsing average_usage dicts...")

    def parse_dict_col(col):
        """Parse a column of Python dict strings into cpu and memory columns."""
        def safe_parse(x):
            if pd.isna(x):
                return {"cpus": np.nan, "memory": np.nan}
            try:
                d = ast.literal_eval(str(x))
                return {
                    "cpus": d.get("cpus", np.nan),
                    "memory": d.get("memory", np.nan),
                }
            except:
                return {"cpus": np.nan, "memory": np.nan}

        parsed = col.apply(safe_parse)
        return (
            parsed.apply(lambda d: d["cpus"]),
            parsed.apply(lambda d: d["memory"]),
        )

    df["avg_cpu_frac"], df["avg_mem_frac"] = parse_dict_col(df["average_usage"])

    # Also parse resource_request for requested (allocated) resources
    print("[GCP] Parsing resource_request dicts...")
    df["req_cpu_frac"], df["req_mem_frac"] = parse_dict_col(df["resource_request"])

    # --- Step 2: Convert fractions → percentages ---
    # Borg values are fractions of a normalized machine (0.0 to ~1.0+)
    # Multiply by 100 to get percentages matching AWS/Azure format
    print("[GCP] Converting fractions → percentages...")
    df["cpu_usage_pct"] = (df["avg_cpu_frac"] * 100).clip(0, 100).round(2)
    df["memory_usage_pct"] = (df["avg_mem_frac"] * 100).clip(0, 100).round(2)

    # --- Step 3: Filter active workload events only ---
    print("[GCP] Filtering active events (SCHEDULE, FINISH)...")
    before = len(df)
    df = df[df["event"].isin(["SCHEDULE", "FINISH"])]
    print(f"  Dropped {before - len(df):,} non-active events (FAIL, LOST, EVICT, ENABLE)")

    # --- Step 4: Drop rows with null CPU/memory ---
    before = len(df)
    df = df.dropna(subset=["cpu_usage_pct", "memory_usage_pct"])
    print(f"  Dropped {before - len(df):,} rows with null CPU/memory")

    # --- Step 5: Create vm_id ---
    df["vm_id"] = "gcp-" + df["machine_id"].astype(str) + "-" + df["collection_id"].astype(str)

    # --- Step 6: Assign workload_type from scheduling_class ---
    # Borg scheduling classes: 0-1 = batch, 2-3 = production/service
    scheduling_map = {
        0: "batch_hpc",        # Non-production batch
        1: "batch_hpc",        # Non-production batch
        2: "web_server",       # Production — latency-sensitive
        3: "database",         # Production — high priority
    }
    df["workload_type"] = df["scheduling_class"].map(scheduling_map).fillna("microservices")

    # --- Step 7: Create timestamp ---
    # Borg 'time' values are microseconds — some are int64 max (sentinel for "unknown")
    # Filter those out first, then normalize
    max_valid_time = 1_000_000_000_000_000  # ~31 years in microseconds — anything above is sentinel
    before = len(df)
    df = df[df["time"] < max_valid_time]
    print(f"  Dropped {before - len(df):,} rows with sentinel timestamps")

    min_time = df["time"].min()
    df["timestamp_sec"] = ((df["time"] - min_time) / 1_000_000).astype(int)
    # Cap to 24 hours (86400 sec) for consistency with AWS/Azure
    df["timestamp_sec"] = df["timestamp_sec"] % 86400
    df["timestamp"] = pd.to_datetime("2025-07-21") + pd.to_timedelta(df["timestamp_sec"], unit="s")

    # --- Step 8: Select final columns (matching AWS/Azure schema) ---
    clean = df[["vm_id", "workload_type", "timestamp", "timestamp_sec",
                 "cpu_usage_pct", "memory_usage_pct"]].copy()

    # Drop duplicates
    before = len(clean)
    clean = clean.drop_duplicates()
    print(f"  Dropped {before - len(clean):,} duplicate rows")

    # --- Save ---
    out_path = os.path.join(DATA_DIR, "Google", "trace", "gcp_traces_clean.csv")
    clean.to_csv(out_path, index=False)
    print(f"\n  ✓ Saved {len(clean):,} clean rows to {out_path}")
    print(f"    File size: {os.path.getsize(out_path) / 1024 / 1024:.1f} MB")
    print(f"    Unique VMs: {clean['vm_id'].nunique():,}")
    print(f"    CPU range: [{clean['cpu_usage_pct'].min():.2f}, {clean['cpu_usage_pct'].max():.2f}]")
    print(f"    Memory range: [{clean['memory_usage_pct'].min():.2f}, {clean['memory_usage_pct'].max():.2f}]")

    print("\n  Per-workload stats:")
    print(clean.groupby("workload_type").agg(
        count=("vm_id", "count"),
        vms=("vm_id", "nunique"),
        avg_cpu=("cpu_usage_pct", "mean"),
        avg_mem=("memory_usage_pct", "mean"),
    ).round(1).to_string())

    return clean


def fix_unified_pricing():
    """
    Fix unified_pricing.csv:
      - Fill 502 null spot_price with on_demand_price (no spot = pay full price)
      - Recalculate spot_savings_pct
    """
    path = os.path.join(DATA_DIR, "unified_pricing.csv")
    df = pd.read_csv(path)

    nulls_before = df["spot_price"].isnull().sum()
    print(f"\n[PRICING] Fixing {nulls_before} null spot_price values...")

    # Fill missing spot prices with on_demand (conservative: assume no discount)
    df["spot_price"] = df["spot_price"].fillna(df["on_demand_price"])

    # Recalculate savings
    df["spot_savings_pct"] = np.where(
        df["on_demand_price"] > 0,
        ((df["on_demand_price"] - df["spot_price"]) / df["on_demand_price"] * 100).round(1),
        0,
    )

    df.to_csv(path, index=False)
    print(f"  ✓ Fixed! Nulls remaining: {df['spot_price'].isnull().sum()}")
    print(f"  Saved to {path}")


def verify_all():
    """Print final readiness check for all datasets."""
    print("\n" + "=" * 60)
    print("FINAL READINESS CHECK")
    print("=" * 60)

    datasets = {
        "AWS traces": "AWS/trace/aws_workload_traces.csv",
        "Azure traces": "Azure/trace/azure_workload_traces.csv",
        "GCP traces (clean)": "Google/trace/gcp_traces_clean.csv",
        "Unified pricing": "unified_pricing.csv",
        "Cross-cloud mapping": "cross_cloud_mapping.csv",
    }

    for name, path in datasets.items():
        full_path = os.path.join(DATA_DIR, path)
        if not os.path.exists(full_path):
            print(f"  ✗ {name}: FILE MISSING!")
            continue
        df = pd.read_csv(full_path)
        nulls = df.isnull().sum().sum()
        dupes = df.duplicated().sum()
        status = "✅ READY" if nulls == 0 and dupes == 0 else f"⚠️ {nulls} nulls, {dupes} dupes"
        print(f"  {status} | {name}: {len(df):>10,} rows, {len(df.columns)} cols")


def main():
    print("=" * 60)
    print("Dataset Preprocessing & Cleaning")
    print("=" * 60)

    # 1. Clean GCP Borg traces
    print("\n--- GCP Borg Traces ---")
    clean_gcp_borg_traces()

    # 2. Fix pricing nulls
    print("\n--- Unified Pricing ---")
    fix_unified_pricing()

    # 3. Final check
    verify_all()


if __name__ == "__main__":
    main()
