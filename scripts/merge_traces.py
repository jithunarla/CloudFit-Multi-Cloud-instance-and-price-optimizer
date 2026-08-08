"""
Merge All 3 Cloud Traces into One Combined File (BALANCED)
Downsamples AWS/Azure to match GCP's row count for balanced clustering.
Full 7-day files remain untouched for forecasting.

Input:
  - data/AWS/trace/aws_workload_traces.csv      (7 days, ~1.1M rows)
  - data/Azure/trace/azure_workload_traces.csv   (7 days, ~1.1M rows)
  - data/Google/trace/gcp_traces_clean.csv        (real Borg, ~162K rows)

Output:
  - data/combined_traces.csv                      (balanced ~486K rows)
"""

import pandas as pd
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def main():
    print("=" * 60)
    print("Merging All Cloud Traces (Balanced)")
    print("=" * 60)

    files = {
        "AWS":   os.path.join(DATA_DIR, "AWS", "trace", "aws_workload_traces.csv"),
        "Azure": os.path.join(DATA_DIR, "Azure", "trace", "azure_workload_traces.csv"),
        "GCP":   os.path.join(DATA_DIR, "Google", "trace", "gcp_traces_clean.csv"),
    }

    traces = {}
    for provider, path in files.items():
        print(f"\n  Loading {provider}...")
        df = pd.read_csv(path)
        df["provider"] = provider
        traces[provider] = df
        print(f"    {len(df):,} rows, {df['vm_id'].nunique():,} VMs")

    # Find the smallest provider (GCP) to balance
    min_rows = min(len(t) for t in traces.values())
    print(f"\n  Target rows per provider: {min_rows:,} (matching smallest = GCP)")

    # Downsample larger providers
    balanced = []
    for provider, df in traces.items():
        if len(df) > min_rows:
            # Sample evenly across workload types to preserve distribution
            sampled = df.groupby("workload_type", group_keys=False).apply(
                lambda g: g.sample(n=min(len(g), min_rows // df["workload_type"].nunique()),
                                    random_state=42)
            )
            # If still over, trim
            if len(sampled) > min_rows:
                sampled = sampled.sample(n=min_rows, random_state=42)
            balanced.append(sampled)
            print(f"  {provider}: downsampled {len(df):,} -> {len(sampled):,}")
        else:
            balanced.append(df)
            print(f"  {provider}: kept as-is ({len(df):,})")

    # Ensure consistent columns
    keep_cols = ["provider", "vm_id", "workload_type", "timestamp", "timestamp_sec",
                 "cpu_usage_pct", "memory_usage_pct"]

    combined = pd.concat(
        [t[keep_cols] for t in balanced],
        ignore_index=True
    )

    # Summary
    print(f"\n  Combined: {len(combined):,} total rows")
    print("\n  Per-provider breakdown:")
    summary = combined.groupby("provider").agg(
        rows=("vm_id", "count"),
        vms=("vm_id", "nunique"),
        avg_cpu=("cpu_usage_pct", "mean"),
        avg_mem=("memory_usage_pct", "mean"),
    ).round(1)
    print(summary.to_string())

    # Save
    out_path = os.path.join(DATA_DIR, "combined_traces.csv")
    combined.to_csv(out_path, index=False)
    print(f"\n  [OK] Saved to {out_path}")
    print(f"    File size: {os.path.getsize(out_path) / 1024 / 1024:.1f} MB")

    # Also print balance check
    counts = combined["provider"].value_counts()
    imbalance = (counts.max() - counts.min()) / counts.mean() * 100
    if imbalance < 5:
        print(f"\n  [OK] Balance check: {imbalance:.1f}% imbalance (GOOD)")
    else:
        print(f"\n  [WARNING] Balance check: {imbalance:.1f}% imbalance")


if __name__ == "__main__":
    main()
