"""
================================================================================
CloudFit — Demo Log Cleaner
================================================================================
Reads the 3 raw demo log files, detects and fixes all data quality issues,
prints a full cleaning report, and saves clean versions ready for the pipeline.

CLEANING STEPS (per file):
  1.  Drop fully-empty rows
  2.  Strip whitespace from all string columns
  3.  Drop rows missing vm_id (unidentifiable)
  4.  Remove duplicate rows
  5.  Normalise timestamp to YYYY-MM-DD HH:MM:SS (handles mixed formats)
  6.  Recompute timestamp_sec from normalised timestamp
  7.  Clip cpu_usage_pct to [0, 100]  (fixes > 100 glitches and -1 offline flags)
  8.  Clip memory_usage_pct to [0, 100]
  9.  Forward-fill remaining NaN in cpu/mem (within each VM's time series)
  10. Drop rows still missing cpu or mem after fill
  11. Remove extra / unexpected columns (keep only pipeline schema)
  12. Normalise provider + workload_type case

OUTPUT:
  data/demo_logs/aws_prod_webservers_clean.csv
  data/demo_logs/azure_ml_cluster_clean.csv
  data/demo_logs/gcp_database_batch_clean.csv
"""

import os
import warnings
import pandas as pd
import numpy as np
from datetime import datetime

warnings.filterwarnings("ignore")

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
LOG_DIR     = os.path.join(PROJECT_DIR, "data", "demo_logs")

# Pipeline schema — only these columns are kept after cleaning
SCHEMA_COLS = ["provider", "vm_id", "workload_type",
               "timestamp", "timestamp_sec",
               "cpu_usage_pct", "memory_usage_pct"]

TIMESTAMP_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%m/%d/%Y %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
]

def parse_timestamp(ts_str):
    """Try multiple formats, return normalised string or NaT."""
    if pd.isna(ts_str):
        return pd.NaT
    ts_str = str(ts_str).strip()
    for fmt in TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(ts_str, fmt)
        except ValueError:
            continue
    return pd.NaT


def sep(title, width=64, ch="-"):
    side = (width - len(title) - 2) // 2
    print(f"\n{ch*side} {title} {ch*(width-side-len(title)-2)}")


def clean_file(raw_path: str, clean_path: str, label: str):
    sep(f"Cleaning: {label}")
    df_raw = pd.read_csv(raw_path, dtype=str)          # read all as str to avoid coercions
    n_raw  = len(df_raw)
    report = {}

    # ── 1. Drop fully-empty rows ─────────────────────────────────────
    before = len(df_raw)
    df_raw = df_raw.dropna(how="all")
    report["empty_rows_dropped"] = before - len(df_raw)

    # ── 2. Strip whitespace from all string columns ───────────────────
    str_cols = df_raw.select_dtypes("object").columns
    df_raw[str_cols] = df_raw[str_cols].applymap(lambda x: x.strip() if isinstance(x, str) else x)

    # ── 3. Drop rows missing vm_id ────────────────────────────────────
    before = len(df_raw)
    df_raw = df_raw[df_raw["vm_id"].notna() & (df_raw["vm_id"] != "")]
    report["missing_vm_id_dropped"] = before - len(df_raw)

    # ── 4. Remove duplicates ──────────────────────────────────────────
    before = len(df_raw)
    df_raw = df_raw.drop_duplicates()
    report["duplicates_removed"] = before - len(df_raw)

    # ── 5. Normalise timestamps ───────────────────────────────────────
    df_raw["timestamp_parsed"] = df_raw["timestamp"].apply(parse_timestamp)
    bad_ts = df_raw["timestamp_parsed"].isna().sum()
    report["bad_timestamps_fixed"] = bad_ts
    # Drop rows where we couldn't parse the timestamp
    df_raw = df_raw[df_raw["timestamp_parsed"].notna()]
    df_raw["timestamp"] = df_raw["timestamp_parsed"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_raw = df_raw.drop(columns=["timestamp_parsed"])

    # ── 6. Recompute timestamp_sec ────────────────────────────────────
    df_raw["timestamp_sec"] = pd.to_datetime(df_raw["timestamp"]).astype(np.int64) // 10**9

    # ── 7 & 8. Convert numeric + clip to [0, 100] ────────────────────
    df_raw["cpu_usage_pct"]    = pd.to_numeric(df_raw["cpu_usage_pct"],    errors="coerce")
    df_raw["memory_usage_pct"] = pd.to_numeric(df_raw["memory_usage_pct"], errors="coerce")

    cpu_out_of_range = ((df_raw["cpu_usage_pct"] < 0) | (df_raw["cpu_usage_pct"] > 100)).sum()
    mem_out_of_range = ((df_raw["memory_usage_pct"] < 0) | (df_raw["memory_usage_pct"] > 100)).sum()
    report["cpu_clipped"]  = int(cpu_out_of_range)
    report["mem_clipped"]  = int(mem_out_of_range)

    df_raw["cpu_usage_pct"]    = df_raw["cpu_usage_pct"].clip(0, 100)
    df_raw["memory_usage_pct"] = df_raw["memory_usage_pct"].clip(0, 100)

    # ── 9. Forward-fill NaN within each VM ───────────────────────────
    nan_before = df_raw[["cpu_usage_pct","memory_usage_pct"]].isna().sum().sum()
    df_raw = df_raw.sort_values(["vm_id", "timestamp_sec"])
    df_raw[["cpu_usage_pct","memory_usage_pct"]] = (
        df_raw.groupby("vm_id")[["cpu_usage_pct","memory_usage_pct"]]
        .transform(lambda s: s.ffill().bfill())
    )
    nan_after = df_raw[["cpu_usage_pct","memory_usage_pct"]].isna().sum().sum()
    report["nan_filled"] = int(nan_before - nan_after)

    # ── 10. Drop remaining NaN rows ───────────────────────────────────
    before = len(df_raw)
    df_raw = df_raw.dropna(subset=["cpu_usage_pct","memory_usage_pct"])
    report["unfillable_rows_dropped"] = before - len(df_raw)

    # ── 11. Keep only pipeline schema columns ─────────────────────────
    extra_cols = [c for c in df_raw.columns if c not in SCHEMA_COLS]
    report["extra_cols_removed"] = extra_cols
    df_clean = df_raw[[c for c in SCHEMA_COLS if c in df_raw.columns]].copy()

    # ── 12. Normalise provider + workload_type case ───────────────────
    df_clean["provider"]      = df_clean["provider"].str.strip().str.upper()
    # Normalise provider: GCP stays GCP, keep Azure as Azure for pipeline
    provider_map = {"AZURE": "Azure", "AWS": "AWS", "GCP": "GCP"}
    df_clean["provider"] = df_clean["provider"].map(provider_map).fillna(df_clean["provider"])
    df_clean["workload_type"] = df_clean["workload_type"].str.strip().str.lower()

    # ── Print cleaning report ─────────────────────────────────────────
    n_clean = len(df_clean)
    print(f"  Raw rows              : {n_raw:,}")
    print(f"  Empty rows dropped    : {report['empty_rows_dropped']}")
    print(f"  Missing vm_id dropped : {report['missing_vm_id_dropped']}")
    print(f"  Duplicates removed    : {report['duplicates_removed']}")
    print(f"  Bad timestamps        : {report['bad_timestamps_fixed']} (re-parsed/dropped)")
    print(f"  CPU values clipped    : {report['cpu_clipped']}  (out of [0,100])")
    print(f"  Mem values clipped    : {report['mem_clipped']}  (out of [0,100])")
    print(f"  NaN values filled     : {report['nan_filled']}  (forward-fill within VM)")
    print(f"  Unfillable rows       : {report['unfillable_rows_dropped']}")
    if report['extra_cols_removed']:
        print(f"  Extra cols removed    : {report['extra_cols_removed']}")
    print(f"  ──────────────────────────────────────────")
    print(f"  Clean rows            : {n_clean:,}  ({n_clean/max(n_raw,1)*100:.1f}% retained)")
    print(f"  Unique VMs            : {df_clean['vm_id'].nunique()}")
    print(f"  Providers             : {df_clean['provider'].unique().tolist()}")
    print(f"  Workload types        : {df_clean['workload_type'].unique().tolist()}")

    df_clean.to_csv(clean_path, index=False)
    print(f"  ✓ Saved clean file → {clean_path}")
    return df_clean, report


def main():
    print("=" * 64)
    print("CloudFit — Demo Log Cleaner")
    print("=" * 64)

    files = [
        ("aws_prod_webservers_raw.csv",  "aws_prod_webservers_clean.csv",  "AWS Web Servers"),
        ("azure_ml_cluster_raw.csv",     "azure_ml_cluster_clean.csv",     "Azure ML Cluster"),
        ("gcp_database_batch_raw.csv",   "gcp_database_batch_clean.csv",   "GCP Database & Streaming"),
    ]

    all_clean = []
    for raw_name, clean_name, label in files:
        raw_p   = os.path.join(LOG_DIR, raw_name)
        clean_p = os.path.join(LOG_DIR, clean_name)
        if not os.path.exists(raw_p):
            print(f"\n  [SKIP] {raw_name} not found. Run generate_demo_logs.py first.")
            continue
        df_c, _ = clean_file(raw_p, clean_p, label)
        all_clean.append(df_c)

    # ── Combined stats ────────────────────────────────────────────────
    if all_clean:
        sep("COMBINED CLEAN DATASET SUMMARY", ch="=")
        combined = pd.concat(all_clean, ignore_index=True)
        print(f"\n  Total rows      : {len(combined):,}")
        print(f"  Total VMs       : {combined['vm_id'].nunique()}")
        print(f"  Providers       : {combined['provider'].value_counts().to_dict()}")
        print(f"  Workload types  :")
        for wt, cnt in combined['workload_type'].value_counts().items():
            print(f"    {wt:<25} {cnt:>5} rows")
        print(f"\n  CPU  — mean={combined['cpu_usage_pct'].mean():.1f}%  "
              f"std={combined['cpu_usage_pct'].std():.1f}%  "
              f"max={combined['cpu_usage_pct'].max():.1f}%")
        print(f"  MEM  — mean={combined['memory_usage_pct'].mean():.1f}%  "
              f"std={combined['memory_usage_pct'].std():.1f}%  "
              f"max={combined['memory_usage_pct'].max():.1f}%")
        print(f"  NaN remaining   : {combined.isnull().sum().sum()}")
        print(f"\n  ✓ All files cleaned. Ready for CloudFit demo.")

    print("\n" + "=" * 64)


if __name__ == "__main__":
    main()
