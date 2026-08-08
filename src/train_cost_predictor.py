"""
================================================================================
CloudFit — Stage 3: Cost Prediction & Instance Recommendation
================================================================================

PURPOSE:
    Given the forecasted peak CPU/Memory usage per cluster (from Stage 2),
    recommend the cheapest-fitting cloud instance on each provider and compute
    the potential cost savings vs. the current (observed) provisioning.

PIPELINE:
    1. Load forecasting metrics + cluster profiles + unified pricing catalogue
    2. For each cluster:
       a. Derive peak CPU/Memory from cluster profile (p95 headroom approach)
       b. Use ensemble forecast to project 24-h peak
       c. Match to smallest fitting instance per provider (CPU + Memory both fit)
       d. Compute current vs recommended hourly/monthly cost
       e. Flag over-provisioned VMs (utilisation < 40%)
    3. Print full cost report + savings summary table

OUTPUT:
    models/cost_report.csv          — per-cluster recommendation
    models/instance_recommendation.pkl  — structured dict for downstream use
"""

import os
import warnings
import joblib

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================================
# PATHS
# ============================================================================

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data")
MODEL_DIR   = os.path.join(PROJECT_DIR, "models")

# ============================================================================
# HELPERS
# ============================================================================

def sep(title="", width=72, ch="="):
    if title:
        side = (width - len(title) - 2) // 2
        print(f"\n{ch*side} {title} {ch*(width-side-len(title)-2)}")
    else:
        print(ch * width)

# ============================================================================
# WORKLOAD → INSTANCE SIZING LOGIC
# ============================================================================

# CPU/Memory headroom margin — size for peak + 20% safety buffer
HEADROOM = 1.20

# Over-provisioning threshold — if avg uilisation < this → over-provisioned
OVER_PROV_THRESHOLD = 0.40   # 40 %

# Monthly hours assumption
HOURS_PER_MONTH = 730

# vCPU-to-CPU-% mapping: 1 vCPU ≈ 100% of one core
# Peak CPU% × headroom / 100 = required vCPUs (ceil)
# Peak Mem%  × headroom / 100 × assumed_ram_GB = required memory GB
# For sizing we use cluster avg_mem + headroom and derive GB from the
# *current* instance's RAM. Since we don't know current instance exactly,
# we assume a reference RAM of 16 GB (common default) and derive needed GB.
REFERENCE_RAM_GB = 16.0      # baseline for %-to-GB conversion

# Maximum memory multiplier cap: never recommend an instance with more than
# MAX_MEM_OVERSIZE x the required memory (prevents ultramem matching).
MAX_MEM_OVERSIZE = 4.0

# Standard 4-vCPU baseline instances per provider (reliable reference points).
# These represent the "current provisioning" assumption for cost comparison.
BASELINE_INSTANCES = {
    "AWS"  : {"type": "m5.xlarge",       "vcpus": 4, "mem_gb": 16.0,  "price": 0.1920},
    "AZURE": {"type": "Standard_D4s_v3", "vcpus": 4, "mem_gb": 16.0,  "price": 0.1920},
    "GCP"  : {"type": "n2-standard-4",   "vcpus": 4, "mem_gb": 16.0,  "price": 0.1906},
}

def cpu_pct_to_vcpus(cpu_pct: float, n_vcpus_current: int = 4) -> int:
    """Convert peak CPU % to required vCPUs with headroom."""
    needed = (cpu_pct / 100.0) * n_vcpus_current * HEADROOM
    return max(1, int(np.ceil(needed)))

def mem_pct_to_gb(mem_pct: float, ram_gb: float = REFERENCE_RAM_GB) -> float:
    """Convert peak memory % to required GB with headroom."""
    return max(0.5, (mem_pct / 100.0) * ram_gb * HEADROOM)

def find_best_instance(pricing_df: pd.DataFrame,
                       provider: str,
                       need_vcpus: int,
                       need_mem_gb: float,
                       family: str = None) -> pd.Series | None:
    """
    Find the cheapest instance on `provider` that fits:
      vcpus  >= need_vcpus  AND  <= need_vcpus * 4    (prevent massive oversizing)
      memory >= need_mem_gb AND  <= need_mem_gb * MAX_MEM_OVERSIZE

    Tries preferred family first, falls back to general_purpose, then any family.
    """
    sub = pricing_df[pricing_df["provider"].str.upper() == provider.upper()].copy()

    # Hard floor: must fit the workload
    sub = sub[
        (sub["vcpus"]     >= need_vcpus) &
        (sub["memory_gb"] >= need_mem_gb)
    ]
    if sub.empty:
        return None

    # Hard ceiling: cap to prevent recommending 976GB servers for 6GB workloads
    max_mem = need_mem_gb * MAX_MEM_OVERSIZE
    max_cpu = need_vcpus  * 4
    capped  = sub[(sub["vcpus"] <= max_cpu) & (sub["memory_gb"] <= max_mem)]
    if not capped.empty:
        sub = capped

    # Try preferred family
    if family and family != "general_purpose":
        fam_sub = sub[sub["family"] == family]
        if not fam_sub.empty:
            # Sanity check: family match shouldn't be >10× memory needed
            sane = fam_sub[fam_sub["memory_gb"] <= need_mem_gb * 10]
            sub = sane if not sane.empty else fam_sub
        else:
            # Fall back to general_purpose
            gp = sub[sub["family"] == "general_purpose"]
            if not gp.empty:
                sub = gp
    else:
        gp = sub[sub["family"] == "general_purpose"]
        if not gp.empty:
            sub = gp

    # Cheapest fit
    sub = sub.sort_values(["on_demand_price", "vcpus", "memory_gb"])
    return sub.iloc[0]

# Cluster-specific workload type mapping based on CPU/Memory profiles
CLUSTER_WORKLOAD_MAP = {
    0: "web_server",           # Avg CPU 48%, Avg Mem 53% — balanced web traffic
    1: "idle_devtest",         # Avg CPU 0.7%, Avg Mem 0.3% — nearly idle
    2: "microservices",        # Avg CPU 24%, Avg Mem 39% — lightweight services
    3: "batch_processing",     # Avg CPU 5%, Avg Mem 14% — periodic batch jobs
    4: "database",             # Avg CPU 42%, Avg Mem 75% — memory-heavy DB
    5: "stream_processing",    # Avg CPU 9%, Avg Mem 24% — event-driven streams
    6: "hpc_compute",          # Avg CPU 9%, Avg Mem 19% — burst compute
}

def classify_workload_family(avg_cpu: float, avg_mem: float, cluster_id: int = -1) -> str:
    """
    Classify cluster into instance family.
    Uses cluster-specific mapping first, then falls back to heuristics.
    """
    if cluster_id in CLUSTER_WORKLOAD_MAP:
        return CLUSTER_WORKLOAD_MAP[cluster_id]

    ratio = avg_cpu / (avg_mem + 1e-3)
    if ratio > 2.5 and avg_cpu > 20:
        return "compute_optimized"
    elif ratio < 0.4 and avg_mem > 30:
        return "memory_optimized"
    else:
        return "general_purpose"

# ============================================================================
# MAIN
# ============================================================================

def main():
    sep("CloudFit — Stage 3: Cost Prediction & Instance Recommendation")

    # ── 1. Load inputs ────────────────────────────────────────────────
    sep("STEP 1 — LOADING DATA", ch="-")

    profiles_path = os.path.join(MODEL_DIR, "cluster_profiles.csv")
    metrics_path  = os.path.join(MODEL_DIR, "forecasting_metrics.csv")
    pricing_path  = os.path.join(DATA_DIR,  "unified_pricing.csv")
    labels_path   = os.path.join(MODEL_DIR, "cluster_labels.csv")

    for p in [profiles_path, metrics_path, pricing_path, labels_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}\nRun earlier stages first.")

    df_profiles = pd.read_csv(profiles_path)
    df_metrics  = pd.read_csv(metrics_path)
    df_pricing  = pd.read_csv(pricing_path)
    df_labels   = pd.read_csv(labels_path)

    print(f"  Cluster profiles : {len(df_profiles)} clusters")
    print(f"  Forecast metrics : {len(df_metrics)} clusters")
    print(f"  Pricing catalogue: {len(df_pricing):,} instances  "
          f"({df_pricing['provider'].nunique()} providers)")

    # Normalise provider names in pricing
    df_pricing["provider"] = df_pricing["provider"].str.strip().str.upper()
    df_pricing = df_pricing.dropna(subset=["vcpus", "memory_gb", "on_demand_price"])
    df_pricing["vcpus"]          = pd.to_numeric(df_pricing["vcpus"],     errors="coerce")
    df_pricing["memory_gb"]      = pd.to_numeric(df_pricing["memory_gb"], errors="coerce")
    df_pricing["on_demand_price"]= pd.to_numeric(df_pricing["on_demand_price"], errors="coerce")
    df_pricing = df_pricing.dropna(subset=["vcpus", "memory_gb", "on_demand_price"])

    providers = df_pricing["provider"].unique().tolist()
    print(f"  Providers found  : {providers}")

    # ── 2. Compute average VMs per cluster (from labels) ──────────────
    vms_per_cluster = df_labels.groupby("cluster")["vm_id"].nunique().reset_index()
    vms_per_cluster.columns = ["cluster", "n_vms"]

    # ── 3. Merge cluster profiles ─────────────────────────────────────
    # cluster_profiles.csv has cluster as index — reset
    if "cluster" not in df_profiles.columns:
        df_profiles = df_profiles.reset_index().rename(columns={"index": "cluster"})

    df_profiles["cluster"] = df_profiles["cluster"].astype(int)
    df_metrics["cluster"]  = df_metrics["cluster"].astype(int)

    df = df_profiles.merge(df_metrics, on="cluster", how="outer")
    df = df.merge(vms_per_cluster, on="cluster", how="left")
    df["n_vms"] = df["n_vms"].fillna(0).astype(int)

    # ── 4. Compute peak forecast per cluster ──────────────────────────
    # "Forecast peak" = max(observed_max, lstm_predicted) × headroom
    # We use available metrics: avg_cpu + 2×std (≈ p97 of Gaussian approx)
    # and complement with LSTM RMSE as forecast uncertainty.
    def forecast_peak_cpu(row):
        base    = row.get("avg_cpu", 50.0)
        std     = row.get("std_cpu", 10.0) if "std_cpu" in row else 10.0
        max_obs = row.get("max_cpu", base + 2*std)
        rmse    = row.get("lstm_cpu_rmse", 0.0) if not pd.isna(row.get("lstm_cpu_rmse")) else 0.0
        # peak = observed max + LSTM uncertainty buffer
        return min(100.0, max(base + 2*std, max_obs) + rmse * 0.5)

    def forecast_peak_mem(row):
        base    = row.get("avg_mem", 50.0)
        std     = row.get("std_mem", 10.0) if "std_mem" in row else 10.0
        max_obs = row.get("max_mem", base + 2*std)
        rmse    = row.get("lstm_mem_rmse", 0.0) if not pd.isna(row.get("lstm_mem_rmse")) else 0.0
        return min(100.0, max(base + 2*std, max_obs) + rmse * 0.5)

    # ── 5. Build recommendations ──────────────────────────────────────
    sep("STEP 2 — INSTANCE RECOMMENDATIONS PER CLUSTER", ch="-")

    records = []
    ASSUMED_CURRENT_VCPUS = 4      # baseline assumption for unlabelled VMs

    for _, row in df.iterrows():
        c           = int(row["cluster"])
        avg_cpu     = float(row.get("avg_cpu", 50))
        avg_mem     = float(row.get("avg_mem", 50))
        max_cpu     = float(row.get("max_cpu", 80))
        max_mem     = float(row.get("max_mem", 80))
        n_vms       = int(row.get("n_vms",  10))
        n_rows      = int(row.get("n_rows", 0)) if not pd.isna(row.get("n_rows")) else 0

        p_cpu       = forecast_peak_cpu(row)
        p_mem       = forecast_peak_mem(row)
        family      = classify_workload_family(avg_cpu, avg_mem, cluster_id=c)

        need_vcpus  = cpu_pct_to_vcpus(p_cpu, ASSUMED_CURRENT_VCPUS)
        need_mem_gb = mem_pct_to_gb(p_mem)

        ens_lstm    = float(row.get("ens_lstm",    0.5))
        ens_prophet = float(row.get("ens_prophet", 0.5))

        # LSTM quality flag
        r2_flag = ""
        lstm_r2 = row.get("lstm_r2", np.nan)
        if not pd.isna(lstm_r2):
            if lstm_r2 >= 0.5:   r2_flag = "★★★ Excellent"
            elif lstm_r2 >= 0.1: r2_flag = "★★☆ Good"
            elif lstm_r2 >= 0.0: r2_flag = "★☆☆ Moderate"
            else:                r2_flag = "☆☆☆ Prophet-led"
        else:
            r2_flag = "Prophet-only"

        over_prov = (avg_cpu / 100.0 < OVER_PROV_THRESHOLD and
                     avg_mem / 100.0 < OVER_PROV_THRESHOLD)

        cluster_record = {
            "cluster"          : c,
            "n_vms"            : n_vms,
            "avg_cpu_pct"      : round(avg_cpu, 2),
            "avg_mem_pct"      : round(avg_mem, 2),
            "forecast_peak_cpu": round(p_cpu, 2),
            "forecast_peak_mem": round(p_mem, 2),
            "need_vcpus"       : need_vcpus,
            "need_mem_gb"      : round(need_mem_gb, 1),
            "workload_family"  : family,
            "ens_lstm"         : round(ens_lstm, 3),
            "ens_prophet"      : round(ens_prophet, 3),
            "lstm_quality"     : r2_flag,
            "over_provisioned" : over_prov,
        }

        print(f"\n  ── Cluster {c}  ({n_vms} VMs, {n_rows:,} time-steps) ──")
        print(f"     Avg CPU={avg_cpu:.1f}%  Avg MEM={avg_mem:.1f}%  "
              f"Forecast peak → CPU={p_cpu:.1f}%  MEM={p_mem:.1f}%")
        print(f"     Required: {need_vcpus} vCPUs, {need_mem_gb:.1f} GB RAM  "
              f"| Family: {family}  | LSTM: {r2_flag}")
        print(f"     {'⚠️  OVER-PROVISIONED' if over_prov else '✓ Utilisation OK'}")

        total_current_hr  = 0.0
        total_recommend_hr = 0.0

        for prov in providers:
            # Current: use pinned standard baseline (reliable, provider-specific)
            bl          = BASELINE_INSTANCES.get(prov.upper(), BASELINE_INSTANCES["AWS"])
            cur_type    = bl["type"]
            cur_price   = bl["price"]

            # Verify it exists in our pricing CSV; use CSV price if found
            prov_df   = df_pricing[df_pricing["provider"] == prov.upper()]
            found_row = prov_df[prov_df["instance_type"] == cur_type]
            if not found_row.empty:
                cur_price = float(found_row.iloc[0]["on_demand_price"])

            recommended = find_best_instance(df_pricing, prov,
                                              need_vcpus=need_vcpus,
                                              need_mem_gb=need_mem_gb,
                                              family=family)

            rec_price  = float(recommended["on_demand_price"]) if recommended is not None else cur_price
            rec_type   = recommended["instance_type"]  if recommended is not None else "unknown"
            rec_vcpus  = int(recommended["vcpus"])     if recommended is not None else need_vcpus
            rec_mem    = float(recommended["memory_gb"]) if recommended is not None else need_mem_gb

            savings_hr    = (cur_price - rec_price) * n_vms
            savings_month = savings_hr * HOURS_PER_MONTH

            total_current_hr   += cur_price * n_vms
            total_recommend_hr += rec_price * n_vms

            tag = "💰 SAVE" if savings_hr > 0 else ("↑ Upsize" if savings_hr < 0 else "≈ Same")

            print(f"     {prov:<6} Current: {cur_type:<22} ${cur_price:.4f}/hr  "
                  f"→  Rec: {rec_type:<22} ${rec_price:.4f}/hr  "
                  f"({rec_vcpus}v/{rec_mem:.0f}GB)  {tag} ${abs(savings_month):,.0f}/mo per cluster")

            cluster_record[f"{prov.lower()}_current_type"]   = cur_type
            cluster_record[f"{prov.lower()}_current_price"]  = round(cur_price, 4)
            cluster_record[f"{prov.lower()}_rec_type"]       = rec_type
            cluster_record[f"{prov.lower()}_rec_vcpus"]      = rec_vcpus
            cluster_record[f"{prov.lower()}_rec_mem_gb"]     = round(rec_mem, 1)
            cluster_record[f"{prov.lower()}_rec_price"]      = round(rec_price, 4)
            cluster_record[f"{prov.lower()}_savings_hr"]     = round(savings_hr, 4)
            cluster_record[f"{prov.lower()}_savings_month"]  = round(savings_month, 2)

        cluster_record["total_current_hr"]  = round(total_current_hr, 4)
        cluster_record["total_rec_hr"]      = round(total_recommend_hr, 4)
        cluster_record["total_savings_hr"]  = round(total_current_hr - total_recommend_hr, 4)
        cluster_record["total_savings_month"] = round(
            (total_current_hr - total_recommend_hr) * HOURS_PER_MONTH, 2)

        records.append(cluster_record)

    # ── 6. Aggregate report ───────────────────────────────────────────
    df_report = pd.DataFrame(records)

    sep("STEP 3 — COST REPORT SUMMARY", ch="-")

    # ── Table 1: Cluster workload profile ─────────────────────────────
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│             Cluster Workload Profile & Forecast                  │")
    print("└─────────────────────────────────────────────────────────────────┘")
    cols1 = ["cluster", "n_vms", "avg_cpu_pct", "avg_mem_pct",
             "forecast_peak_cpu", "forecast_peak_mem",
             "need_vcpus", "need_mem_gb", "workload_family",
             "ens_lstm", "lstm_quality", "over_provisioned"]
    avail1 = [c for c in cols1 if c in df_report.columns]
    with pd.option_context("display.max_columns", 20, "display.width", 160,
                           "display.float_format", "{:.2f}".format):
        print(df_report[avail1].to_string(index=False))

    # ── Table 2: Per-provider instance recommendation ─────────────────
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│          Per-Provider Instance Recommendations                   │")
    print("└─────────────────────────────────────────────────────────────────┘")
    for prov in providers:
        p = prov.lower()
        cols_p = ["cluster", "n_vms",
                  f"{p}_current_type", f"{p}_current_price",
                  f"{p}_rec_type", f"{p}_rec_vcpus", f"{p}_rec_mem_gb",
                  f"{p}_rec_price", f"{p}_savings_month"]
        avail_p = [c for c in cols_p if c in df_report.columns]
        if len(avail_p) < 3:
            continue
        print(f"\n  Provider: {prov}")
        with pd.option_context("display.max_columns", 15, "display.width", 160,
                               "display.float_format", "{:.4f}".format):
            print(df_report[avail_p].to_string(index=False))

    # ── Table 3: Overall savings summary ─────────────────────────────
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│                    Overall Savings Summary                       │")
    print("└─────────────────────────────────────────────────────────────────┘")
    saving_cols = ["cluster", "n_vms", "total_current_hr", "total_rec_hr",
                   "total_savings_hr", "total_savings_month", "over_provisioned"]
    avail_s = [c for c in saving_cols if c in df_report.columns]
    with pd.option_context("display.float_format", "{:.4f}".format,
                           "display.width", 120):
        print(df_report[avail_s].to_string(index=False))

    # Grand total
    total_cur  = df_report["total_current_hr"].sum()   if "total_current_hr"  in df_report else 0
    total_rec  = df_report["total_rec_hr"].sum()       if "total_rec_hr"      in df_report else 0
    total_save = df_report["total_savings_month"].sum() if "total_savings_month" in df_report else 0
    over_count = df_report["over_provisioned"].sum()   if "over_provisioned"  in df_report else 0

    print(f"""
  ┌─────────────────────────────────────────────────────┐
  │  GRAND TOTAL (all clusters, all providers)           │
  │                                                      │
  │  Current cost/hr   :  ${total_cur:>10.2f}               │
  │  Recommended /hr   :  ${total_rec:>10.2f}               │
  │  Monthly savings   :  ${total_save:>10,.2f}             │
  │  Over-prov clusters:  {int(over_count):>2} / {len(df_report)}                    │
  └─────────────────────────────────────────────────────┘""")

    # ── Save outputs ──────────────────────────────────────────────────
    report_path = os.path.join(MODEL_DIR, "cost_report.csv")
    df_report.to_csv(report_path, index=False)
    print(f"\n  Cost report saved → {report_path}")

    # Structured dict for downstream demo/API
    recommendations = {}
    for _, row in df_report.iterrows():
        c = int(row["cluster"])
        recommendations[c] = {
            "workload_family"   : row.get("workload_family"),
            "need_vcpus"        : int(row.get("need_vcpus", 2)),
            "need_mem_gb"       : float(row.get("need_mem_gb", 8)),
            "forecast_peak_cpu" : float(row.get("forecast_peak_cpu", 50)),
            "forecast_peak_mem" : float(row.get("forecast_peak_mem", 50)),
            "over_provisioned"  : bool(row.get("over_provisioned", False)),
            "lstm_quality"      : row.get("lstm_quality", "N/A"),
            "ensemble"          : {
                "lstm"   : float(row.get("ens_lstm", 0.5)),
                "prophet": float(row.get("ens_prophet", 0.5)),
            },
            "providers"         : {
                prov.lower(): {
                    "current_type" : row.get(f"{prov.lower()}_current_type"),
                    "current_price": row.get(f"{prov.lower()}_current_price"),
                    "rec_type"     : row.get(f"{prov.lower()}_rec_type"),
                    "rec_price"    : row.get(f"{prov.lower()}_rec_price"),
                    "rec_vcpus"    : row.get(f"{prov.lower()}_rec_vcpus"),
                    "rec_mem_gb"   : row.get(f"{prov.lower()}_rec_mem_gb"),
                    "savings_month": row.get(f"{prov.lower()}_savings_month"),
                }
                for prov in providers
            },
        }

    rec_path = os.path.join(MODEL_DIR, "instance_recommendation.pkl")
    joblib.dump(recommendations, rec_path)
    print(f"  Recommendations  → {rec_path}")

    sep("STAGE 3 COMPLETE", ch="=")
    print(f"""
  All artefacts written to: {MODEL_DIR}
    cost_report.csv              ← per-cluster cost breakdown
    instance_recommendation.pkl  ← structured dict (for demo/API)

  NEXT: Run the CloudFit demo to visualise forecasts + recommendations.
""")


if __name__ == "__main__":
    main()
