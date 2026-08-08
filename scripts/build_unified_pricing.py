"""
Build Unified Pricing CSV
Merges on-demand + spot pricing from all 3 providers into one ML-ready file.

Requires:
  - AWS: data/AWS/Amazon EC2 Instance Comparison.csv (already exists)
  - Azure: data/Azure/price/azure_combined_pricing.csv (from fetch_azure_spot_pricing.py)
           OR data/Azure/price/azure_vm_pricing_clean.csv (fallback)
  - GCP: data/Google/price/gcp_vm_pricing_clean.csv (already exists)

Output: data/unified_pricing.csv
"""

import pandas as pd
import numpy as np
import re
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def load_aws():
    """Load AWS pricing with on-demand and spot."""
    path = os.path.join(DATA_DIR, "AWS", "Amazon EC2 Instance Comparison.csv")
    df = pd.read_csv(path)

    def extract_num(val, pattern=r"([\d.]+)"):
        if pd.isna(val):
            return None
        m = re.search(pattern, str(val))
        return float(m.group(1)) if m else None

    result = pd.DataFrame({
        "provider": "AWS",
        "instance_type": df["API Name"],
        "vcpus": df["vCPUs"].apply(lambda x: extract_num(x, r"(\d+)")),
        "memory_gb": df["Instance Memory"].apply(lambda x: extract_num(x)),
        "on_demand_price": df["On Demand"].apply(lambda x: extract_num(x, r"\$([\d.]+)")),
        "spot_price": df["Linux Spot Minimum cost"].apply(lambda x: extract_num(x, r"\$([\d.]+)")),
        "region": "us-east-1",
    })

    # Determine family
    def categorize(family):
        if pd.isna(family):
            return "other"
        f = str(family).lower()
        if "compute" in f: return "compute_optimized"
        elif "memory" in f: return "memory_optimized"
        elif "storage" in f: return "storage_optimized"
        elif "general" in f: return "general_purpose"
        elif "gpu" in f or "machine learning" in f: return "accelerated_computing"
        return "other"

    result["family"] = df["Compute Family"].apply(categorize)
    return result.dropna(subset=["vcpus", "memory_gb", "on_demand_price"])


def load_azure():
    """Load Azure pricing — prefer API-fetched data, fallback to existing CSV."""
    # Try API-fetched combined pricing first
    combined_path = os.path.join(DATA_DIR, "Azure", "price", "azure_combined_pricing.csv")
    clean_path = os.path.join(DATA_DIR, "Azure", "price", "azure_vm_pricing_clean.csv")

    if os.path.exists(combined_path):
        print("  Using API-fetched Azure pricing")
        df = pd.read_csv(combined_path)

        # Extract vCPUs from instance name
        def get_vcpus(name):
            m = re.search(r'Standard_[A-Z]+(\d+)', str(name))
            return int(m.group(1)) if m else None

        def get_mem(name, vcpus):
            if vcpus is None:
                return None
            f = re.search(r'Standard_([A-Z])', str(name))
            if f:
                ratio = {'D': 4, 'E': 8, 'F': 2, 'M': 16, 'B': 4, 'L': 8, 'N': 4, 'H': 8, 'A': 2}.get(f.group(1), 4)
                return vcpus * ratio
            return vcpus * 4

        df["vcpus"] = df["instance_type"].apply(get_vcpus)
        df["memory_gb"] = df.apply(lambda r: get_mem(r["instance_type"], r["vcpus"]), axis=1)

        # Family categorization
        def categorize_azure(name):
            name = str(name)
            if re.search(r'Standard_F', name): return "compute_optimized"
            elif re.search(r'Standard_E', name): return "memory_optimized"
            elif re.search(r'Standard_M', name): return "memory_optimized"
            elif re.search(r'Standard_L', name): return "storage_optimized"
            elif re.search(r'Standard_N', name): return "accelerated_computing"
            return "general_purpose"

        df["family"] = df["instance_type"].apply(categorize_azure)
        df["provider"] = "Azure"

        result = df[["provider", "instance_type", "vcpus", "memory_gb", "on_demand_price", "spot_price", "region", "family"]]
        return result.dropna(subset=["vcpus", "memory_gb", "on_demand_price"])

    else:
        print("  ⚠ API-fetched pricing not found, using existing azure_vm_pricing_clean.csv")
        df = pd.read_csv(clean_path)

        def get_vcpus(name):
            m = re.search(r'Standard_[A-Z]+(\d+)', str(name))
            return int(m.group(1)) if m else None

        def get_mem(name, vcpus):
            if vcpus is None: return None
            f = re.search(r'Standard_([A-Z])', str(name))
            if f:
                ratio = {'D': 4, 'E': 8, 'F': 2, 'M': 16, 'B': 4, 'L': 8, 'N': 4, 'H': 8, 'A': 2}.get(f.group(1), 4)
                return vcpus * ratio
            return vcpus * 4

        def categorize_azure(name):
            name = str(name)
            if re.search(r'Standard_F', name): return "compute_optimized"
            elif re.search(r'Standard_E', name): return "memory_optimized"
            elif re.search(r'Standard_M', name): return "memory_optimized"
            elif re.search(r'Standard_L', name): return "storage_optimized"
            elif re.search(r'Standard_N', name): return "accelerated_computing"
            return "general_purpose"

        df["vcpus"] = df["instance_type"].apply(get_vcpus)
        df["memory_gb"] = df.apply(lambda r: get_mem(r["instance_type"], r["vcpus"]), axis=1)
        df["family"] = df["instance_type"].apply(categorize_azure)

        result = pd.DataFrame({
            "provider": "Azure",
            "instance_type": df["instance_type"],
            "vcpus": df["vcpus"],
            "memory_gb": df["memory_gb"],
            "on_demand_price": df["price_per_hour"],
            "spot_price": None,
            "region": df["region"],
            "family": df["family"],
        })
        result = result.dropna(subset=["vcpus", "memory_gb", "on_demand_price"])
        result = result.sort_values("on_demand_price").drop_duplicates(subset=["instance_type"], keep="first")
        return result


def load_gcp():
    """Load GCP pricing with estimated spot pricing (70% discount)."""
    path = os.path.join(DATA_DIR, "Google", "price", "gcp_vm_pricing_clean.csv")
    df = pd.read_csv(path)

    def categorize_gcp(name):
        name = str(name).lower()
        if name.startswith(("c2", "c3", "c4", "h3")): return "compute_optimized"
        elif name.startswith(("m1", "m2", "m3")): return "memory_optimized"
        return "general_purpose"

    result = pd.DataFrame({
        "provider": "GCP",
        "instance_type": df["instance_type"],
        "vcpus": df["vCPUs"],
        "memory_gb": df["memory_GB"],
        "on_demand_price": df["price_per_hour"],
        "spot_price": df["price_per_hour"] * 0.30,  # ~70% discount (Google documented)
        "region": "us-central1",
        "family": df["instance_type"].apply(categorize_gcp),
    })
    return result.dropna(subset=["vcpus", "memory_gb", "on_demand_price"])


def main():
    print("=" * 60)
    print("Building Unified Pricing CSV")
    print("=" * 60)

    print("\n[1/4] Loading AWS pricing...")
    aws = load_aws()
    print(f"  {len(aws)} instances")

    print("[2/4] Loading Azure pricing...")
    azure = load_azure()
    print(f"  {len(azure)} instances")

    print("[3/4] Loading GCP pricing...")
    gcp = load_gcp()
    print(f"  {len(gcp)} instances")

    print("[4/4] Merging...")
    unified = pd.concat([aws, azure, gcp], ignore_index=True)

    # Add savings percentage where spot is available
    unified["spot_savings_pct"] = np.where(
        unified["spot_price"].notna() & (unified["on_demand_price"] > 0),
        ((unified["on_demand_price"] - unified["spot_price"]) / unified["on_demand_price"] * 100).round(1),
        None
    )

    # Sort
    unified = unified.sort_values(["provider", "family", "vcpus", "memory_gb"])

    out_path = os.path.join(DATA_DIR, "unified_pricing.csv")
    unified.to_csv(out_path, index=False)

    print(f"\n✓ Saved {len(unified)} instances to {out_path}")

    # Summary stats
    print("\n--- Summary ---")
    summary = unified.groupby("provider").agg(
        count=("instance_type", "count"),
        avg_price=("on_demand_price", "mean"),
        has_spot=("spot_price", lambda x: x.notna().sum()),
    ).round(3)
    print(summary.to_string())

    print("\n--- Family Distribution ---")
    print(unified.groupby(["provider", "family"]).size().unstack(fill_value=0).to_string())

    print("\n--- Sample (general_purpose, 4 vCPU) ---")
    sample = unified[(unified["vcpus"] == 4) & (unified["family"] == "general_purpose")]
    if not sample.empty:
        print(sample[["provider", "instance_type", "vcpus", "memory_gb", "on_demand_price", "spot_price"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
