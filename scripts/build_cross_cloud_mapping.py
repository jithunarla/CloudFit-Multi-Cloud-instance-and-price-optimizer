"""
Build Cross-Cloud Instance Mapping
Maps equivalent instances across AWS, Azure, and GCP by (vCPUs, memory_GB) similarity.
Output: data/cross_cloud_mapping.csv
"""

import pandas as pd
import numpy as np
import re
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def parse_aws_instances():
    """Parse AWS EC2 Instance Comparison CSV."""
    path = os.path.join(DATA_DIR, "AWS", "Amazon EC2 Instance Comparison.csv")
    df = pd.read_csv(path)

    # Extract vCPUs (e.g., "8 vCPUs" -> 8)
    df["vcpus"] = df["vCPUs"].apply(
        lambda x: int(re.search(r"(\d+)", str(x)).group(1)) if pd.notna(x) and re.search(r"(\d+)", str(x)) else None
    )

    # Extract memory (e.g., "16 GiB" -> 16.0)
    df["memory_gb"] = df["Instance Memory"].apply(
        lambda x: float(re.search(r"([\d.]+)", str(x)).group(1)) if pd.notna(x) and re.search(r"([\d.]+)", str(x)) else None
    )

    # Extract on-demand price (e.g., "$0.384 hourly" -> 0.384)
    df["on_demand_price"] = df["On Demand"].apply(
        lambda x: float(re.search(r"\$([\d.]+)", str(x)).group(1)) if pd.notna(x) and re.search(r"\$([\d.]+)", str(x)) else None
    )

    # Extract spot price
    df["spot_price"] = df["Linux Spot Minimum cost"].apply(
        lambda x: float(re.search(r"\$([\d.]+)", str(x)).group(1)) if pd.notna(x) and re.search(r"\$([\d.]+)", str(x)) else None
    )

    # Determine family category from Compute Family column
    def categorize_family(family):
        if pd.isna(family):
            return "other"
        family = str(family).lower()
        if "compute" in family:
            return "compute_optimized"
        elif "memory" in family:
            return "memory_optimized"
        elif "storage" in family:
            return "storage_optimized"
        elif "general" in family:
            return "general_purpose"
        elif "gpu" in family or "machine learning" in family:
            return "accelerated_computing"
        else:
            return "other"

    df["family"] = df["Compute Family"].apply(categorize_family)

    result = df[["API Name", "vcpus", "memory_gb", "on_demand_price", "spot_price", "family"]].dropna(subset=["vcpus", "memory_gb"])
    result = result.rename(columns={"API Name": "instance_type"})
    result["provider"] = "AWS"
    return result


def parse_gcp_instances():
    """Parse GCP VM pricing CSV."""
    path = os.path.join(DATA_DIR, "Google", "price", "gcp_vm_pricing_clean.csv")
    df = pd.read_csv(path)

    df = df.rename(columns={
        "vCPUs": "vcpus",
        "memory_GB": "memory_gb",
        "price_per_hour": "on_demand_price",
    })

    # Determine family from instance name
    def categorize_gcp(name):
        name = str(name).lower()
        if name.startswith(("c2", "c3", "c4", "h3")):
            return "compute_optimized"
        elif name.startswith(("m1", "m2", "m3")):
            return "memory_optimized"
        elif name.startswith(("n1", "n2", "n4", "e2", "t2")):
            return "general_purpose"
        else:
            return "general_purpose"

    df["family"] = df["instance_type"].apply(categorize_gcp)
    df["spot_price"] = df["on_demand_price"] * 0.30  # GCP avg ~70% discount
    df["provider"] = "GCP"

    return df[["instance_type", "vcpus", "memory_gb", "on_demand_price", "spot_price", "family", "provider"]]


def parse_azure_instances():
    """Parse Azure VM pricing CSV and extract vCPU/memory from instance names."""
    path = os.path.join(DATA_DIR, "Azure", "price", "azure_vm_pricing_clean.csv")
    df = pd.read_csv(path)

    # Azure instance names encode specs: Standard_D4s_v5 = 4 vCPUs, ~16GB
    # We'll use known Azure naming conventions to extract vCPUs
    azure_vcpu_map = {}
    azure_mem_map = {}

    # Common Azure patterns: number after D/E/F/M/B/L/N = vCPU count
    def extract_azure_specs(instance_type):
        name = str(instance_type)
        # Try to find the number in the instance name
        # Pattern: Standard_<Family><vCPUs>[options]_v<version>
        match = re.search(r'Standard_[A-Z]+(\d+)', name)
        if match:
            vcpus = int(match.group(1))
        else:
            return None, None

        # Estimate memory from family prefix
        # D-series: ~4 GB/vCPU, E-series: ~8 GB/vCPU, F-series: ~2 GB/vCPU
        # M-series: ~16+ GB/vCPU, B-series: ~4 GB/vCPU, L-series: ~8 GB/vCPU
        family_char = re.search(r'Standard_([A-Z])', name)
        if family_char:
            f = family_char.group(1)
            mem_ratio = {
                'D': 4, 'E': 8, 'F': 2, 'M': 16, 'B': 4,
                'L': 8, 'N': 4, 'H': 8, 'A': 2
            }.get(f, 4)
            memory_gb = vcpus * mem_ratio
        else:
            memory_gb = vcpus * 4

        return vcpus, memory_gb

    specs = df["instance_type"].apply(extract_azure_specs)
    df["vcpus"] = specs.apply(lambda x: x[0])
    df["memory_gb"] = specs.apply(lambda x: x[1])

    # Determine family
    def categorize_azure(name):
        name = str(name)
        if re.search(r'Standard_F', name):
            return "compute_optimized"
        elif re.search(r'Standard_E', name):
            return "memory_optimized"
        elif re.search(r'Standard_M', name):
            return "memory_optimized"
        elif re.search(r'Standard_[DBA]', name):
            return "general_purpose"
        elif re.search(r'Standard_L', name):
            return "storage_optimized"
        elif re.search(r'Standard_N', name):
            return "accelerated_computing"
        elif re.search(r'Standard_H', name):
            return "compute_optimized"
        else:
            return "general_purpose"

    df["family"] = df["instance_type"].apply(categorize_azure)
    df["on_demand_price"] = df["price_per_hour"]
    df["spot_price"] = None
    df["provider"] = "Azure"

    result = df[["instance_type", "vcpus", "memory_gb", "on_demand_price", "spot_price", "family", "provider"]].dropna(subset=["vcpus", "memory_gb"])
    # Deduplicate by instance_type (take first/cheapest)
    result = result.sort_values("on_demand_price").drop_duplicates(subset=["instance_type"], keep="first")
    return result


def build_mapping(aws_df, azure_df, gcp_df):
    """Build cross-cloud mapping by matching on (vCPUs, memory_GB) within same family."""
    mappings = []

    # For each AWS instance, find closest Azure and GCP match
    for _, aws_row in aws_df.iterrows():
        aws_vcpus = aws_row["vcpus"]
        aws_mem = aws_row["memory_gb"]
        aws_family = aws_row["family"]

        if aws_family in ("other", "accelerated_computing"):
            continue

        # Find Azure match: same family, closest by vCPU+memory
        azure_same_fam = azure_df[azure_df["family"] == aws_family]
        if azure_same_fam.empty:
            azure_same_fam = azure_df  # fallback to all

        azure_dist = np.sqrt(
            ((azure_same_fam["vcpus"] - aws_vcpus) / max(aws_vcpus, 1)) ** 2 +
            ((azure_same_fam["memory_gb"] - aws_mem) / max(aws_mem, 1)) ** 2
        )
        azure_idx = azure_dist.idxmin()
        azure_match = azure_same_fam.loc[azure_idx]

        # Find GCP match: same family, closest by vCPU+memory
        gcp_same_fam = gcp_df[gcp_df["family"] == aws_family]
        if gcp_same_fam.empty:
            gcp_same_fam = gcp_df  # fallback to all

        gcp_dist = np.sqrt(
            ((gcp_same_fam["vcpus"] - aws_vcpus) / max(aws_vcpus, 1)) ** 2 +
            ((gcp_same_fam["memory_gb"] - aws_mem) / max(aws_mem, 1)) ** 2
        )
        gcp_idx = gcp_dist.idxmin()
        gcp_match = gcp_same_fam.loc[gcp_idx]

        mappings.append({
            "aws_instance": aws_row["instance_type"],
            "aws_vcpus": int(aws_vcpus),
            "aws_mem_gb": aws_mem,
            "aws_price": aws_row["on_demand_price"],
            "aws_spot_price": aws_row["spot_price"],
            "azure_instance": azure_match["instance_type"],
            "azure_vcpus": int(azure_match["vcpus"]),
            "azure_mem_gb": azure_match["memory_gb"],
            "azure_price": azure_match["on_demand_price"],
            "gcp_instance": gcp_match["instance_type"],
            "gcp_vcpus": int(gcp_match["vcpus"]),
            "gcp_mem_gb": gcp_match["memory_gb"],
            "gcp_price": gcp_match["on_demand_price"],
            "gcp_spot_price": gcp_match["spot_price"],
            "family_category": aws_family,
        })

    return pd.DataFrame(mappings)


def main():
    print("=" * 60)
    print("Building Cross-Cloud Instance Mapping")
    print("=" * 60)

    print("\n[1/4] Parsing AWS instances...")
    aws_df = parse_aws_instances()
    print(f"  Found {len(aws_df)} AWS instances")

    print("[2/4] Parsing GCP instances...")
    gcp_df = parse_gcp_instances()
    print(f"  Found {len(gcp_df)} GCP instances")

    print("[3/4] Parsing Azure instances...")
    azure_df = parse_azure_instances()
    print(f"  Found {len(azure_df)} Azure instances")

    print("[4/4] Building cross-cloud mapping...")
    mapping_df = build_mapping(aws_df, azure_df, gcp_df)

    out_path = os.path.join(DATA_DIR, "cross_cloud_mapping.csv")
    mapping_df.to_csv(out_path, index=False)
    print(f"\n✓ Saved {len(mapping_df)} mappings to {out_path}")

    # Print sample
    print("\n--- Sample Mappings ---")
    sample = mapping_df[mapping_df["aws_instance"].isin([
        "m5.xlarge", "m5.2xlarge", "c5.xlarge", "c5.2xlarge", "r5.xlarge"
    ])]
    if not sample.empty:
        for _, row in sample.iterrows():
            print(f"  {row['aws_instance']:15s} ({row['aws_vcpus']} vCPU, {row['aws_mem_gb']:.0f} GB, ${row['aws_price']:.3f}/hr)")
            print(f"    → Azure: {row['azure_instance']:25s} ({row['azure_vcpus']} vCPU, {row['azure_mem_gb']:.0f} GB, ${row['azure_price']:.3f}/hr)")
            print(f"    → GCP:   {row['gcp_instance']:25s} ({row['gcp_vcpus']} vCPU, {row['gcp_mem_gb']:.0f} GB, ${row['gcp_price']:.3f}/hr)")
            print()

    print(f"\nFamily distribution:")
    print(mapping_df["family_category"].value_counts().to_string())


if __name__ == "__main__":
    main()
