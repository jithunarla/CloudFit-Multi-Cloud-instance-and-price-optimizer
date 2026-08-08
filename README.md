# CloudFit – Cloud Instance Prediction & Cost Estimation

Predict the right cloud instance and estimate costs using workload clustering across **AWS**, **Azure**, and **GCP**.

## Project Structure

```
project/
├── data/                                        # All datasets
│   ├── AWS/
│   │   ├── Amazon EC2 Instance Comparison.csv   # 1,214 instance specs + pricing
│   │   ├── index.json                           # Detailed AWS pricing (406 MB)
│   │   ├── price/
│   │   │   └── index.csv                        # AWS pricing index (267 MB)
│   │   └── trace/
│   │       ├── system_performance_metrics.csv   # Original metrics
│   │       └── aws_workload_traces.csv          # ← generated (864K rows, 6 profiles)
│   │
│   ├── Azure/
│   │   ├── price/
│   │   │   ├── azure_vm_pricing_clean.csv       # Original pricing
│   │   │   ├── azure_full_pricing.csv           # ← generated (on-demand, 31 regions)
│   │   │   ├── azure_spot_pricing.csv           # ← generated (spot, 31 regions)
│   │   │   └── azure_combined_pricing.csv       # ← generated (merged, 39K rows)
│   │   └── trace/
│   │       └── AzurePublicDataset-master/       # Azure Public Dataset V2 traces
│   │
│   ├── Google/
│   │   ├── price/
│   │   │   └── gcp_vm_pricing_clean.csv         # GCP pricing (367 instances)
│   │   └── trace/
│   │       └── borg_traces_data.csv             # Google Borg traces (313 MB)
│   │
│   ├── Cloud-Product-Mapping-main/              # Reference docs
│   ├── cross_cloud_mapping.csv                  # ← generated (1,112 AWS↔Azure↔GCP maps)
│   └── unified_pricing.csv                      # ← generated (39K+ rows, 3 providers)
│
├── scripts/                                     # Data preparation
│   ├── generate_aws_traces.py                   # Generate 6-profile AWS workload traces
│   ├── build_cross_cloud_mapping.py             # Map equivalent instances across clouds
│   ├── fetch_azure_spot_pricing.py              # Fetch Azure pricing (31 regions via API)
│   └── build_unified_pricing.py                 # Merge all pricing into one CSV
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Step 1: Generate AWS workload traces (6 profiles, 3,000 VMs)
python scripts/generate_aws_traces.py

# Step 2: Build cross-cloud instance mapping
python scripts/build_cross_cloud_mapping.py

# Step 3: Fetch Azure pricing (31 regions, on-demand + spot)
python scripts/fetch_azure_spot_pricing.py

# Step 4: Build unified pricing table
python scripts/build_unified_pricing.py
```

## Data Summary

| Provider | Instances | Traces | Pricing |
|----------|-----------|--------|---------|
| **AWS**  | 1,214 EC2 types | 864K rows, 6 workload profiles (web, DB, batch, micro, ML, dev) | On-demand + spot |
| **Azure**| 1,778 VM types | Azure Public Dataset V2 (2.6M VMs, 30 days) | On-demand + spot (31 regions) |
| **GCP**  | 367 machine types | Google Borg traces (313 MB) | On-demand + estimated spot |

## Clustering Approach

Workloads are clustered on **CPU %** and **memory %** — the two features available across all trace datasets. After clustering:

1. Compute average vCPU & memory per cluster
2. Match to closest instance via `cross_cloud_mapping.csv`
3. Look up pricing in `unified_pricing.csv`
4. Compare costs across AWS, Azure, and GCP (on-demand vs spot, by region)
