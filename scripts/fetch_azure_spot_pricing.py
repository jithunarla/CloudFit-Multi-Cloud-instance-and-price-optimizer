"""
Fetch Azure VM Pricing (On-Demand + Spot) from Azure Retail Prices API.
API: https://prices.azure.com/api/retail/prices
No authentication required. Handles pagination automatically.

MODE:
  - Set REGIONS = None   → fetch ALL regions (large dataset, ~60+ regions)
  - Set REGIONS = [...]  → fetch only listed regions

Output: data/Azure/price/azure_full_pricing.csv
        data/Azure/price/azure_spot_pricing.csv
        data/Azure/price/azure_combined_pricing.csv
"""

import requests
import pandas as pd
import os
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

# === CONFIGURATION ===
# Set to None to fetch ALL regions, or specify a list of regions you want:
REGIONS = [
    "eastus", "eastus2", "westus", "westus2", "westus3",
    "centralus", "northcentralus", "southcentralus",
    "westeurope", "northeurope", "uksouth", "ukwest",
    "southeastasia", "eastasia", "japaneast", "japanwest",
    "australiaeast", "australiasoutheast",
    "centralindia", "southindia", "westindia",
    "brazilsouth", "canadacentral", "canadaeast",
    "koreacentral", "koreasouth",
    "francecentral", "germanywestcentral",
    "norwayeast", "swedencentral", "switzerlandnorth",
]

BASE_URL = "https://prices.azure.com/api/retail/prices"
API_VERSION = "2023-01-01-preview"


def build_filter(region=None):
    """Build the OData filter string."""
    parts = ["serviceName eq 'Virtual Machines'", "priceType eq 'Consumption'"]
    if region:
        parts.append(f"armRegionName eq '{region}'")
    return " and ".join(parts)


def fetch_prices_for_region(region=None):
    """Fetch all VM prices for a single region (or all regions if None)."""
    items = []
    filter_str = build_filter(region)
    url = f"{BASE_URL}?api-version={API_VERSION}&$filter={filter_str}"
    page = 1

    region_label = region if region else "ALL REGIONS"
    print(f"  Fetching: {region_label}", end="", flush=True)

    while url:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.RequestException as e:
            print(f" [retry]", end="", flush=True)
            time.sleep(3)
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                data = resp.json()
            except:
                print(f" [FAILED at page {page}]")
                break

        batch = data.get("Items", [])
        items.extend(batch)

        url = data.get("NextPageLink")
        page += 1
        time.sleep(0.2)

    print(f" → {len(items)} items")
    return items


def fetch_all_prices():
    """Fetch prices for all configured regions."""
    all_items = []

    if REGIONS is None:
        # Fetch everything in one go (no region filter)
        all_items = fetch_prices_for_region(None)
    else:
        print(f"Fetching pricing for {len(REGIONS)} regions...")
        for i, region in enumerate(REGIONS, 1):
            print(f"  [{i}/{len(REGIONS)}]", end="")
            items = fetch_prices_for_region(region)
            all_items.extend(items)

    return all_items


def process_prices(items):
    """Process raw API items into clean on-demand and spot pricing DataFrames."""
    records = []

    for item in items:
        # Skip reserved/savings plan pricing
        if item.get("type") == "Reservation" or "Savings Plan" in item.get("skuName", ""):
            continue

        # Skip Windows (keep Linux only for consistency)
        product_name = item.get("productName", "")
        if "Windows" in product_name:
            continue

        # Determine if this is Spot pricing
        meter_name = item.get("meterName", "")
        sku_name = item.get("skuName", "")
        is_spot = "Spot" in meter_name or "Spot" in sku_name
        is_low_priority = "Low Priority" in meter_name

        # Extract instance type from the armSkuName field
        arm_sku = item.get("armSkuName", "")
        if not arm_sku:
            continue

        records.append({
            "provider": "Azure",
            "region": item.get("armRegionName", "unknown"),
            "instance_type": arm_sku,
            "sku_name": sku_name,
            "meter_name": meter_name,
            "price_per_hour": item.get("retailPrice", 0),
            "unit_of_measure": item.get("unitOfMeasure", ""),
            "is_spot": is_spot,
            "is_low_priority": is_low_priority,
            "currency": item.get("currencyCode", "USD"),
        })

    df = pd.DataFrame(records)

    # Filter for hourly pricing only
    df = df[df["unit_of_measure"].str.contains("Hour", case=False, na=False)]

    # Remove $0 prices (preview/custom-agreement instances)
    df = df[df["price_per_hour"] > 0]

    # Separate on-demand and spot
    on_demand = df[~df["is_spot"] & ~df["is_low_priority"]].copy()
    spot = df[df["is_spot"]].copy()

    # Deduplicate: keep cheapest price per (instance_type, region) pair
    on_demand = on_demand.sort_values("price_per_hour").drop_duplicates(
        subset=["instance_type", "region"], keep="first"
    )
    spot = spot.sort_values("price_per_hour").drop_duplicates(
        subset=["instance_type", "region"], keep="first"
    )

    return on_demand, spot


def main():
    print("=" * 60)
    print("Azure VM Pricing Fetcher (Multi-Region)")
    print("=" * 60)
    print()

    items = fetch_all_prices()
    print(f"\nTotal raw items fetched: {len(items)}")

    if not items:
        print("✗ No items fetched. Check your internet connection.")
        return

    on_demand, spot = process_prices(items)

    print(f"\nProcessed:")
    print(f"  On-demand entries: {len(on_demand)}")
    print(f"  Spot entries:      {len(spot)}")
    print(f"  Unique regions:    {on_demand['region'].nunique()}")
    print(f"  Unique instances:  {on_demand['instance_type'].nunique()}")

    # Save files
    out_dir = os.path.join(DATA_DIR, "Azure", "price")
    os.makedirs(out_dir, exist_ok=True)

    # Full on-demand pricing (all regions)
    full_path = os.path.join(out_dir, "azure_full_pricing.csv")
    on_demand[["provider", "region", "instance_type", "price_per_hour", "is_spot"]].to_csv(full_path, index=False)
    print(f"\n✓ On-demand pricing → {full_path}")

    # Spot pricing (all regions)
    spot_path = os.path.join(out_dir, "azure_spot_pricing.csv")
    spot[["provider", "region", "instance_type", "price_per_hour", "is_spot"]].to_csv(spot_path, index=False)
    print(f"✓ Spot pricing     → {spot_path}")

    # Combined: on-demand + spot merged per (instance_type, region)
    combined = on_demand[["instance_type", "region", "price_per_hour"]].rename(
        columns={"price_per_hour": "on_demand_price"}
    )
    spot_prices = spot[["instance_type", "region", "price_per_hour"]].rename(
        columns={"price_per_hour": "spot_price"}
    )
    merged = combined.merge(spot_prices, on=["instance_type", "region"], how="left")
    merged["provider"] = "Azure"

    merged_path = os.path.join(out_dir, "azure_combined_pricing.csv")
    merged.to_csv(merged_path, index=False)
    print(f"✓ Combined pricing → {merged_path}")

    # Regional summary
    print("\n--- Instances per Region (top 10) ---")
    region_counts = on_demand.groupby("region")["instance_type"].nunique().sort_values(ascending=False)
    print(region_counts.head(10).to_string())

    # Sample
    print("\n--- Sample (eastus, first 5) ---")
    sample = merged[merged["region"] == "eastus"].sort_values("on_demand_price").head(5)
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
