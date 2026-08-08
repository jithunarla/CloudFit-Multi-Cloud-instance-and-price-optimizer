"""
================================================================================
CloudFit — Stage 3.5: XGBoost Cost Regressor
================================================================================

PURPOSE:
    Replace the rule-based cost predictor with a learned model that predicts
    the OPTIMAL hourly cost for a workload given its resource profile.

APPROACH:
    1. Build a training dataset from the pricing catalogue:
       Each instance is a training example:
         X = [vcpus, memory_gb, family_encoded, provider_encoded]
         y = on_demand_price

    2. Train XGBoost to learn the pricing function:
         price = f(vcpus, memory_gb, family, provider)

    3. For each cluster, predict the cost of the OPTIMAL instance:
       a. Compute required vCPUs/memory from forecast peaks
       b. Predict cost using XGBoost
       c. Compare to current baseline cost → savings

    4. Also train a SAVINGS CLASSIFIER:
       Given workload features → predict whether the cluster is over-provisioned

OUTPUT:
    models/xgboost_cost_model.pkl       — XGBoost pricing regressor
    models/xgboost_savings_model.pkl    — XGBoost savings classifier
    models/xgboost_cost_metrics.csv     — model performance metrics
    models/xgboost_cost_report.csv      — per-cluster cost predictions
"""

import os
import warnings
import joblib

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
)

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR    = os.path.join(PROJECT_DIR, "data")
MODEL_DIR   = os.path.join(PROJECT_DIR, "models")

# ── Constants ─────────────────────────────────────────────────────────
HEADROOM           = 1.20
OVER_PROV_THRESHOLD = 0.40
HOURS_PER_MONTH    = 730
REFERENCE_RAM_GB   = 16.0

BASELINE_INSTANCES = {
    "AWS"  : {"type": "m5.xlarge",       "vcpus": 4, "mem_gb": 16.0, "price": 0.1920},
    "AZURE": {"type": "Standard_D4s_v3", "vcpus": 4, "mem_gb": 16.0, "price": 0.1920},
    "GCP"  : {"type": "n2-standard-4",   "vcpus": 4, "mem_gb": 16.0, "price": 0.1906},
}

def sep(title="", width=72, ch="="):
    if title:
        side = (width - len(title) - 2) // 2
        print(f"\n{ch*side} {title} {ch*(width-side-len(title)-2)}")
    else:
        print(ch * width)

# ======================================================================
# STEP 1: Train XGBoost Pricing Regressor
# ======================================================================

def train_pricing_model(df_pricing: pd.DataFrame):
    """
    Train XGBoost to predict instance price from features.
    X = [vcpus, memory_gb, provider_enc, family_enc]
    y = on_demand_price
    """
    sep("STEP 1 — XGBoost Pricing Regressor")

    df = df_pricing.copy()
    df = df.dropna(subset=["vcpus", "memory_gb", "on_demand_price"])
    df = df[df["on_demand_price"] > 0]

    # Encode categoricals
    le_provider = LabelEncoder()
    le_family   = LabelEncoder()
    df["provider_enc"] = le_provider.fit_transform(df["provider"].str.upper())
    df["family_enc"]   = le_family.fit_transform(df["family"].fillna("general_purpose"))

    # Feature engineering
    df["mem_per_vcpu"]    = df["memory_gb"] / (df["vcpus"] + 1e-6)
    df["vcpu_x_mem"]      = df["vcpus"] * df["memory_gb"]
    df["log_price"]       = np.log1p(df["on_demand_price"])

    feature_cols = ["vcpus", "memory_gb", "provider_enc", "family_enc",
                    "mem_per_vcpu", "vcpu_x_mem"]

    X = df[feature_cols].values
    y = df["on_demand_price"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42)

    print(f"  Training samples : {len(X_train):,}")
    print(f"  Test samples     : {len(X_test):,}")
    print(f"  Features         : {feature_cols}")

    # XGBoost Regressor
    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=3,
        random_state=42,
        verbosity=0,
        tree_method="hist",
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Evaluate
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-6))) * 100

    print(f"\n  ── Pricing Model Results ─────────────────────────────")
    print(f"  MAE    : ${mae:.4f}/hr")
    print(f"  RMSE   : ${rmse:.4f}/hr")
    print(f"  R²     : {r2:.4f}")
    print(f"  MAPE   : {mape:.2f}%")

    # Cross-validation R²
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    print(f"  CV R²  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Feature importance
    print(f"\n  Feature Importances:")
    importances = model.feature_importances_
    for name, imp in sorted(zip(feature_cols, importances), key=lambda x: -x[1]):
        bar = "█" * int(imp * 50)
        print(f"    {name:18s}  {imp:.4f}  {bar}")

    # Save
    model_path = os.path.join(MODEL_DIR, "xgboost_cost_model.pkl")
    joblib.dump({
        "model"       : model,
        "le_provider" : le_provider,
        "le_family"   : le_family,
        "feature_cols": feature_cols,
    }, model_path)
    print(f"\n  Saved → {model_path}")

    metrics = {
        "model": "XGBoost_Pricing",
        "mae": mae, "rmse": rmse, "r2": r2, "mape": mape,
        "cv_r2_mean": cv_scores.mean(), "cv_r2_std": cv_scores.std(),
        "n_train": len(X_train), "n_test": len(X_test),
    }

    return model, le_provider, le_family, feature_cols, metrics

# ======================================================================
# STEP 2: Train Over-Provisioning Classifier
# ======================================================================

def train_overprov_classifier(df_pricing, df_profiles, df_labels):
    """
    Train XGBoost classifier: given workload features → is this VM over-provisioned?
    Creates synthetic labels: if avg_cpu < 40% AND avg_mem < 40% → over-provisioned.
    """
    sep("STEP 2 — XGBoost Over-Provisioning Classifier")

    # Build training data: for each cluster, create features
    df_p = df_profiles.copy()

    # Target: over-provisioned if both avg_cpu and avg_mem < threshold
    df_p["over_prov"] = ((df_p["avg_cpu"] / 100 < OVER_PROV_THRESHOLD) &
                          (df_p["avg_mem"] / 100 < OVER_PROV_THRESHOLD)).astype(int)

    # Feature engineering
    df_p["cpu_util_ratio"]   = df_p["avg_cpu"] / (df_p["max_cpu"] + 1e-6)
    df_p["mem_util_ratio"]   = df_p["avg_mem"] / (df_p["max_mem"] + 1e-6)
    df_p["cpu_volatility"]   = df_p["std_cpu"] / (df_p["avg_cpu"] + 1e-6)
    df_p["mem_volatility"]   = df_p["std_mem"] / (df_p["avg_mem"] + 1e-6)
    df_p["cpu_mem_ratio"]    = df_p["avg_cpu"] / (df_p["avg_mem"] + 1e-6)
    df_p["peak_headroom"]    = (df_p["max_cpu"] + df_p["max_mem"]) / 2.0

    # Augment with VM-level data to get more training samples
    traces_agg = (
        pd.read_csv(os.path.join(DATA_DIR, "combined_traces.csv"))
        .groupby(["provider", "vm_id"]).agg(
            avg_cpu=("cpu_usage_pct", "mean"),
            std_cpu=("cpu_usage_pct", "std"),
            max_cpu=("cpu_usage_pct", "max"),
            avg_mem=("memory_usage_pct", "mean"),
            std_mem=("memory_usage_pct", "std"),
            max_mem=("memory_usage_pct", "max"),
        ).reset_index()
    )
    # Only keep provider, vm_id, cluster from labels to avoid column collision
    vm_feat = df_labels[["provider", "vm_id", "cluster"]].merge(
        traces_agg, on=["provider", "vm_id"], how="inner"
    ).fillna(0)

    vm_feat["over_prov"] = ((vm_feat["avg_cpu"] / 100 < OVER_PROV_THRESHOLD) &
                             (vm_feat["avg_mem"] / 100 < OVER_PROV_THRESHOLD)).astype(int)
    vm_feat["cpu_util_ratio"] = vm_feat["avg_cpu"] / (vm_feat["max_cpu"] + 1e-6)
    vm_feat["mem_util_ratio"] = vm_feat["avg_mem"] / (vm_feat["max_mem"] + 1e-6)
    vm_feat["cpu_volatility"] = vm_feat["std_cpu"] / (vm_feat["avg_cpu"] + 1e-6)
    vm_feat["mem_volatility"] = vm_feat["std_mem"] / (vm_feat["avg_mem"] + 1e-6)
    vm_feat["cpu_mem_ratio"]  = vm_feat["avg_cpu"] / (vm_feat["avg_mem"] + 1e-6)
    vm_feat["peak_headroom"]  = (vm_feat["max_cpu"] + vm_feat["max_mem"]) / 2.0

    feat_cols = ["avg_cpu", "std_cpu", "max_cpu", "avg_mem", "std_mem", "max_mem",
                 "cpu_util_ratio", "mem_util_ratio", "cpu_volatility",
                 "mem_volatility", "cpu_mem_ratio", "peak_headroom"]

    X = vm_feat[feat_cols].fillna(0).values
    y = vm_feat["over_prov"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    print(f"  Training samples : {len(X_train):,}  "
          f"(over-prov={y_train.sum()}, normal={len(y_train)-y_train.sum()})")
    print(f"  Test samples     : {len(X_test):,}")

    clf = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=max(1, (len(y_train) - y_train.sum()) / (y_train.sum() + 1)),
        random_state=42,
        verbosity=0,
        eval_metric="logloss",
    )
    clf.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n  ── Classifier Results ────────────────────────────────")
    print(f"  Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Normal', 'Over-Prov'])}")

    # Feature importance
    print(f"  Feature Importances:")
    importances = clf.feature_importances_
    for name, imp in sorted(zip(feat_cols, importances), key=lambda x: -x[1]):
        bar = "█" * int(imp * 50)
        print(f"    {name:18s}  {imp:.4f}  {bar}")

    clf_path = os.path.join(MODEL_DIR, "xgboost_savings_model.pkl")
    joblib.dump({
        "model"       : clf,
        "feature_cols": feat_cols,
    }, clf_path)
    print(f"\n  Saved → {clf_path}")

    clf_metrics = {
        "model": "XGBoost_OverProv_Classifier",
        "accuracy": acc,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "over_prov_rate": float(y.mean()),
    }
    return clf, feat_cols, clf_metrics

# ======================================================================
# STEP 3: Predict Costs per Cluster
# ======================================================================

def predict_cluster_costs(pricing_model, le_provider, le_family,
                          feature_cols, df_profiles, df_labels,
                          df_pricing):
    """Use XGBoost to predict optimal cost per cluster per provider."""
    sep("STEP 3 — XGBoost Cost Predictions per Cluster")

    # Load forecasting metrics for LSTM uncertainty
    metrics_path = os.path.join(MODEL_DIR, "v2", "forecasting_metrics.csv")
    if not os.path.exists(metrics_path):
        metrics_path = os.path.join(MODEL_DIR, "forecasting_metrics.csv")
    df_metrics = pd.read_csv(metrics_path) if os.path.exists(metrics_path) else pd.DataFrame()

    vms_per_cluster = df_labels.groupby("cluster")["vm_id"].nunique().reset_index()
    vms_per_cluster.columns = ["cluster", "n_vms"]

    df = df_profiles.copy()
    if "cluster" not in df.columns:
        df = df.reset_index().rename(columns={"index": "cluster"})
    df = df.merge(vms_per_cluster, on="cluster", how="left")
    df["n_vms"] = df["n_vms"].fillna(1).astype(int)

    if not df_metrics.empty:
        df = df.merge(df_metrics[["cluster"] + [c for c in df_metrics.columns
                      if "lstm" in c or "ens" in c]], on="cluster", how="left")

    providers = ["AWS", "AZURE", "GCP"]
    records = []

    for _, row in df.iterrows():
        c       = int(row["cluster"])
        avg_cpu = float(row.get("avg_cpu", 50))
        avg_mem = float(row.get("avg_mem", 50))
        std_cpu = float(row.get("std_cpu", 10))
        std_mem = float(row.get("std_mem", 10))
        max_cpu = float(row.get("max_cpu", 80))
        max_mem = float(row.get("max_mem", 80))
        n_vms   = int(row.get("n_vms", 10))

        # Forecast peak
        rmse_cpu = float(row.get("lstm_cpu_rmse", 0)) if not pd.isna(row.get("lstm_cpu_rmse")) else 0
        rmse_mem = float(row.get("lstm_mem_rmse", 0)) if not pd.isna(row.get("lstm_mem_rmse")) else 0
        peak_cpu = min(100, max(avg_cpu + 2*std_cpu, max_cpu) + rmse_cpu * 0.5)
        peak_mem = min(100, max(avg_mem + 2*std_mem, max_mem) + rmse_mem * 0.5)

        # Required resources
        need_vcpus  = max(1, int(np.ceil((peak_cpu / 100) * 4 * HEADROOM)))
        need_mem_gb = max(0.5, (peak_mem / 100) * REFERENCE_RAM_GB * HEADROOM)

        # Classify workload family
        ratio = avg_cpu / (avg_mem + 1e-3)
        if ratio > 2.5 and avg_cpu > 20:
            family = "compute_optimized"
        elif ratio < 0.4 and avg_mem > 30:
            family = "memory_optimized"
        else:
            family = "general_purpose"

        rec = {"cluster": c, "n_vms": n_vms,
               "avg_cpu": round(avg_cpu, 2), "avg_mem": round(avg_mem, 2),
               "peak_cpu": round(peak_cpu, 2), "peak_mem": round(peak_mem, 2),
               "need_vcpus": need_vcpus, "need_mem_gb": round(need_mem_gb, 1),
               "family": family}

        print(f"\n  Cluster {c}  ({n_vms} VMs) — Peak: CPU={peak_cpu:.1f}%, MEM={peak_mem:.1f}%")
        print(f"    Need: {need_vcpus} vCPUs, {need_mem_gb:.1f} GB | Family: {family}")

        total_cur = 0.0
        total_rec = 0.0

        for prov in providers:
            # Current baseline cost
            bl        = BASELINE_INSTANCES[prov]
            cur_price = bl["price"]

            # Predict optimal price using XGBoost
            try:
                prov_enc   = le_provider.transform([prov])[0]
                family_enc = le_family.transform([family])[0]
            except ValueError:
                prov_enc   = 0
                family_enc = 0

            mem_per_vcpu = need_mem_gb / (need_vcpus + 1e-6)
            vcpu_x_mem   = need_vcpus * need_mem_gb

            x_pred = np.array([[need_vcpus, need_mem_gb, prov_enc, family_enc,
                                mem_per_vcpu, vcpu_x_mem]])
            xgb_price = float(pricing_model.predict(x_pred)[0])
            xgb_price = max(0.001, xgb_price)  # floor

            # Find actual cheapest from catalogue (primary source)
            sub = df_pricing[
                (df_pricing["provider"].str.upper() == prov) &
                (df_pricing["vcpus"] >= need_vcpus) &
                (df_pricing["memory_gb"] >= need_mem_gb)
            ]
            # Cap oversizing: no more than 4x required resources
            capped = sub[
                (sub["vcpus"] <= need_vcpus * 4) &
                (sub["memory_gb"] <= need_mem_gb * 4)
            ]
            if not capped.empty:
                sub = capped
            sub = sub.sort_values("on_demand_price")

            actual_cheapest = float(sub.iloc[0]["on_demand_price"]) if len(sub) > 0 else cur_price
            actual_type     = sub.iloc[0]["instance_type"] if len(sub) > 0 else "unknown"
            actual_vcpus    = int(sub.iloc[0]["vcpus"]) if len(sub) > 0 else need_vcpus
            actual_mem      = float(sub.iloc[0]["memory_gb"]) if len(sub) > 0 else need_mem_gb

            # Use catalogue cheapest as the recommended price (XGBoost validates)
            final_price = actual_cheapest
            xgb_vs_cat  = "✓" if abs(xgb_price - actual_cheapest) / (actual_cheapest + 1e-6) < 0.5 else "△"

            savings_hr    = (cur_price - final_price) * n_vms
            savings_month = savings_hr * HOURS_PER_MONTH

            total_cur += cur_price * n_vms
            total_rec += final_price * n_vms

            tag = "💰 SAVE" if savings_hr > 0 else ("↑ Upsize" if savings_hr < 0 else "≈ Same")
            print(f"    {prov:5s}  Current: ${cur_price:.4f}  →  "
                  f"Rec: {actual_type} (${actual_cheapest:.4f}, "
                  f"{actual_vcpus}v/{actual_mem:.0f}GB)  "
                  f"XGB={xgb_vs_cat}${xgb_price:.4f}  "
                  f"{tag} ${abs(savings_month):,.0f}/mo")

            p = prov.lower()
            rec[f"{p}_current_price"]  = round(cur_price, 4)
            rec[f"{p}_xgb_pred_price"] = round(xgb_price, 4)
            rec[f"{p}_actual_cheapest"]= round(actual_cheapest, 4)
            rec[f"{p}_rec_type"]       = actual_type
            rec[f"{p}_rec_vcpus"]      = actual_vcpus
            rec[f"{p}_rec_mem_gb"]     = round(actual_mem, 1)
            rec[f"{p}_final_price"]    = round(final_price, 4)
            rec[f"{p}_savings_month"]  = round(savings_month, 2)

        rec["total_current_hr"]    = round(total_cur, 4)
        rec["total_rec_hr"]        = round(total_rec, 4)
        rec["total_savings_month"] = round((total_cur - total_rec) * HOURS_PER_MONTH, 2)
        records.append(rec)

    df_report = pd.DataFrame(records)

    # Summary
    sep("COST PREDICTION SUMMARY")
    total_save = df_report["total_savings_month"].sum()
    total_cur  = df_report["total_current_hr"].sum()
    total_rec  = df_report["total_rec_hr"].sum()

    print(f"""
  ┌─────────────────────────────────────────────────────┐
  │  XGBoost Cost Prediction Results                     │
  │                                                      │
  │  Current cost/hr   :  ${total_cur:>10.2f}               │
  │  Optimised cost/hr :  ${total_rec:>10.2f}               │
  │  Monthly savings   :  ${total_save:>10,.2f}             │
  │  Clusters analysed :  {len(df_report):>2}                             │
  └─────────────────────────────────────────────────────┘""")

    report_path = os.path.join(MODEL_DIR, "xgboost_cost_report.csv")
    df_report.to_csv(report_path, index=False)
    print(f"\n  Report saved → {report_path}")

    return df_report

# ======================================================================
# MAIN
# ======================================================================

def main():
    sep("CloudFit — Stage 3.5: XGBoost Cost Models", ch="=")

    # Load data
    pricing_path  = os.path.join(DATA_DIR, "unified_pricing.csv")
    profiles_path = os.path.join(MODEL_DIR, "cluster_profiles.csv")
    labels_path   = os.path.join(MODEL_DIR, "cluster_labels.csv")

    for p in [pricing_path, profiles_path, labels_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}")

    df_pricing  = pd.read_csv(pricing_path)
    df_profiles = pd.read_csv(profiles_path)
    df_labels   = pd.read_csv(labels_path)

    # Clean pricing
    df_pricing["provider"]        = df_pricing["provider"].str.strip().str.upper()
    df_pricing["vcpus"]           = pd.to_numeric(df_pricing["vcpus"], errors="coerce")
    df_pricing["memory_gb"]       = pd.to_numeric(df_pricing["memory_gb"], errors="coerce")
    df_pricing["on_demand_price"] = pd.to_numeric(df_pricing["on_demand_price"], errors="coerce")
    df_pricing = df_pricing.dropna(subset=["vcpus", "memory_gb", "on_demand_price"])

    print(f"  Pricing catalogue : {len(df_pricing):,} instances")
    print(f"  Cluster profiles  : {len(df_profiles)} clusters")
    print(f"  VM labels         : {len(df_labels):,} VMs")

    # 1. Train pricing regressor
    model, le_prov, le_fam, feat_cols, reg_metrics = train_pricing_model(df_pricing)

    # 2. Train over-provisioning classifier
    clf, clf_feat, clf_metrics = train_overprov_classifier(
        df_pricing, df_profiles, df_labels)

    # 3. Predict costs per cluster
    df_report = predict_cluster_costs(
        model, le_prov, le_fam, feat_cols,
        df_profiles, df_labels, df_pricing)

    # 4. Save combined metrics
    all_metrics = pd.DataFrame([reg_metrics, clf_metrics])
    metrics_path = os.path.join(MODEL_DIR, "xgboost_cost_metrics.csv")
    all_metrics.to_csv(metrics_path, index=False)
    print(f"\n  Metrics saved → {metrics_path}")

    sep("STAGE 3.5 COMPLETE", ch="=")
    print(f"""
  Artifacts in {MODEL_DIR}:
    xgboost_cost_model.pkl       ← pricing regressor
    xgboost_savings_model.pkl    ← over-provisioning classifier
    xgboost_cost_report.csv      ← per-cluster cost predictions
    xgboost_cost_metrics.csv     ← model performance
""")


if __name__ == "__main__":
    main()
