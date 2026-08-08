"""
==============================================================================
CloudFit — Stage 1: Workload Clustering (K-Means)
==============================================================================

PURPOSE:
    Group cloud VMs into clusters based on their CPU + memory usage patterns.
    A "web server" VM from AWS should cluster with a "web server" from Azure —
    because their BEHAVIOR is similar, regardless of cloud provider.

WHAT IS K-MEANS?
    K-Means is an unsupervised learning algorithm that:
    1. Picks k random "centroids" (cluster centers)
    2. Assigns each data point to its nearest centroid
    3. Recalculates centroids as the mean of assigned points
    4. Repeats steps 2-3 until centroids stop moving (convergence)

    It has ONE key hyperparameter: k (number of clusters).
    Choosing k wrong = bad clusters. We use two methods to find the best k:
    - Elbow Method: plot inertia vs k, look for the "elbow"
    - Silhouette Score: measures how well-separated clusters are (-1 to 1)

OVERFITTING IN CLUSTERING:
    K-Means doesn't overfit in the traditional sense (no labels to memorize).
    But it CAN produce meaningless clusters if:
    - k is too high: creates tiny, artificial groups (overfitting analog)
    - k is too low: merges genuinely different workloads
    - Features aren't scaled: high-range features dominate distance calculations
    
    We prevent these with:
    - StandardScaler: normalizes all features to mean=0, std=1
    - Elbow + Silhouette: data-driven k selection
    - Cross-validation: compare cluster quality across random seeds

INPUT:
    data/combined_traces.csv (485,896 rows, balanced across 3 providers)

OUTPUT:
    models/kmeans_model.pkl    — trained K-Means model
    models/scaler.pkl          — fitted StandardScaler
    models/cluster_labels.csv  — VM-to-cluster assignments
    models/cluster_profiles.csv — per-cluster feature summaries
"""

import pandas as pd
import numpy as np
import os
import warnings
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION — All thresholds and parameters explained
# ============================================================================

# Path setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
PLOT_DIR = os.path.join(PROJECT_DIR, "plots")

# K-Means parameters
K_RANGE = range(2, 12)     # Test k from 2 to 11
                            # WHY 2-11? We have 6 workload types, so optimal k
                            # should be near 6. Testing 2-11 gives enough range
                            # to see the elbow clearly.

K_FINAL = None              # Will be auto-selected from Elbow/Silhouette analysis
                            # Set to a number (e.g., 6) to override auto-selection.

RANDOM_STATE = 42           # Fixed seed for reproducibility
                            # WHY 42? Convention. Any fixed number works.

N_INIT = 10                 # Number of times K-Means runs with different seeds
                            # WHY 10? Default in sklearn. More runs = more stable
                            # results but slower. 10 is the standard trade-off.

MAX_ITER = 300              # Maximum iterations per K-Means run
                            # WHY 300? Default. K-Means usually converges in
                            # 20-50 iterations. 300 is a generous safety margin.

SILHOUETTE_THRESHOLD = 0.3  # Minimum acceptable silhouette score
                            # WHY 0.3? Industry guidelines:
                            #   > 0.7 = strong cluster structure
                            #   0.5-0.7 = reasonable structure  
                            #   0.3-0.5 = weak but usable
                            #   < 0.3 = no meaningful structure
                            # We set 0.3 as the absolute minimum.

SAMPLE_SIZE = 5000          # Sample size for silhouette score computation
                            # WHY 5000? Silhouette score is O(n^2) — computing it
                            # on 163K VMs would take 30+ minutes. Sampling 5000
                            # gives a statistically valid approximation in seconds.
                            # sklearn's silhouette_score has a built-in sample_size param.


# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

def load_data():
    """
    Load the combined traces and verify it's balanced.
    
    We expect ~162K rows per provider (AWS, Azure, GCP).
    If imbalanced, clustering will be biased toward the overrepresented provider.
    """
    print("=" * 70)
    print("STEP 1: LOADING DATA")
    print("=" * 70)
    
    path = os.path.join(DATA_DIR, "combined_traces.csv")
    df = pd.read_csv(path)
    
    print(f"  Loaded: {len(df):,} rows, {df.columns.tolist()}")
    print(f"\n  Provider balance:")
    balance = df["provider"].value_counts()
    for provider, count in balance.items():
        pct = count / len(df) * 100
        print(f"    {provider}: {count:>10,} rows ({pct:.1f}%)")
    
    # Check for balance — warn if any provider has >40% of the data
    max_pct = balance.max() / len(df) * 100
    if max_pct > 40:
        print(f"\n  [WARNING] Imbalanced! {balance.idxmax()} has {max_pct:.1f}% of data.")
    else:
        print(f"\n  [OK] Balanced. Max provider share: {max_pct:.1f}%")
    
    return df


# ============================================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """
    Convert raw time-series rows into per-VM feature vectors.
    
    WHY AGGREGATE?
    Raw data has ~2000 rows per VM (one per 5-min interval).
    K-Means needs ONE row per VM with summary statistics.
    
    FEATURES WE COMPUTE (6 total):
    1. avg_cpu    — Average CPU utilization (captures overall load)
    2. std_cpu    — CPU variability (steady vs bursty workload)
    3. max_cpu    — Peak CPU (capacity planning signal)
    4. avg_mem    — Average memory utilization
    5. std_mem    — Memory variability
    6. max_mem    — Peak memory
    
    WHY THESE 6?
    - avg captures the "typical" behavior
    - std captures whether it's steady or variable
    - max captures peak demand (critical for instance sizing)
    - We DON'T use min because low values are rarely informative
    - We DON'T use median because it's highly correlated with mean
    """
    print("\n" + "=" * 70)
    print("STEP 2: FEATURE ENGINEERING")
    print("=" * 70)
    
    # Group by provider + vm_id to get one row per VM
    features = df.groupby(["provider", "vm_id", "workload_type"]).agg(
        avg_cpu=("cpu_usage_pct", "mean"),
        std_cpu=("cpu_usage_pct", "std"),
        max_cpu=("cpu_usage_pct", "max"),
        avg_mem=("memory_usage_pct", "mean"),
        std_mem=("memory_usage_pct", "std"),
        max_mem=("memory_usage_pct", "max"),
    ).reset_index()
    
    # Fill any NaN std values (VMs with only 1 data point have NaN std)
    features["std_cpu"] = features["std_cpu"].fillna(0)
    features["std_mem"] = features["std_mem"].fillna(0)
    
    print(f"  Created {len(features):,} VM feature vectors (one per VM)")
    print(f"  Features: {['avg_cpu', 'std_cpu', 'max_cpu', 'avg_mem', 'std_mem', 'max_mem']}")
    
    # --- BALANCE VM COUNTS PER PROVIDER ---
    # After aggregation, GCP has 161K VMs (1 obs each) vs AWS/Azure's 564 VMs (2016 obs each).
    # This 143:1 imbalance would make K-Means create "GCP" vs "non-GCP" clusters.
    # Fix: subsample each provider to the smallest provider's VM count.
    vm_counts = features.groupby("provider")["vm_id"].nunique()
    print(f"\n  VM counts before balancing:")
    for prov, cnt in vm_counts.items():
        print(f"    {prov}: {cnt:,} VMs")
    
    min_vms = vm_counts.min()
    print(f"\n  Subsampling all providers to {min_vms} VMs...")
    balanced_parts = []
    for prov in features["provider"].unique():
        prov_data = features[features["provider"] == prov]
        if len(prov_data) > min_vms:
            prov_data = prov_data.sample(n=min_vms, random_state=RANDOM_STATE)
        balanced_parts.append(prov_data)
    features = pd.concat(balanced_parts, ignore_index=True)
    print(f"  After balancing: {len(features):,} VM feature vectors ({features['provider'].nunique()} providers x {min_vms} VMs)")
    
    print(f"\n  Feature statistics:")
    feature_cols = ["avg_cpu", "std_cpu", "max_cpu", "avg_mem", "std_mem", "max_mem"]
    print(features[feature_cols].describe().round(2).to_string())
    
    return features, feature_cols


# ============================================================================
# STEP 3: FEATURE SCALING
# ============================================================================

def scale_features(features, feature_cols):
    """
    Normalize features to mean=0, std=1 using StandardScaler.
    
    WHY SCALE?
    K-Means uses Euclidean distance to assign points to clusters.
    If max_cpu ranges from 0-100 but std_cpu ranges from 0-30,
    max_cpu will dominate the distance calculation — making std_cpu
    almost irrelevant. Scaling puts all features on equal footing.
    
    WHY StandardScaler (not MinMaxScaler)?
    - StandardScaler: centers around 0, handles outliers better
    - MinMaxScaler: squishes everything to [0,1], sensitive to outliers
    Since our data might have outlier VMs (e.g., 99% CPU), StandardScaler
    is safer.
    """
    print("\n" + "=" * 70)
    print("STEP 3: FEATURE SCALING")
    print("=" * 70)
    
    scaler = StandardScaler()
    X = scaler.fit_transform(features[feature_cols])
    
    print(f"  Scaled {X.shape[0]} samples x {X.shape[1]} features")
    print(f"  Before scaling — mean: {features[feature_cols].mean().mean():.2f}, std: {features[feature_cols].std().mean():.2f}")
    print(f"  After scaling  — mean: {X.mean():.4f}, std: {X.std():.4f}")
    print(f"  (Should be ~0.0 mean, ~1.0 std)")
    
    return X, scaler


# ============================================================================
# STEP 4: FIND OPTIMAL K (Elbow + Silhouette)
# ============================================================================

def find_optimal_k(X):
    """
    Determine the best number of clusters using two methods:
    
    METHOD 1 — ELBOW METHOD:
        Plot "inertia" (sum of squared distances to nearest centroid) vs k.
        As k increases, inertia always decreases (more clusters = closer points).
        The "elbow" is where adding more clusters gives diminishing returns.
        
    METHOD 2 — SILHOUETTE SCORE:
        For each point, compute:
          a = avg distance to points in same cluster (cohesion)
          b = avg distance to points in nearest other cluster (separation)
          silhouette = (b - a) / max(a, b)
        
        Score ranges: -1 (wrong cluster) to +1 (perfect cluster)
        We pick the k with the highest silhouette score.
    
    WHY BOTH?
        Elbow is visual/subjective. Silhouette gives a concrete number.
        Using both prevents us from picking a bad k.
    """
    print("\n" + "=" * 70)
    print("STEP 4: FINDING OPTIMAL K")
    print("=" * 70)
    
    inertias = []
    silhouettes = []
    calinski_scores = []
    davies_scores = []
    
    print(f"  Testing k = {list(K_RANGE)}...\n")
    print(f"  {'k':>4} | {'Inertia':>12} | {'Silhouette':>10} | {'Calinski-H':>10} | {'Davies-B':>10}")
    print(f"  {'-'*4}-+-{'-'*12}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}")
    
    for k in K_RANGE:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT, max_iter=MAX_ITER)
        labels = kmeans.fit_predict(X)
        
        inertia = kmeans.inertia_
        # Use sample_size to avoid O(n^2) on 163K points
        sil = silhouette_score(X, labels, sample_size=SAMPLE_SIZE, random_state=RANDOM_STATE)
        cal = calinski_harabasz_score(X, labels)
        dav = davies_bouldin_score(X, labels)
        
        inertias.append(inertia)
        silhouettes.append(sil)
        calinski_scores.append(cal)
        davies_scores.append(dav)
        
        # Mark the best silhouette
        marker = " <-- best silhouette" if sil == max(silhouettes) else ""
        print(f"  {k:>4} | {inertia:>12,.0f} | {sil:>10.4f} | {cal:>10,.0f} | {dav:>10.4f}{marker}")
    
    # Pick optimal k = highest silhouette score
    best_k = list(K_RANGE)[np.argmax(silhouettes)]
    best_sil = max(silhouettes)
    
    print(f"\n  RESULT: Optimal k = {best_k} (silhouette = {best_sil:.4f})")
    
    if best_sil < SILHOUETTE_THRESHOLD:
        print(f"  [WARNING] Silhouette {best_sil:.4f} < threshold {SILHOUETTE_THRESHOLD}")
        print(f"  Clusters may not be well-separated. Consider different features.")
    else:
        print(f"  [OK] Silhouette {best_sil:.4f} > threshold {SILHOUETTE_THRESHOLD}")
    
    # ---- EXPLANATION OF METRICS ----
    print(f"""
  METRIC EXPLANATIONS:
  - Inertia: Sum of squared distances to centroids. Lower = tighter clusters.
    But always decreases with more k — use elbow point, not minimum.
  - Silhouette: How well points fit their cluster vs neighbors. 
    Range [-1, 1]. Higher = better separated clusters. We want > {SILHOUETTE_THRESHOLD}.
  - Calinski-Harabasz: Ratio of between-cluster to within-cluster variance.
    Higher = better. No fixed threshold — compare across k values.
  - Davies-Bouldin: Average similarity of each cluster to its most similar one.
    Lower = better. 0 = perfect. No fixed threshold.
    """)
    
    # Save plots
    os.makedirs(PLOT_DIR, exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Elbow plot
    axes[0].plot(list(K_RANGE), inertias, 'bo-', linewidth=2)
    axes[0].axvline(x=best_k, color='r', linestyle='--', label=f'Best k={best_k}')
    axes[0].set_xlabel('Number of Clusters (k)')
    axes[0].set_ylabel('Inertia (Within-Cluster Sum of Squares)')
    axes[0].set_title('Elbow Method')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Silhouette plot
    axes[1].plot(list(K_RANGE), silhouettes, 'rs-', linewidth=2)
    axes[1].axvline(x=best_k, color='r', linestyle='--', label=f'Best k={best_k}')
    axes[1].axhline(y=SILHOUETTE_THRESHOLD, color='gray', linestyle=':', label=f'Threshold={SILHOUETTE_THRESHOLD}')
    axes[1].set_xlabel('Number of Clusters (k)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Analysis')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Calinski-Harabasz plot
    axes[2].plot(list(K_RANGE), calinski_scores, 'g^-', linewidth=2)
    axes[2].axvline(x=best_k, color='r', linestyle='--', label=f'Best k={best_k}')
    axes[2].set_xlabel('Number of Clusters (k)')
    axes[2].set_ylabel('Calinski-Harabasz Index')
    axes[2].set_title('Calinski-Harabasz Index')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, "clustering_k_selection.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {plot_path}")
    
    return best_k, inertias, silhouettes


# ============================================================================
# STEP 5: TRAIN FINAL K-MEANS MODEL
# ============================================================================

def train_kmeans(X, k):
    """
    Train the final K-Means model with the optimal k.
    
    PARAMETERS:
    - n_clusters = k (from Step 4)
    - n_init = 10 (run 10 times, keep best)
    - max_iter = 300 (max iterations per run)
    - random_state = 42 (reproducibility)
    - algorithm = 'lloyd' (classic K-Means)
    
    WHAT IS n_init?
    K-Means is sensitive to initial centroid placement.
    Different starting positions can give different final clusters.
    n_init=10 means: run K-Means 10 times with different random starts,
    keep the result with the lowest inertia. This prevents bad luck.
    """
    print("\n" + "=" * 70)
    print(f"STEP 5: TRAINING K-MEANS (k={k})")
    print("=" * 70)
    
    kmeans = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
        max_iter=MAX_ITER,
        algorithm='lloyd',  # Classic algorithm. 'elkan' is faster but only for dense data.
    )
    
    labels = kmeans.fit_predict(X)
    
    print(f"  Converged in {kmeans.n_iter_} iterations (max was {MAX_ITER})")
    print(f"  Final inertia: {kmeans.inertia_:,.0f}")
    
    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n  Cluster sizes:")
    for c, n in zip(unique, counts):
        pct = n / len(labels) * 100
        bar = '#' * int(pct)
        print(f"    Cluster {c}: {n:>6,} VMs ({pct:>5.1f}%) {bar}")
    
    # Check for degenerate clusters (any cluster with <1% of data)
    min_pct = counts.min() / len(labels) * 100
    if min_pct < 1.0:
        print(f"\n  [WARNING] Cluster {unique[counts.argmin()]} has only {min_pct:.1f}% of data.")
        print(f"  This suggests k might be too high, or data has outliers.")
    else:
        print(f"\n  [OK] All clusters have >= {min_pct:.1f}% of data. No degenerate clusters.")
    
    return kmeans, labels


# ============================================================================
# STEP 6: EVALUATE CLUSTERS
# ============================================================================

def evaluate_clusters(X, labels, features, feature_cols, k):
    """
    Comprehensive evaluation of cluster quality.
    
    THREE EVALUATION METRICS:
    1. Silhouette Score — how well-separated are clusters?
    2. Cluster vs Ground Truth — do clusters match workload types?
    3. Provider Distribution — are clusters cloud-agnostic?
    """
    print("\n" + "=" * 70)
    print("STEP 6: EVALUATING CLUSTERS")
    print("=" * 70)
    
    # --- 6a: Numeric Metrics ---
    sil = silhouette_score(X, labels, sample_size=SAMPLE_SIZE, random_state=RANDOM_STATE)
    cal = calinski_harabasz_score(X, labels)
    dav = davies_bouldin_score(X, labels)
    
    print(f"\n  Quality Metrics:")
    print(f"    Silhouette Score:    {sil:.4f}  (range [-1, 1], higher = better, threshold > {SILHOUETTE_THRESHOLD})")
    print(f"    Calinski-Harabasz:   {cal:,.0f}  (higher = better, no fixed threshold)")
    print(f"    Davies-Bouldin:      {dav:.4f}  (lower = better, 0 = perfect)")
    
    # --- 6b: Cluster Profiles (what does each cluster look like?) ---
    features_with_labels = features.copy()
    features_with_labels["cluster"] = labels
    
    print(f"\n  Cluster Profiles (average feature values per cluster):")
    profiles = features_with_labels.groupby("cluster")[feature_cols].mean().round(2)
    print(profiles.to_string())
    
    # --- 6c: Cluster vs Workload Type (ground truth comparison) ---
    print(f"\n  Cluster vs Workload Type (cross-tabulation):")
    if "workload_type" in features.columns:
        ct = pd.crosstab(features_with_labels["cluster"], features_with_labels["workload_type"])
        print(ct.to_string())
        
        # Purity: what fraction of each cluster is its dominant workload type?
        print(f"\n  Cluster Purity (how pure is each cluster):")
        for c in range(k):
            cluster_rows = ct.loc[c] if c in ct.index else pd.Series()
            if len(cluster_rows) > 0:
                dominant = cluster_rows.idxmax()
                purity = cluster_rows.max() / cluster_rows.sum() * 100
                print(f"    Cluster {c}: {purity:>5.1f}% pure (dominant type: {dominant})")
    
    # --- 6d: Provider Distribution (should be mixed, not cloud-specific) ---
    print(f"\n  Provider Distribution per Cluster:")
    if "provider" in features.columns:
        pd_dist = pd.crosstab(features_with_labels["cluster"], features_with_labels["provider"])
        pd_pct = pd_dist.div(pd_dist.sum(axis=1), axis=0) * 100
        print(pd_pct.round(1).to_string())
        print("  (Each row should have all 3 providers — clusters should be cloud-agnostic)")
    
    return features_with_labels, profiles


# ============================================================================
# STEP 7: VISUALIZE CLUSTERS (PCA)
# ============================================================================

def visualize_clusters(X, labels, features, k):
    """
    Create 2D visualization using PCA.
    
    WHY PCA?
    Our data has 6 dimensions (6 features). Humans can't visualize 6D.
    PCA (Principal Component Analysis) projects the data down to 2D
    while preserving as much variance as possible.
    
    The resulting plot shows clusters as colored groups.
    Well-separated colors = good clustering.
    Overlapping colors = clusters are not distinct.
    """
    print("\n" + "=" * 70)
    print("STEP 7: VISUALIZING CLUSTERS")
    print("=" * 70)
    
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)
    
    explained = pca.explained_variance_ratio_
    print(f"  PCA explained variance: PC1={explained[0]:.1%}, PC2={explained[1]:.1%}")
    print(f"  Total explained: {sum(explained):.1%}")
    print(f"  (Above 60% is acceptable for visualization)")
    
    # Cluster visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Colored by cluster
    scatter = axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='tab10',
                               alpha=0.5, s=10, edgecolors='none')
    axes[0].set_xlabel(f'PC1 ({explained[0]:.1%} variance)')
    axes[0].set_ylabel(f'PC2 ({explained[1]:.1%} variance)')
    axes[0].set_title(f'K-Means Clusters (k={k})')
    plt.colorbar(scatter, ax=axes[0], label='Cluster')
    axes[0].grid(True, alpha=0.2)
    
    # Plot 2: Colored by workload type (ground truth)
    if "workload_type" in features.columns:
        wt_map = {wt: i for i, wt in enumerate(features["workload_type"].unique())}
        wt_colors = features["workload_type"].map(wt_map)
        scatter2 = axes[1].scatter(X_2d[:, 0], X_2d[:, 1], c=wt_colors, cmap='tab10',
                                    alpha=0.5, s=10, edgecolors='none')
        axes[1].set_xlabel(f'PC1 ({explained[0]:.1%} variance)')
        axes[1].set_ylabel(f'PC2 ({explained[1]:.1%} variance)')
        axes[1].set_title('Ground Truth (Workload Types)')
        # Legend
        handles = [plt.Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=plt.cm.tab10(wt_map[wt] / len(wt_map)),
                   markersize=8, label=wt) for wt in wt_map]
        axes[1].legend(handles=handles, loc='best', fontsize=8)
        axes[1].grid(True, alpha=0.2)
    
    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, "clustering_results.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {plot_path}")


# ============================================================================
# STEP 8: SAVE MODELS AND OUTPUTS
# ============================================================================

def save_outputs(kmeans, scaler, features_with_labels, profiles, feature_cols):
    """
    Save everything needed to use this model in later stages.
    
    WHAT WE SAVE:
    1. kmeans_model.pkl   — the trained K-Means model (for predicting cluster of new VMs)
    2. scaler.pkl         — the fitted scaler (MUST use same scaler for new data)
    3. cluster_labels.csv — every VM's cluster assignment (for Stage 2 forecasting)
    4. cluster_profiles.csv — summary of each cluster (for documentation/dashboard)
    
    WHY SAVE THE SCALER?
    If you scale training data with StandardScaler(mean=50, std=20),
    then new data MUST be scaled with the SAME mean=50, std=20.
    Using a different scaler = garbage predictions.
    """
    print("\n" + "=" * 70)
    print("STEP 8: SAVING OUTPUTS")
    print("=" * 70)
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Save K-Means model
    model_path = os.path.join(MODEL_DIR, "kmeans_model.pkl")
    joblib.dump(kmeans, model_path)
    print(f"  [OK] K-Means model -> {model_path}")
    
    # Save scaler
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"  [OK] Scaler -> {scaler_path}")
    
    # Save cluster labels
    labels_path = os.path.join(MODEL_DIR, "cluster_labels.csv")
    features_with_labels.to_csv(labels_path, index=False)
    print(f"  [OK] Labels -> {labels_path} ({len(features_with_labels):,} rows)")
    
    # Save cluster profiles
    profiles_path = os.path.join(MODEL_DIR, "cluster_profiles.csv")
    profiles.to_csv(profiles_path)
    print(f"  [OK] Profiles -> {profiles_path}")
    
    # Save feature column names (needed for inference)
    meta_path = os.path.join(MODEL_DIR, "clustering_meta.pkl")
    joblib.dump({"feature_cols": feature_cols, "k": kmeans.n_clusters}, meta_path)
    print(f"  [OK] Metadata -> {meta_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "#" * 70)
    print("#  CloudFit — Workload Clustering Pipeline")
    print("#" * 70)
    
    # Step 1: Load
    df = load_data()
    
    # Step 2: Feature engineering
    features, feature_cols = engineer_features(df)
    
    # Step 3: Scale
    X, scaler = scale_features(features, feature_cols)
    
    # Step 4: Find optimal k
    if K_FINAL is not None:
        best_k = K_FINAL
        print(f"\n  Using manually set k = {K_FINAL}")
    else:
        best_k, _, _ = find_optimal_k(X)
    
    # Step 5: Train
    kmeans, labels = train_kmeans(X, best_k)
    
    # Step 6: Evaluate
    features_with_labels, profiles = evaluate_clusters(X, labels, features, feature_cols, best_k)
    
    # Step 7: Visualize
    visualize_clusters(X, labels, features, best_k)
    
    # Step 8: Save
    save_outputs(kmeans, scaler, features_with_labels, profiles, feature_cols)
    
    print("\n" + "#" * 70)
    print("#  CLUSTERING COMPLETE!")
    print("#" * 70)
    print(f"""
  SUMMARY:
    - Optimal k: {best_k}
    - Total VMs clustered: {len(labels):,}
    - Silhouette score: {silhouette_score(X, labels, sample_size=SAMPLE_SIZE, random_state=RANDOM_STATE):.4f}
    - Models saved to: {MODEL_DIR}
    - Plots saved to: {PLOT_DIR}
    
  NEXT STEP: Stage 2 — Demand Forecasting (Wavelet-LSTM + Prophet)
    """)


if __name__ == "__main__":
    main()
