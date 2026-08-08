"""
CloudFit — Stage 2: Forecasting Demo & Visualization

PURPOSE:
    Generate faculty-ready visualizations of the forecasting results.
    - Actual vs Predicted CPU/Memory
    - 24-hour and 7-day forecast horizons
    - Cluster-wise metrics
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import torch
import pywt
from datetime import timedelta

# Shared configuration from training (re-defined locally for standalone use)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
PLOT_DIR = os.path.join(PROJECT_DIR, "plots")

HORIZON_24H = 288
HORIZON_7D = 2016
SEQ_LEN = 1008  # Updated to match improved training

def load_models_for_cluster(cluster_id):
    """Load LSTM and Prophet models for a specific cluster."""
    checkpoint_path = os.path.join(MODEL_DIR, f"lstm_cluster_{cluster_id}_cp.pt")
    prophet_path = os.path.join(MODEL_DIR, f"prophet_cpu_cluster_{cluster_id}.pkl")
    scaler_path = os.path.join(MODEL_DIR, f"scaler_cluster_{cluster_id}.pkl")
    
    if not os.path.exists(checkpoint_path) or not os.path.exists(prophet_path) or not os.path.exists(scaler_path):
        return None, None, None
        
    # Load LSTM (Requires same architecture as training)
    from src.train_forecasting import MultivariateLSTM
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # The new architecture is implicit in the class definition
    model = MultivariateLSTM(pred_len=HORIZON_24H).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load Prophet
    with open(prophet_path, 'rb') as f:
        p_model = joblib.load(f)[0] # train_prophet_for_cluster now returns (model, mape)
        
    # Load Scaler
    scaler = joblib.load(scaler_path)
        
    return model, p_model, scaler

def plot_forecast_demo(cluster_id, df_cluster, model, p_model, scaler):
    """Generates the required plots for cluster-wise results."""
    os.makedirs(PLOT_DIR, exist_ok=True)
    
    # 1. Prepare data for a representative VM in the cluster
    vms = df_cluster['vm_id'].unique()
    target_vm = vms[0]
    df_vm = df_cluster[df_cluster['vm_id'] == target_vm].sort_values('timestamp')
    
    cpu_vals = df_vm['cpu_usage_pct'].values
    mem_vals = df_vm['memory_usage_pct'].values
    times = pd.to_datetime(df_vm['timestamp'].values)
    
    # Scaling using the loaded scaler
    raw_data = np.stack([cpu_vals, mem_vals], axis=1)
    scaled_data = scaler.transform(raw_data)
    
    # Take a window to predict
    x_start = -(SEQ_LEN + HORIZON_24H)
    x_end = -HORIZON_24H
    
    x_window = scaled_data[x_start:x_end]
    y_true = raw_data[x_end:]
    t_true = times[x_end:]
    
    # LSTM Prediction
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch_x = torch.tensor(x_window, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        y_pred_scaled = model(torch_x).cpu().numpy()[0]
        # Invert scaling
        y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 2))
    
    # Prophet Prediction
    future = p_model.make_future_dataframe(periods=HORIZON_24H, freq='5min')
    forecast = p_model.predict(future)
    p_pred = forecast.tail(HORIZON_24H)['yhat'].values
    p_low = forecast.tail(HORIZON_24H)['yhat_lower'].values
    p_high = forecast.tail(HORIZON_24H)['yhat_upper'].values
    
    # --- PLOT 1: Actual vs Predicted (24H) ---
    plt.figure(figsize=(12, 6))
    plt.plot(t_true, y_true[:, 0], 'k-', label='Actual CPU', alpha=0.3)
    plt.plot(t_true, y_pred[:, 0], 'r--', label='LSTM Predicted (Wavelet-Enhanced)', linewidth=2)
    plt.plot(t_true, p_pred, 'g:', label='Prophet Trend-Seasonality', alpha=0.8)
    plt.fill_between(t_true, p_low, p_high, color='green', alpha=0.1, label='Prophet Conf. Interval')
    
    plt.title(f"Cluster {cluster_id} Forecast: 24-Hour Horizon (CPU Usage)")
    plt.xlabel("Time")
    plt.ylabel("CPU Utilization (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_path = os.path.join(PLOT_DIR, f"cluster_{cluster_id}_24h_forecast.png")
    plt.savefig(plot_path, dpi=150)
    print(f"  [OK] 24h Plot -> {plot_path}")
    
    # --- PLOT 2: Memory Forecast ---
    plt.figure(figsize=(12, 6))
    plt.plot(t_true, y_true[:, 1], 'b-', label='Actual Memory', alpha=0.3)
    plt.plot(t_true, y_pred[:, 1], 'm--', label='LSTM Predicted Memory', linewidth=2)
    plt.title(f"Cluster {cluster_id} Forecast: 24-Hour Horizon (Memory Usage)")
    plt.xlabel("Time")
    plt.ylabel("Memory Utilization (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_path = os.path.join(PLOT_DIR, f"cluster_{cluster_id}_memory_forecast.png")
    plt.savefig(plot_path, dpi=150)
    print(f"  [OK] Memory Plot -> {plot_path}")
    
    # --- TABLE SAMPLE ---
    sample_df = pd.DataFrame({
        'timestamp': t_true[:10],
        'actual_cpu': y_true[:10, 0],
        'predicted_cpu': y_pred[:10, 0],
        'actual_mem': y_true[:10, 1],
        'predicted_mem': y_pred[:10, 1]
    }).round(2)
    
    print(f"\nSample Prediction Table (Cluster {cluster_id}):")
    print(sample_df.to_string(index=False))

def main():
    print("=" * 70)
    print("Stage 2 Demo: Generating Visualizations")
    print("=" * 70)
    
    # Load metadata
    traces_path = os.path.join(DATA_DIR, "combined_traces.csv")
    labels_path = os.path.join(MODEL_DIR, "cluster_labels.csv")
    
    df_traces = pd.read_csv(traces_path)
    df_labels = pd.read_csv(labels_path)
    df_merged = pd.merge(df_traces, df_labels[['provider', 'vm_id', 'cluster']], on=['provider', 'vm_id'])
    
    # Generate for first 2 clusters
    for c in [0, 1]:
        print(f"\nDemo for Cluster {c}...")
        model, p_model, scaler = load_models_for_cluster(c)
        if model and p_model and scaler:
            df_cluster = df_merged[df_merged['cluster'] == c]
            plot_forecast_demo(c, df_cluster, model, p_model, scaler)
        else:
            print(f"  Models or scaler not found for cluster {c}. Skipping.")

if __name__ == "__main__":
    main()
