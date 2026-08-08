import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
PLOT_DIR = os.path.join(PROJECT_DIR, "plots")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
V2_MODEL_DIR = os.path.join(MODEL_DIR, "v2")

sys.path.append(SRC_DIR)

from train_forecasting import WaveletLSTM, load_data, wavelet_denoise, PRED_LEN, SEQ_LEN, _make_loaders, device, TRAIN_FRAC, VAL_FRAC

def plot_xgboost():
    print("Generating XGBoost plots...")
    
    pricing_model_path = os.path.join(MODEL_DIR, "xgboost_cost_model.pkl")
    if os.path.exists(pricing_model_path):
        data = joblib.load(pricing_model_path)
        model = data["model"]
        cols = data["feature_cols"]
        importances = model.feature_importances_
        
        plt.figure(figsize=(10, 6))
        indices = np.argsort(importances)
        plt.barh(range(len(indices)), importances[indices], color='#4C72B0')
        plt.yticks(range(len(indices)), [cols[i] for i in indices], fontsize=12)
        plt.title('XGBoost Pricing Regressor - Feature Importance', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score', fontsize=12)
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "xgboost_pricing_importance.png"), dpi=200)
        plt.close()

    clf_path = os.path.join(MODEL_DIR, "xgboost_savings_model.pkl")
    if os.path.exists(clf_path):
        data = joblib.load(clf_path)
        model = data["model"]
        cols = data["feature_cols"]
        importances = model.feature_importances_
        
        plt.figure(figsize=(10, 6))
        indices = np.argsort(importances)
        plt.barh(range(len(indices)), importances[indices], color='#C44E52')
        plt.yticks(range(len(indices)), [cols[i] for i in indices], fontsize=12)
        plt.title('XGBoost Over-Prov Classifier - Feature Importance', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score', fontsize=12)
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "xgboost_classification_importance.png"), dpi=200)
        plt.close()

    report_path = os.path.join(MODEL_DIR, "xgboost_cost_report.csv")
    if os.path.exists(report_path):
        df = pd.read_csv(report_path)
        plt.figure(figsize=(12, 6))
        x = np.arange(len(df['cluster']))
        width = 0.35
        
        plt.bar(x - width/2, df['total_current_hr'], width, label='Current Cost/hr', color='#7F8E9E')
        plt.bar(x + width/2, df['total_rec_hr'], width, label='Optimized Cost/hr', color='#55A868')
        
        plt.xticks(x, [f"Cluster {c}" for c in df['cluster']], fontsize=12)
        plt.ylabel('Cost per hour ($)', fontsize=12)
        plt.title('Current vs Optimized Cloud Costs per Cluster', fontsize=14, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, "xgboost_cost_savings.png"), dpi=200)
        plt.close()
        
def plot_forecasting():
    print("Generating Forecasting plots...")
    
    # Cluster 3 has the best metrics (Lowest RMSE, 98% Acc10)
    c = 3
    df_all, clusters = load_data()
    if c not in clusters:
        print(f"Cluster {c} not found")
        return
        
    df_c = df_all[df_all["cluster"] == c].copy().reset_index(drop=True)
    
    cpu_arr = df_c["cpu_usage_pct"].values.astype(np.float64)
    mem_arr = df_c["memory_usage_pct"].values.astype(np.float64)
    
    cpu_sm = wavelet_denoise(cpu_arr)
    mem_sm = wavelet_denoise(mem_arr)
    
    raw = np.stack([cpu_sm, mem_sm], axis=1)
    
    scaler_path = os.path.join(V2_MODEL_DIR, f"scaler_cluster_{c}.pkl")
    if not os.path.exists(scaler_path):
        print("Scaler not found.")
        return
        
    scaler = joblib.load(scaler_path)
    scaled = scaler.transform(raw)
    
    # We will pick a valid test slice directly from the unpadded overall cluster data
    n = len(scaled)
    train_end = int(n * TRAIN_FRAC)
    val_end   = train_end + int(n * VAL_FRAC)
    
    # Pick an index exactly in the middle of the test set
    idx = val_end + (n - val_end) // 2
    
    # Ensure we don't go out of bounds
    if idx + SEQ_LEN + PRED_LEN > n:
        idx = n - (SEQ_LEN + PRED_LEN)
        
    x_input = scaled[idx : idx + SEQ_LEN]
    y_true  = scaled[idx + SEQ_LEN : idx + SEQ_LEN + PRED_LEN]
    date_slice = df_c.iloc[idx + SEQ_LEN : idx + SEQ_LEN + PRED_LEN]
    
    # LSTM Inference
    lstm_path = os.path.join(V2_MODEL_DIR, f"lstm_cluster_{c}_best.pt")
    model = WaveletLSTM(pred_len=PRED_LEN).to(device)
    model.load_state_dict(torch.load(lstm_path, map_location=device))
    model.eval()
    
    bx = torch.tensor(x_input, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        preds = model(bx).cpu().numpy()[0]
        
    preds_inv = scaler.inverse_transform(preds)
    trues_inv = scaler.inverse_transform(y_true)
    
    # Prophet Inference (CPU only for now)
    prophet_cpu_path = os.path.join(V2_MODEL_DIR, f"prophet_cpu_cluster_{c}.pkl")
    p_model = joblib.load(prophet_cpu_path)
    df_p = pd.DataFrame({"ds": pd.to_datetime(date_slice["timestamp"])})
    fc_cpu = p_model.predict(df_p)
    prophet_preds_cpu = fc_cpu["yhat"].values
    
    # Clean up predictions to avoid bounds
    lstm_cpu_clean = np.clip(preds_inv[:, 0], 0, 100)
    lstm_mem_clean = np.clip(preds_inv[:, 1], 0, 100)
    prophet_cpu_clean = np.clip(prophet_preds_cpu, 0, 100)
    actual_cpu = trues_inv[:, 0]
    actual_mem = trues_inv[:, 1]
    
    t_axis = np.arange(PRED_LEN)
    
    # Plot CPU
    plt.figure(figsize=(12, 6))
    plt.plot(t_axis, actual_cpu, label='Actual CPU', color='black', linewidth=2.5, marker='o', markersize=4)
    plt.plot(t_axis, lstm_cpu_clean, label='Wavelet-LSTM Forecast', color='#4C72B0', linewidth=2.5)
    plt.plot(t_axis, prophet_cpu_clean, label='Prophet Forecast', color='#DD8452', linewidth=2.5)
    plt.title(f'6-Hour CPU Forecast Comparison (Cluster {c})', fontsize=14, fontweight='bold')
    plt.xlabel('Time Step (5 min/step)', fontsize=12)
    plt.ylabel('CPU Usage (%)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"forecasting_v2_cluster_{c}.png"), dpi=200)
    plt.close()
    
    # Clean up old prophet plot file if it exists so we only have one unified forecast plot
    old_prophet_plot = os.path.join(PLOT_DIR, f"prophet_v2_cluster_{c}.png")
    if os.path.exists(old_prophet_plot):
        os.remove(old_prophet_plot)

if __name__ == "__main__":
    os.makedirs(PLOT_DIR, exist_ok=True)
    plot_xgboost()
    plot_forecasting()
    print("All plots generated cleanly in", PLOT_DIR)
