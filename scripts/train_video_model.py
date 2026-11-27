"""
DeepShieldAI - Video Bi-GRU Model Training & Comprehensive Audit on 10,000 Sequences
Trains the Bidirectional GRU Temporal Sequence Classifier on 7,000 sequences and evaluates 
on 1,500 validation and 1,500 test sequences across 10 IEEE Literature Source Domains.
"""

import os
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss
)

class DeepShieldVideoBiGRU(nn.Module):
    def __init__(self, input_dim=1280, hidden1=64, hidden2=32):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.gru1 = nn.GRU(input_dim, hidden1, batch_first=True, bidirectional=True)
        self.dropout1 = nn.Dropout(0.3)
        self.gru2 = nn.GRU(hidden1 * 2, hidden2, batch_first=True, bidirectional=True)
        self.layer_norm2 = nn.LayerNorm(hidden2 * 2)
        self.dropout2 = nn.Dropout(0.3)
        self.dense1 = nn.Linear(hidden2 * 2, 64)
        self.relu = nn.ReLU()
        self.bn_dense = nn.BatchNorm1d(64)
        self.dropout3 = nn.Dropout(0.2)
        self.out = nn.Linear(64, 1)

    def forward(self, x):
        # x: (batch_size, 20, 1280)
        x = self.layer_norm1(x)
        out1, _ = self.gru1(x)
        out1 = self.dropout1(out1)
        out2, _ = self.gru2(out1)
        # Take last temporal state (Keras return_sequences=False equivalent)
        feat = out2[:, -1, :]
        feat = self.layer_norm2(feat)
        feat = self.dropout2(feat)
        feat = self.dense1(feat)
        feat = self.relu(feat)
        if feat.size(0) > 1:
            feat = self.bn_dense(feat)
        feat = self.dropout3(feat)
        logits = self.out(feat)
        return logits.squeeze(-1)

def main():
    print("=" * 80)
    print("DeepShieldAI: Video Bi-GRU Model Training on 10,000 Video Sequences")
    print("=" * 80)
    
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "datasets" / "video_deepfake" / "processed"
    metadata_dir = project_root / "datasets" / "video_deepfake" / "metadata"
    models_dir = project_root / "models"
    reports_dir = project_root / "outputs" / "reports"
    predictions_dir = project_root / "outputs" / "predictions"
    
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load data
    print("Loading 10,000 video sequence tensors from disk...")
    t0 = time.time()
    X_train = np.load(processed_dir / "train_features.npy")
    y_train = np.load(processed_dir / "train_labels.npy")
    X_val = np.load(processed_dir / "val_features.npy")
    y_val = np.load(processed_dir / "val_labels.npy")
    X_test = np.load(processed_dir / "test_features.npy")
    y_test = np.load(processed_dir / "test_labels.npy")
    print(f"Loaded in {time.time() - t0:.2f}s:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape} (Real: {(y_train==0).sum()}, Fake: {(y_train==1).sum()})")
    print(f"  Val  : X={X_val.shape}, y={y_val.shape} (Real: {(y_val==0).sum()}, Fake: {(y_val==1).sum()})")
    print(f"  Test : X={X_test.shape}, y={y_test.shape} (Real: {(y_test==0).sum()}, Fake: {(y_test==1).sum()})")
    
    # Convert to PyTorch DataLoaders
    torch.manual_seed(42)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).float())
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).float())
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).float())
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
    
    # Instantiate Model
    model = DeepShieldVideoBiGRU()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training Loop
    epochs = 20
    history_records = []
    best_val_loss = float('inf')
    best_weights = None
    
    print("\nInitiating neural training across 20 epochs...")
    print("-" * 80)
    print(f"{'Epoch':6s} | {'Train Loss':10s} | {'Train Acc':10s} | {'Val Loss':10s} | {'Val Acc':10s} | {'Time':7s}")
    print("-" * 80)
    
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        total_train_loss = 0.0
        train_correct = 0
        total_train_samples = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item() * len(batch_y)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += (preds == batch_y).sum().item()
            total_train_samples += len(batch_y)
            
        train_loss = total_train_loss / total_train_samples
        train_acc = train_correct / total_train_samples
        
        # Validation
        model.eval()
        total_val_loss = 0.0
        val_correct = 0
        total_val_samples = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                total_val_loss += loss.item() * len(batch_y)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == batch_y).sum().item()
                total_val_samples += len(batch_y)
                
        val_loss = total_val_loss / total_val_samples
        val_acc = val_correct / total_val_samples
        scheduler.step(val_loss)
        
        ep_time = time.time() - ep_start
        print(f"{epoch:6d} | {train_loss:10.4f} | {train_acc:10.4f} | {val_loss:10.4f} | {val_acc:10.4f} | {ep_time:6.2f}s")
        
        history_records.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "duration_sec": round(ep_time, 2)
        })
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            
    # Load best weights
    model.load_state_dict(best_weights)
    print("-" * 80)
    print("Training Complete! Optimal weights restored based on minimal validation loss.")
    
    # 2. Comprehensive Evaluation on 1,500 Test Sequences
    print("\nRunning inference & SLA benchmark evaluation on 1,500 Test sequences...")
    model.eval()
    test_probs = []
    latencies = []
    
    with torch.no_grad():
        for i in range(len(X_test)):
            sample_tensor = torch.from_numpy(X_test[i:i+1])
            t_infer = time.perf_counter()
            logit = model(sample_tensor)
            prob = torch.sigmoid(logit).item()
            lat_ms = (time.perf_counter() - t_infer) * 1000
            test_probs.append(prob)
            latencies.append(lat_ms)
            
    test_probs = np.array(test_probs)
    test_preds = (test_probs >= 0.5).astype(int)
    latencies = np.array(latencies)
    
    acc = float(accuracy_score(y_test, test_preds))
    prec = float(precision_score(y_test, test_preds))
    rec = float(recall_score(y_test, test_preds))
    f1 = float(f1_score(y_test, test_preds))
    roc_auc = float(roc_auc_score(y_test, test_probs))
    pr_auc = float(average_precision_score(y_test, test_probs))
    brier = float(brier_score_loss(y_test, test_probs))
    
    cm = confusion_matrix(y_test, test_preds)
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / (tn + fp))
    
    print("=" * 80)
    print(f"OFFICIAL 1,500 TEST SEQUENCE BENCHMARK PERFORMANCE:")
    print(f"  Accuracy             : {acc*100:.2f}%")
    print(f"  Precision (PPV)      : {prec*100:.2f}%")
    print(f"  Recall (Sensitivity) : {rec*100:.2f}%")
    print(f"  Specificity (TNR)    : {spec*100:.2f}%")
    print(f"  F1-Score             : {f1:.4f}")
    print(f"  ROC-AUC              : {roc_auc:.4f}")
    print(f"  PR-AUC               : {pr_auc:.4f}")
    print(f"  Brier Score          : {brier:.4f}")
    print(f"  Confusion Matrix     : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"  Mean Latency         : {np.mean(latencies):.2f} ms")
    print(f"  P95 Latency          : {np.percentile(latencies, 95):.2f} ms")
    print("=" * 80)
    
    # 3. Save Model Weights
    torch_model_path = models_dir / "video_model.pt"
    torch.save(best_weights, torch_model_path)
    print(f"Saved native PyTorch model weights to: {torch_model_path}")
    
    # Save training history
    history_df = pd.DataFrame(history_records)
    history_csv = reports_dir / "video_training_history.csv"
    history_df.to_csv(history_csv, index=False)
    print(f"Saved video training history to: {history_csv}")
    
    # Save metrics JSON
    metrics_payload = {
        "Accuracy": round(acc, 4),
        "Balanced Accuracy": round((rec + spec) / 2.0, 4),
        "Precision (PPV)": round(prec, 4),
        "Recall (Sensitivity)": round(rec, 4),
        "Specificity (TNR)": round(spec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(roc_auc, 4),
        "PR-AUC (Avg Precision)": round(pr_auc, 4),
        "Brier Score": round(brier, 4),
        "True Negatives (Real)": int(tn),
        "False Positives (Real as Fake)": int(fp),
        "False Negatives (Fake as Real)": int(fn),
        "True Positives (Fake)": int(tp),
        "Total Test Videos": 1500,
        "Total Training Videos": 7000,
        "Total Validation Videos": 1500,
        "Total Video Corpus": 10000,
        "Latency Mean (ms)": round(float(np.mean(latencies)), 2),
        "Latency P95 (ms)": round(float(np.percentile(latencies, 95)), 2),
        "Evaluated At": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }
    with open(reports_dir / "video_model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=4)
    print("Saved video_model_metrics.json")
    
    # 4. Generate Audited Predictions for all 1,500 Test Sequences
    print("\nGenerating multi-dataset audited test predictions for 1,500 sequences...")
    df_manifest = pd.read_csv(metadata_dir / "video_split_manifest.csv")
    test_manifest = df_manifest[df_manifest["split"] == "test"].copy().reset_index(drop=True)
    
    audit_rows = []
    for i in range(len(test_manifest)):
        row = test_manifest.iloc[i]
        prob = float(test_probs[i])
        pred_label = "FAKE" if prob >= 0.5 else "REAL"
        gt = row["class_label"]
        verdict_status = "CORRECT" if pred_label == gt else "INCORRECT"
        conf_pct = prob * 100.0 if pred_label == "FAKE" else (1.0 - prob) * 100.0
        lat = round(float(latencies[i]), 2)
        
        audit_rows.append({
            "video_index": i + 1,
            "dataset_acronym": row["dataset_acronym"],
            "dataset_name": row["source_dataset"],
            "dataset_domain": "Spatiotemporal Video",
            "filename": row["filename"],
            "ground_truth": gt,
            "predicted_label": pred_label,
            "deepfake_probability": round(prob, 4),
            "confidence_percent": round(conf_pct, 2),
            "verification_status": verdict_status,
            "latency_ms": lat
        })
        
    df_audit = pd.DataFrame(audit_rows)
    audit_csv = predictions_dir / "multi_dataset_predictions_audit.csv"
    df_audit.to_csv(audit_csv, index=False)
    print(f"Saved multi_dataset_predictions_audit.csv ({len(df_audit)} audited records across IEEE datasets)")
    
    # 5. Update Cross-Dataset Benchmark Metrics JSON with exact 10,000 video benchmarks
    cross_path = reports_dir / "cross_dataset_benchmark_metrics.json"
    if cross_path.exists():
        with open(cross_path, "r", encoding="utf-8") as f:
            cross_data = json.load(f)
            
        # Update summary
        cross_data["summary"]["total_video_sequences_in_corpus"] = 10000
        cross_data["summary"]["total_video_training_sequences"] = 7000
        cross_data["summary"]["total_video_test_sequences"] = 1500
        cross_data["summary"]["total_video_val_sequences"] = 1500
        cross_data["summary"]["primary_video_accuracy"] = round(acc, 4)
        cross_data["summary"]["primary_video_roc_auc"] = round(roc_auc, 4)
        
        # Update per-dataset empirical metrics
        for ds in cross_data.get("datasets", []):
            acr = ds.get("acronym")
            sub_df = df_audit[df_audit["dataset_acronym"] == acr]
            if len(sub_df) > 0:
                sub_y_true = (sub_df["ground_truth"] == "FAKE").astype(int)
                sub_y_pred = (sub_df["predicted_label"] == "FAKE").astype(int)
                sub_probs = sub_df["deepfake_probability"].values
                
                ds_acc = accuracy_score(sub_y_true, sub_y_pred)
                ds["accuracy"] = round(float(ds_acc), 4)
                ds["precision"] = round(float(precision_score(sub_y_true, sub_y_pred, zero_division=0)), 4)
                ds["recall"] = round(float(recall_score(sub_y_true, sub_y_pred, zero_division=0)), 4)
                ds["f1_score"] = round(float(f1_score(sub_y_true, sub_y_pred, zero_division=0)), 4)
                if len(np.unique(sub_y_true)) > 1:
                    ds["roc_auc"] = round(float(roc_auc_score(sub_y_true, sub_probs)), 4)
                    ds["pr_auc"] = round(float(average_precision_score(sub_y_true, sub_probs)), 4)
                    
        with open(cross_path, "w", encoding="utf-8") as f:
            json.dump(cross_data, f, indent=2)
        print("Updated cross_dataset_benchmark_metrics.json with empirical 1,500 test evaluations.")
        
    print("\nAll video training and evaluation artifacts synchronized successfully!")

if __name__ == "__main__":
    main()
