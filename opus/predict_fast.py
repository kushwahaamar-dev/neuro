#!/usr/bin/env python3
"""
Fast Prediction Script - Quick Results for Testing

Uses a single EEGNet model with minimal epochs for fast turnaround.
For competition, use train_ultimate.py for best results.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from utils.data_loader import EEGDataLoader, LabelEncoder
from utils.preprocessing import EEGPreprocessor
from models.eegnet import EEGNet


def main():
    print("=" * 60)
    print("FAST PREDICTION PIPELINE")
    print("=" * 60)
    
    # Device
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f"Device: {device}")
    
    # Paths
    project_root = Path(__file__).parent
    data_root = project_root.parent / '[Public] Dataset + Challenge Statement' / 'Dataset'
    output_dir = project_root / 'predictions'
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    print("\nLoading training data...")
    loader = EEGDataLoader(data_root, task='primary', load_baseline=False)
    X_train, y_train, _ = loader.get_combined_training_data(encode_labels=True)
    print(f"Training data: {X_train.shape}")
    
    # Preprocess
    print("Preprocessing...")
    preprocessor = EEGPreprocessor()
    X_train_proc = preprocessor.process(X_train)
    
    # Model setup
    n_channels = X_train.shape[1]
    n_timepoints = X_train.shape[2]
    n_classes = 4
    
    print(f"\nTraining EEGNet ({n_channels} channels, {n_timepoints} timepoints)...")
    model = EEGNet(n_channels, n_timepoints, n_classes).to(device)
    
    # Simple training
    dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train_proc),
        torch.LongTensor(y_train)
    )
    train_loader = torch.utils.data.DataLoader(
        dataset, batch_size=64, shuffle=True, num_workers=0
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    epochs = 20
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
        
        if (epoch + 1) % 5 == 0:
            acc = 100 * correct / total
            print(f"  Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.1f}%")
    
    print("\nTraining complete!")
    
    # Load evaluation data and predict
    print("\nLoading evaluation data...")
    eval_data = loader.load_evaluation_data()
    print(f"Evaluation participants: {len(eval_data)}")
    
    label_encoder = LabelEncoder('primary')
    
    print("\nGenerating predictions...")
    model.eval()
    
    for pid in tqdm(sorted(eval_data.keys()), desc="Predicting"):
        X_eval = eval_data[pid].X
        X_eval_proc = preprocessor.process(X_eval)
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_eval_proc).to(device)
            logits = model(X_tensor)
            probs = F.softmax(logits, dim=1)
            pred_indices = torch.argmax(probs, dim=1).cpu().numpy()
        
        # Decode to string labels
        pred_labels = label_encoder.decode(pred_indices)
        
        # Save
        output_file = output_dir / f'y_pred_{pid}.npy'
        np.save(output_file, pred_labels)
    
    # Summary
    print("\n" + "=" * 60)
    print("PREDICTIONS COMPLETE!")
    print("=" * 60)
    
    pred_files = list(output_dir.glob('y_pred_*.npy'))
    print(f"\nGenerated {len(pred_files)} prediction files:")
    
    for f in sorted(pred_files):
        arr = np.load(f, allow_pickle=True)
        unique, counts = np.unique(arr, return_counts=True)
        dist = dict(zip(unique, counts))
        print(f"  {f.name}: {len(arr)} predictions - {dist}")
    
    print(f"\nOutput directory: {output_dir}")
    print("\nTo submit: zip all y_pred_*.npy files")


if __name__ == '__main__':
    main()
