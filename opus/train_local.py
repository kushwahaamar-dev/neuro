#!/usr/bin/env python3
"""
Simple Local Training - Run this directly in terminal:
    cd /Users/amar/Codes/Neurotrack/opus
    python3 train_local.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import sys
sys.path.insert(0, str(Path(__file__).parent))

from models.eegnet import EEGNet, EEGNetAttention
from models.ctnet import CTNet
from models.deepconv import ShallowConvNet

# Seed
np.random.seed(42)
torch.manual_seed(42)

# Device
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Device: {device}")

# Load data
print("Loading data...")
data_dir = Path("/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Training")
label_map = {'left_hand': 0, 'right_hand': 1, 'both_hands': 2, 'both_feet': 3}

X_list, y_list = [], []
for x_file in sorted(data_dir.glob("X_train_*.npy"), key=lambda x: int(x.stem.split('_')[-1])):
    pid = x_file.stem.split('_')[-1]
    X = np.load(x_file)
    y_raw = np.load(data_dir / f"y_train_{pid}.npy", allow_pickle=True)
    y = [label_map[str(l[0]) if hasattr(l, '__getitem__') else str(l.limb)] for l in y_raw]
    X_list.append(X)
    y_list.append(np.array(y))

X = np.concatenate(X_list).astype(np.float32)
y = np.concatenate(y_list)

# Normalize
X = (X - X.mean(axis=2, keepdims=True)) / (X.std(axis=2, keepdims=True) + 1e-8)

print(f"Data: {X.shape}, Classes: {np.bincount(y)}")

# Split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)), batch_size=32)

print(f"Train: {len(X_train)}, Val: {len(X_val)}")

def train_model(model, name, epochs=50):
    model = model.to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    best_acc = 0
    
    print(f"\n=== {name} ({sum(p.numel() for p in model.parameters()):,} params) ===")
    
    for epoch in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        
        model.eval()
        correct = sum((model(bx.to(device)).argmax(1) == by.to(device)).sum().item() for bx, by in val_loader)
        acc = 100 * correct / len(X_val)
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), f"checkpoints/{name.lower().replace('-','_')}.pt")
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: {acc:.2f}% (best: {best_acc:.2f}%)")
    
    print(f"  BEST: {best_acc:.2f}%")
    return model, best_acc

# Create checkpoints dir
Path("checkpoints").mkdir(exist_ok=True)

# Train models
results = {}
models_trained = []

for name, model in [
    ("EEGNet", EEGNet(64, 656, 4)),
    ("EEGNet-Attention", EEGNetAttention(64, 656, 4)),
    ("ShallowConvNet", ShallowConvNet(64, 656, 4)),
    ("CTNet", CTNet(64, 656, 4)),
]:
    try:
        m, acc = train_model(model, name, epochs=50)
        results[name] = acc
        models_trained.append((name, m))
    except Exception as e:
        print(f"Error: {e}")

# Ensemble
print("\n=== ENSEMBLE ===")
all_probs = []
for name, m in models_trained:
    m.eval()
    with torch.no_grad():
        probs = torch.cat([torch.softmax(m(bx.to(device)), 1) for bx, _ in val_loader]).cpu().numpy()
    all_probs.append(probs)

ensemble_pred = np.argmax(np.mean(all_probs, axis=0), axis=1)
ensemble_acc = 100 * accuracy_score(y_val, ensemble_pred)
print(f"Ensemble: {ensemble_acc:.2f}%")

print("\n=== FINAL RESULTS ===")
for n, a in sorted(results.items(), key=lambda x: -x[1]):
    print(f"  {n}: {a:.2f}%")
print(f"  Ensemble: {ensemble_acc:.2f}%")
print("\nDone! Checkpoints saved in ./checkpoints/")
