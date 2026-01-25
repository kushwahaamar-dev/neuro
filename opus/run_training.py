#!/usr/bin/env python3
"""
Local Training Script for NeuroTrack
Runs on Mac with MPS (Apple Silicon GPU)
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Add project root
sys.path.insert(0, str(Path(__file__).parent))

from models.eegnet import EEGNet, EEGNetAttention
from models.ctnet import CTNet
from models.deepconv import ShallowConvNet

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_data():
    """Load all training data."""
    data_dir = Path("/Users/amar/Codes/Neurotrack/[Public] Dataset + Challenge Statement/Dataset/Training")
    
    X_list = []
    y_list = []
    
    # Label mapping
    label_map = {
        'left_hand': 0,
        'right_hand': 1,
        'both_hands': 2,
        'both_feet': 3
    }
    
    # Load all training files
    x_files = sorted(data_dir.glob("X_train_*.npy"), key=lambda x: int(x.stem.split('_')[-1]))
    
    print(f"Found {len(x_files)} training files")
    
    for x_file in x_files:
        pid = x_file.stem.split('_')[-1]
        y_file = data_dir / f"y_train_{pid}.npy"
        
        X = np.load(x_file)
        y_raw = np.load(y_file, allow_pickle=True)
        
        # Parse labels
        y = []
        for label in y_raw:
            if hasattr(label, 'limb'):
                limb_str = str(label.limb)
            elif isinstance(label, (tuple, np.void)):
                limb_str = str(label[0])
            else:
                limb_str = str(label)
            y.append(label_map[limb_str])
        
        X_list.append(X)
        y_list.append(np.array(y))
    
    X = np.concatenate(X_list, axis=0).astype(np.float32)
    y = np.concatenate(y_list, axis=0)
    
    # Normalize per sample per channel
    mean = X.mean(axis=2, keepdims=True)
    std = X.std(axis=2, keepdims=True) + 1e-8
    X = (X - mean) / std
    
    return X, y

def train_model(model, train_loader, val_loader, device, epochs=50, model_name="Model"):
    """Train a single model."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_acc = 0
    best_state = None
    
    pbar = tqdm(range(epochs), desc=f"Training {model_name}")
    
    for epoch in pbar:
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += batch_y.size(0)
            train_correct += predicted.eq(batch_y).sum().item()
        
        scheduler.step()
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_x)
                _, predicted = outputs.max(1)
                val_total += batch_y.size(0)
                val_correct += predicted.eq(batch_y).sum().item()
        
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        
        pbar.set_postfix({
            'train_acc': f'{train_acc:.1f}%',
            'val_acc': f'{val_acc:.1f}%'
        })
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = model.state_dict().copy()
    
    # Restore best
    if best_state:
        model.load_state_dict(best_state)
    
    return model, best_acc

def main():
    print("=" * 60)
    print("  NeuroTrack Local Training")
    print("=" * 60)
    
    set_seed(42)
    
    # Device
    if torch.backends.mps.is_available():
        device = 'mps'
        print("Using Apple MPS (Metal)")
    elif torch.cuda.is_available():
        device = 'cuda'
        print("Using CUDA")
    else:
        device = 'cpu'
        print("Using CPU")
    
    # Load data
    print("\nLoading data...")
    X, y = load_data()
    print(f"Data shape: X={X.shape}, y={y.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Create loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.LongTensor(y_val)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    n_channels = X.shape[1]  # 64
    n_timepoints = X.shape[2]  # 656
    n_classes = len(np.unique(y))  # 4
    
    # Models to train
    models_to_train = [
        ("EEGNet", EEGNet(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)),
        ("EEGNet-Attention", EEGNetAttention(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)),
        ("ShallowConvNet", ShallowConvNet(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)),
        ("CTNet", CTNet(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)),
    ]
    
    results = {}
    trained_models = []
    
    print("\n" + "=" * 60)
    print("  Training Models")
    print("=" * 60)
    
    for name, model in models_to_train:
        print(f"\n--- {name} ---")
        params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {params:,}")
        
        try:
            trained_model, best_acc = train_model(
                model, train_loader, val_loader, device,
                epochs=50, model_name=name
            )
            results[name] = best_acc
            trained_models.append((name, trained_model))
            print(f"Best Accuracy: {best_acc:.2f}%")
            
            # Save checkpoint
            checkpoint_dir = Path(__file__).parent / "checkpoints"
            checkpoint_dir.mkdir(exist_ok=True)
            torch.save(trained_model.state_dict(), checkpoint_dir / f"{name.lower().replace('-', '_')}_best.pt")
            
        except Exception as e:
            print(f"Error training {name}: {e}")
            results[name] = 0
    
    # Ensemble prediction
    print("\n" + "=" * 60)
    print("  Ensemble Evaluation")
    print("=" * 60)
    
    if trained_models:
        all_probs = []
        
        for name, model in trained_models:
            model.eval()
            probs = []
            with torch.no_grad():
                for batch_x, _ in val_loader:
                    batch_x = batch_x.to(device)
                    outputs = model(batch_x)
                    probs.append(torch.softmax(outputs, dim=1).cpu().numpy())
            all_probs.append(np.concatenate(probs, axis=0))
        
        # Average probabilities
        avg_probs = np.mean(all_probs, axis=0)
        ensemble_preds = np.argmax(avg_probs, axis=1)
        ensemble_acc = accuracy_score(y_val, ensemble_preds) * 100
        
        print(f"\nEnsemble Accuracy: {ensemble_acc:.2f}%")
        results['Ensemble'] = ensemble_acc
    
    # Summary
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    
    for name, acc in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {name:20s}: {acc:.2f}%")
    
    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)

if __name__ == '__main__':
    main()
