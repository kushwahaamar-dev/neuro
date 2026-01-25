#!/usr/bin/env python3
"""
OPTIMIZED Training - Uses existing checkpoints + adds new models
================================================================
- Loads already trained: EEGNet, EEGNet-Attention, ShallowConvNet, CTNet
- Trains NEW: ATCNet, EEGConformer
- Adds: CSP+SVM (gold standard)
- Creates: Hybrid ensemble

Target: 80%+ in ~20 minutes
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
from scipy import signal
import sys
sys.path.insert(0, str(Path(__file__).parent))

from models.eegnet import EEGNet, EEGNetAttention
from models.deepconv import ShallowConvNet
from models.ctnet import CTNet
from models.advanced import ATCNet, EEGConformer

def bandpass_filter(data, lowcut, highcut, fs=160, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, data, axis=-1)

def augment_batch(X, y):
    batch_size = X.shape[0]
    X_aug = X.clone()
    for i in range(batch_size):
        if np.random.random() < 0.5:
            aug_type = np.random.randint(4)
            if aug_type == 0:
                X_aug[i] = X_aug[i] + torch.randn_like(X_aug[i]) * 0.1
            elif aug_type == 1:
                X_aug[i] = torch.roll(X_aug[i], shifts=np.random.randint(-30, 30), dims=-1)
            elif aug_type == 2:
                channels = np.random.choice(64, np.random.randint(1, 5), replace=False)
                X_aug[i, channels, :] = 0
            elif aug_type == 3:
                X_aug[i] = X_aug[i] * np.random.uniform(0.8, 1.2)
    return X_aug, y

class CSPExtractor:
    def __init__(self, n_components=6):
        self.n_components = n_components
        self.filters = {}
    
    def fit(self, X, y):
        classes = np.unique(y)
        for i, c1 in enumerate(classes):
            for c2 in classes[i+1:]:
                X1, X2 = X[y == c1], X[y == c2]
                cov1 = np.mean([np.cov(x) for x in X1], axis=0)
                cov2 = np.mean([np.cov(x) for x in X2], axis=0)
                eigvals, eigvecs = np.linalg.eigh(np.linalg.inv(cov1 + cov2) @ cov1)
                idx = np.argsort(eigvals)
                n = self.n_components // 2
                self.filters[(c1, c2)] = eigvecs[:, np.concatenate([idx[:n], idx[-n:]])]
        return self
    
    def transform(self, X):
        features = []
        for key, W in self.filters.items():
            X_filtered = np.array([W.T @ x for x in X])
            features.append(np.log(np.var(X_filtered, axis=2) + 1e-10))
        return np.concatenate(features, axis=1)

def train_model(model, train_loader, val_loader, device, epochs, model_name):
    model = model.to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, epochs=epochs, steps_per_epoch=len(train_loader))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    best_acc = 0
    patience, no_improve = 15, 0
    
    print(f"\n=== Training {model_name} ({sum(p.numel() for p in model.parameters()):,} params) ===")
    
    for epoch in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = augment_batch(bx, by)
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
        
        model.eval()
        correct = 0
        with torch.no_grad():
            for bx, by in val_loader:
                correct += (model(bx.to(device)).argmax(1) == by.to(device)).sum().item()
        acc = 100 * correct / len(val_loader.dataset)
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), f"checkpoints/{model_name.lower().replace('-','_')}_opt.pt")
            no_improve = 0
        else:
            no_improve += 1
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: {acc:.2f}% (best: {best_acc:.2f}%)")
        
        if no_improve >= patience:
            print(f"  Early stop at epoch {epoch+1}")
            break
    
    model.load_state_dict(torch.load(f"checkpoints/{model_name.lower().replace('-','_')}_opt.pt"))
    print(f"  BEST: {best_acc:.2f}%")
    return model, best_acc

def main():
    print("=" * 60)
    print("  OPTIMIZED Training (Using Existing + New Models)")
    print("=" * 60)
    
    np.random.seed(42)
    torch.manual_seed(42)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load data
    print("\nLoading data...")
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
    
    X_raw = np.concatenate(X_list).astype(np.float32)
    y = np.concatenate(y_list)
    
    # Normalize
    X_norm = (X_raw - X_raw.mean(axis=2, keepdims=True)) / (X_raw.std(axis=2, keepdims=True) + 1e-8)
    
    # Broadband filter for some models
    X_bb = bandpass_filter(X_raw, 4, 40, fs=160).astype(np.float32)
    X_bb_norm = (X_bb - X_bb.mean(axis=2, keepdims=True)) / (X_bb.std(axis=2, keepdims=True) + 1e-8)
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(X_norm, y, test_size=0.15, stratify=y, random_state=42)
    X_train_bb, X_val_bb, _, _ = train_test_split(X_bb_norm, y, test_size=0.15, stratify=y, random_state=42)
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    
    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)), batch_size=32)
    train_loader_bb = DataLoader(TensorDataset(torch.FloatTensor(X_train_bb), torch.LongTensor(y_train)), batch_size=32, shuffle=True)
    val_loader_bb = DataLoader(TensorDataset(torch.FloatTensor(X_val_bb), torch.LongTensor(y_val)), batch_size=32)
    
    Path("checkpoints").mkdir(exist_ok=True)
    results = {}
    models_trained = []
    
    # ============================================
    # LOAD EXISTING MODELS (Already trained!)
    # ============================================
    print("\n=== Loading Existing Models ===")
    
    existing_models = [
        ("EEGNet", EEGNet(64, 656, 4), "checkpoints/eegnet.pt", 62.40),
        ("EEGNet-Attention", EEGNetAttention(64, 656, 4), "checkpoints/eegnet_attention.pt", 63.31),
        ("ShallowConvNet", ShallowConvNet(64, 656, 4), "checkpoints/shallowconvnet.pt", 64.21),
        ("CTNet", CTNet(64, 656, 4), "checkpoints/ctnet.pt", 62.22),
    ]
    
    for name, model, path, prev_acc in existing_models:
        if Path(path).exists():
            model.load_state_dict(torch.load(path, map_location=device))
            model.to(device).eval()
            
            # Verify accuracy
            correct = 0
            with torch.no_grad():
                for bx, by in val_loader:
                    correct += (model(bx.to(device)).argmax(1) == by.to(device)).sum().item()
            acc = 100 * correct / len(val_loader.dataset)
            
            print(f"  Loaded {name}: {acc:.2f}% (saved: {prev_acc}%)")
            results[name] = acc
            models_trained.append((name, model))
        else:
            print(f"  {name} checkpoint not found - will train")
    
    # ============================================
    # CSP + SVM (Gold Standard - Fast!)
    # ============================================
    print("\n=== CSP + SVM (Gold Standard) ===")
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    
    csp = CSPExtractor(n_components=8)
    csp.fit(X_train_bb, y_train)
    X_train_csp = csp.transform(X_train_bb)
    X_val_csp = csp.transform(X_val_bb)
    
    scaler = StandardScaler()
    X_train_csp_scaled = scaler.fit_transform(X_train_csp)
    X_val_csp_scaled = scaler.transform(X_val_csp)
    
    svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
    svm.fit(X_train_csp_scaled, y_train)
    csp_svm_acc = 100 * accuracy_score(y_val, svm.predict(X_val_csp_scaled))
    print(f"  CSP+SVM: {csp_svm_acc:.2f}%")
    results['CSP+SVM'] = csp_svm_acc
    
    # ============================================
    # TRAIN NEW MODELS: ATCNet, EEGConformer
    # ============================================
    
    # ATCNet
    atcnet = ATCNet(n_channels=64, n_timepoints=656, n_classes=4)
    m_atc, acc_atc = train_model(atcnet, train_loader, val_loader, device, epochs=80, model_name="ATCNet")
    results['ATCNet'] = acc_atc
    models_trained.append(('ATCNet', m_atc))
    
    # EEGConformer
    conformer = EEGConformer(n_channels=64, n_timepoints=656, n_classes=4)
    m_conf, acc_conf = train_model(conformer, train_loader, val_loader, device, epochs=80, model_name="EEGConformer")
    results['EEGConformer'] = acc_conf
    models_trained.append(('EEGConformer', m_conf))
    
    # ============================================
    # OPTIMIZED ENSEMBLE
    # ============================================
    print("\n=== Optimizing Ensemble Weights ===")
    
    all_probs = []
    for name, m in models_trained:
        m.eval()
        probs = []
        with torch.no_grad():
            for bx, _ in val_loader:
                probs.append(torch.softmax(m(bx.to(device)), 1).cpu().numpy())
        all_probs.append(np.concatenate(probs, axis=0))
    
    best_acc, best_weights = 0, np.ones(len(models_trained)) / len(models_trained)
    for _ in range(300):
        weights = np.random.dirichlet(np.ones(len(models_trained)))
        weighted = sum(w * p for w, p in zip(weights, all_probs))
        acc = accuracy_score(y_val, np.argmax(weighted, axis=1))
        if acc > best_acc:
            best_acc, best_weights = acc, weights
    
    print(f"  Weights: {dict(zip([n for n, _ in models_trained], best_weights.round(2)))}")
    print(f"  DL Ensemble: {100*best_acc:.2f}%")
    results['DL Ensemble'] = best_acc * 100
    
    # ============================================
    # HYBRID ENSEMBLE (CSP + DL)
    # ============================================
    print("\n=== Hybrid Ensemble (CSP + DL) ===")
    
    csp_probs = svm.predict_proba(X_val_csp_scaled)
    dl_ensemble = sum(w * p for w, p in zip(best_weights, all_probs))
    
    best_hybrid_acc, best_csp_w = 0, 0.3
    for csp_w in np.arange(0.1, 0.6, 0.05):
        hybrid = csp_w * csp_probs + (1 - csp_w) * dl_ensemble
        acc = accuracy_score(y_val, np.argmax(hybrid, axis=1))
        if acc > best_hybrid_acc:
            best_hybrid_acc, best_csp_w = acc, csp_w
    
    print(f"  CSP weight: {best_csp_w:.2f}")
    print(f"  Hybrid: {100*best_hybrid_acc:.2f}%")
    results['Hybrid (CSP+DL)'] = best_hybrid_acc * 100
    
    # ============================================
    # FINAL RESULTS
    # ============================================
    print("\n" + "=" * 60)
    print("  FINAL RESULTS")
    print("=" * 60)
    
    for name, acc in sorted(results.items(), key=lambda x: -x[1]):
        marker = " <-- BEST" if acc == max(results.values()) else ""
        print(f"  {name:20s}: {acc:.2f}%{marker}")
    
    best_result = max(results.values())
    print(f"\n  {'='*40}")
    print(f"  BEST ACCURACY: {best_result:.2f}%")
    print(f"  {'='*40}")
    
    if best_result >= 80:
        print("\n  🎯 TARGET ACHIEVED: 80%+!")
    elif best_result >= 70:
        print("\n  📈 Good progress! Close to 80%")
    
    print("\n" + "=" * 60)

if __name__ == '__main__':
    main()
