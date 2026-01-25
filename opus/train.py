#!/usr/bin/env python3
"""
OpusBCI Training Pipeline

Comprehensive training pipeline for the Rice Datathon 2026 Neurotech Challenge.
Trains multiple models with cross-validation and creates an ensemble.

Usage:
    python train.py --task primary --epochs 100
    python train.py --task challenge --epochs 100
"""

import os
import sys
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from utils.data_loader import EEGDataLoader, EEGDataset, LabelEncoder
from utils.preprocessing import EEGPreprocessor, BandExtractor
from utils.augmentation import EEGAugmentor, MixupAugmentor
from utils.features import CSPExtractor, FrequencyFeatureExtractor, HjorthParameterExtractor

from models.eegnet import EEGNet, EEGNetAttention
from models.ctnet import CTNet, TCFormer
from models.deepconv import ShallowConvNet, DeepConvNet, EEGResNet


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class Trainer:
    """
    Neural network trainer with advanced features.
    
    Supports:
    - Cross-validation
    - Early stopping
    - Learning rate scheduling
    - Mixup augmentation
    - Gradient clipping
    - Model checkpointing
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        use_mixup: bool = True,
        mixup_alpha: float = 0.2
    ):
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.use_mixup = use_mixup
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        if use_mixup:
            self.mixup = MixupAugmentor(alpha=mixup_alpha)
        
        self.best_val_acc = 0
        self.patience_counter = 0
    
    def train_epoch(self, train_loader, scheduler=None) -> tuple:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Apply mixup
            if self.use_mixup and np.random.random() < 0.5:
                batch_x, y_a, y_b, lam = self.mixup(batch_x, batch_y)
                
                self.optimizer.zero_grad()
                outputs = self.model(batch_x)
                
                # Mixup loss
                loss = lam * self.criterion(outputs, y_a) + (1 - lam) * self.criterion(outputs, y_b)
            else:
                self.optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            if scheduler is not None:
                scheduler.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
        
        return total_loss / len(train_loader), 100. * correct / total
    
    @torch.no_grad()
    def validate(self, val_loader) -> tuple:
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
        
        return total_loss / len(val_loader), 100. * correct / total, np.array(all_preds), np.array(all_labels)
    
    def train(
        self,
        train_loader,
        val_loader,
        epochs: int = 100,
        patience: int = 15,
        checkpoint_dir: str = None
    ) -> dict:
        """
        Full training loop with early stopping.
        
        Returns:
            Training history
        """
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        # Learning rate scheduler
        total_steps = len(train_loader) * epochs
        scheduler = OneCycleLR(
            self.optimizer,
            max_lr=self.learning_rate * 10,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos'
        )
        
        best_model_state = None
        
        for epoch in range(epochs):
            # Train
            train_loss, train_acc = self.train_epoch(train_loader, scheduler)
            
            # Validate
            val_loss, val_acc, preds, labels = self.validate(val_loader)
            
            # Record history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            # Early stopping check
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.patience_counter = 0
                best_model_state = self.model.state_dict().copy()
                
                if checkpoint_dir:
                    torch.save(best_model_state, f"{checkpoint_dir}/best_model.pt")
            else:
                self.patience_counter += 1
            
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            if self.patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        return history


def train_csp_models(X_train, y_train, X_val, y_val):
    """Train traditional ML models with CSP features."""
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    import xgboost as xgb
    
    print("\n--- Training CSP + Traditional ML Models ---")
    
    # Extract CSP features
    csp = CSPExtractor(n_components=8)
    X_train_csp = csp.fit_transform(X_train, y_train)
    X_val_csp = csp.transform(X_val)
    
    # Extract frequency features
    freq_ext = FrequencyFeatureExtractor()
    X_train_freq = freq_ext.fit_transform(X_train)
    X_val_freq = freq_ext.transform(X_val)
    
    # Extract Hjorth parameters
    hjorth_ext = HjorthParameterExtractor()
    X_train_hjorth = hjorth_ext.fit_transform(X_train)
    X_val_hjorth = hjorth_ext.transform(X_val)
    
    # Combine features
    X_train_combined = np.hstack([X_train_csp, X_train_freq, X_train_hjorth])
    X_val_combined = np.hstack([X_val_csp, X_val_freq, X_val_hjorth])
    
    # Normalize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_combined)
    X_val_scaled = scaler.transform(X_val_combined)
    
    models = {}
    
    # SVM
    print("Training SVM...")
    svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
    svm.fit(X_train_scaled, y_train)
    svm_acc = accuracy_score(y_val, svm.predict(X_val_scaled))
    models['svm'] = (svm, svm_acc)
    print(f"SVM Validation Accuracy: {svm_acc*100:.2f}%")
    
    # Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_train)
    rf_acc = accuracy_score(y_val, rf.predict(X_val_scaled))
    models['rf'] = (rf, rf_acc)
    print(f"RF Validation Accuracy: {rf_acc*100:.2f}%")
    
    # XGBoost
    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric='mlogloss'
    )
    xgb_model.fit(X_train_scaled, y_train)
    xgb_acc = accuracy_score(y_val, xgb_model.predict(X_val_scaled))
    models['xgb'] = (xgb_model, xgb_acc)
    print(f"XGBoost Validation Accuracy: {xgb_acc*100:.2f}%")
    
    return models, csp, freq_ext, hjorth_ext, scaler


def train_deep_model(
    model_class,
    model_name: str,
    train_loader,
    val_loader,
    device: str,
    n_channels: int,
    n_timepoints: int,
    n_classes: int,
    epochs: int = 100,
    checkpoint_dir: str = None
) -> tuple:
    """Train a single deep learning model."""
    print(f"\n--- Training {model_name} ---")
    
    model = model_class(
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        n_classes=n_classes
    )
    
    trainer = Trainer(
        model,
        device=device,
        learning_rate=1e-3,
        weight_decay=1e-4,
        use_mixup=True
    )
    
    if checkpoint_dir:
        model_checkpoint_dir = os.path.join(checkpoint_dir, model_name)
        os.makedirs(model_checkpoint_dir, exist_ok=True)
    else:
        model_checkpoint_dir = None
    
    history = trainer.train(
        train_loader,
        val_loader,
        epochs=epochs,
        patience=15,
        checkpoint_dir=model_checkpoint_dir
    )
    
    print(f"{model_name} Best Validation Accuracy: {trainer.best_val_acc:.2f}%")
    
    return trainer.model, trainer.best_val_acc, history


def cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    epochs: int = 50,
    device: str = 'cuda',
    checkpoint_dir: str = None
):
    """
    Perform cross-validation with all models.
    """
    n_channels = X.shape[1]
    n_timepoints = X.shape[2]
    n_classes = len(np.unique(y))
    
    print(f"\n{'='*60}")
    print(f"Cross-Validation with {n_folds} folds")
    print(f"Data shape: {X.shape}")
    print(f"Classes: {n_classes}")
    print(f"{'='*60}")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    # Model classes to train
    deep_models = [
        (EEGNet, 'EEGNet'),
        (EEGNetAttention, 'EEGNet-Attention'),
        (CTNet, 'CTNet'),
        (TCFormer, 'TCFormer'),
        (ShallowConvNet, 'ShallowConvNet'),
        (DeepConvNet, 'DeepConvNet'),
        (EEGResNet, 'EEGResNet'),
    ]
    
    # Store results
    fold_results = {name: [] for _, name in deep_models}
    fold_results['CSP-SVM'] = []
    fold_results['CSP-RF'] = []
    fold_results['CSP-XGB'] = []
    fold_results['Ensemble'] = []
    
    all_models = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}/{n_folds}")
        print(f"{'='*60}")
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Preprocess
        preprocessor = EEGPreprocessor()
        X_train_processed = preprocessor.process(X_train)
        X_val_processed = preprocessor.process(X_val)
        
        # Create data loaders
        augmentor = EEGAugmentor(noise_std=0.1, time_shift_max=20)
        train_dataset = EEGDataset(X_train_processed, y_train, augmentor=augmentor)
        val_dataset = EEGDataset(X_val_processed, y_val)
        
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True
        )
        
        fold_models = []
        
        # Train deep models
        for model_class, model_name in deep_models:
            try:
                model, acc, _ = train_deep_model(
                    model_class,
                    model_name,
                    train_loader,
                    val_loader,
                    device,
                    n_channels,
                    n_timepoints,
                    n_classes,
                    epochs=epochs,
                    checkpoint_dir=checkpoint_dir
                )
                fold_results[model_name].append(acc)
                fold_models.append((model_name, model))
            except Exception as e:
                print(f"Error training {model_name}: {e}")
                fold_results[model_name].append(0)
        
        # Train CSP models
        try:
            csp_models, csp, freq_ext, hjorth_ext, scaler = train_csp_models(
                X_train_processed, y_train, X_val_processed, y_val
            )
            for name, (model, acc) in csp_models.items():
                fold_results[f'CSP-{name.upper()}'].append(acc * 100)
        except Exception as e:
            print(f"Error training CSP models: {e}")
        
        # Simple ensemble of deep models
        if fold_models:
            ensemble_preds = []
            for _, model in fold_models:
                model.eval()
                with torch.no_grad():
                    X_val_tensor = torch.FloatTensor(X_val_processed).to(device)
                    logits = model(X_val_tensor)
                    probs = torch.softmax(logits, dim=1)
                    ensemble_preds.append(probs.cpu().numpy())
            
            # Average predictions
            avg_probs = np.mean(ensemble_preds, axis=0)
            ensemble_pred = np.argmax(avg_probs, axis=1)
            ensemble_acc = accuracy_score(y_val, ensemble_pred) * 100
            fold_results['Ensemble'].append(ensemble_acc)
            print(f"\nEnsemble Validation Accuracy: {ensemble_acc:.2f}%")
        
        all_models.append(fold_models)
    
    # Print summary
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    
    for name, accs in fold_results.items():
        if accs:
            mean_acc = np.mean(accs)
            std_acc = np.std(accs)
            print(f"{name:20s}: {mean_acc:.2f}% ± {std_acc:.2f}%")
    
    return fold_results, all_models


def main():
    parser = argparse.ArgumentParser(description='OpusBCI Training Pipeline')
    parser.add_argument('--task', type=str, default='primary', choices=['primary', 'challenge'],
                        help='Task type: primary or challenge')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--folds', type=int, default=5, help='Number of cross-validation folds')
    parser.add_argument('--device', type=str, default='auto', help='Device: cuda, mps, or cpu')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--no-cv', action='store_true', help='Skip cross-validation')
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Determine device
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Paths
    project_root = Path(__file__).parent
    data_root = project_root.parent / '[Public] Dataset + Challenge Statement' / 'Dataset'
    
    # Create output directories
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint_dir = project_root / 'checkpoints' / timestamp
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Load data
    print(f"\n{'='*60}")
    print(f"Loading data for {args.task} task...")
    print(f"{'='*60}")
    
    loader = EEGDataLoader(data_root, task=args.task)
    X, y, participant_ids = loader.get_combined_training_data(encode_labels=True)
    
    print(f"Loaded {len(X)} samples from {len(np.unique(participant_ids))} participants")
    print(f"Class distribution: {np.bincount(y.flatten() if y.ndim > 1 else y)}")
    
    # For challenge task with 2D labels, use only limb type for now
    if y.ndim > 1:
        y = y[:, 0]  # Use limb type only
    
    # Run cross-validation
    if not args.no_cv:
        results, all_models = cross_validate(
            X, y,
            n_folds=args.folds,
            epochs=args.epochs,
            device=device,
            checkpoint_dir=checkpoint_dir
        )
    
    # Train final models on all data
    print(f"\n{'='*60}")
    print("Training final models on full dataset...")
    print(f"{'='*60}")
    
    # Preprocess all data
    preprocessor = EEGPreprocessor()
    X_processed = preprocessor.process(X)
    
    # Split for final validation
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X_processed, y, test_size=0.15, stratify=y, random_state=args.seed
    )
    
    augmentor = EEGAugmentor()
    train_dataset = EEGDataset(X_train, y_train, augmentor=augmentor)
    val_dataset = EEGDataset(X_val, y_val)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True
    )
    
    n_channels = X.shape[1]
    n_timepoints = X.shape[2]
    n_classes = len(np.unique(y))
    
    # Train best models
    final_models = []
    
    # CTNet (typically best performer)
    ctnet, ctnet_acc, _ = train_deep_model(
        CTNet, 'CTNet-Final',
        train_loader, val_loader, device,
        n_channels, n_timepoints, n_classes,
        epochs=args.epochs,
        checkpoint_dir=checkpoint_dir
    )
    final_models.append(('CTNet', ctnet))
    
    # TCFormer
    tcformer, tcformer_acc, _ = train_deep_model(
        TCFormer, 'TCFormer-Final',
        train_loader, val_loader, device,
        n_channels, n_timepoints, n_classes,
        epochs=args.epochs,
        checkpoint_dir=checkpoint_dir
    )
    final_models.append(('TCFormer', tcformer))
    
    # EEGNet with Attention
    eegnet_attn, eegnet_acc, _ = train_deep_model(
        EEGNetAttention, 'EEGNet-Attention-Final',
        train_loader, val_loader, device,
        n_channels, n_timepoints, n_classes,
        epochs=args.epochs,
        checkpoint_dir=checkpoint_dir
    )
    final_models.append(('EEGNet-Attention', eegnet_attn))
    
    # Save final models
    for name, model in final_models:
        torch.save(model.state_dict(), checkpoint_dir / f'{name}_final.pt')
    
    print(f"\n{'='*60}")
    print(f"Training complete! Models saved to {checkpoint_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
