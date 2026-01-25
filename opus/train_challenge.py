#!/usr/bin/env python3
"""
Advanced Challenge Training Pipeline

For the advanced challenge, we need to classify:
1. Limb type (left_hand, right_hand, both_hands, both_feet)
2. Execution type (real vs imagined)

This can be approached as:
- Multi-task learning (shared backbone, two heads)
- Sequential classification (first predict limb, then execution)
- 8-class classification (4 limbs × 2 execution types)

We implement multi-task learning for best performance.
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from utils.data_loader import EEGDataLoader, EEGDataset, LabelEncoder
from utils.preprocessing import EEGPreprocessor
from utils.augmentation import EEGAugmentor, MixupAugmentor
from train import set_seed


class MultiTaskEEGNet(nn.Module):
    """
    Multi-task EEGNet for advanced challenge.
    
    Shared backbone with two classification heads:
    - Limb type (4 classes)
    - Execution type (2 classes: real vs imagined)
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_limb_classes: int = 4,
        n_exec_classes: int = 2,
        dropout: float = 0.5
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        
        F1, F2, D = 8, 16, 2
        
        # Shared backbone (EEGNet-style)
        self.temporal_conv = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        
        self.spatial_conv = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout)
        
        self.sep_depthwise = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.sep_pointwise = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout)
        
        # Calculate feature size
        feature_size = self._get_feature_size()
        
        # Shared representation layer
        self.shared_fc = nn.Sequential(
            nn.Linear(feature_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        
        # Task-specific heads
        self.limb_head = nn.Linear(64, n_limb_classes)
        self.exec_head = nn.Linear(64, n_exec_classes)
    
    def _get_feature_size(self) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            x = self._forward_backbone(x)
            return x.numel()
    
    def _forward_backbone(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal_conv(x)
        x = self.bn1(x)
        x = self.spatial_conv(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        x = self.sep_depthwise(x)
        x = self.sep_pointwise(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        return x
    
    def forward(self, x: torch.Tensor):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Backbone
        x = self._forward_backbone(x)
        x = x.flatten(start_dim=1)
        
        # Shared representation
        shared = self.shared_fc(x)
        
        # Task outputs
        limb_logits = self.limb_head(shared)
        exec_logits = self.exec_head(shared)
        
        return limb_logits, exec_logits


class MultiTaskCTNet(nn.Module):
    """
    Multi-task CTNet for advanced challenge.
    
    Hybrid CNN-Transformer with dual heads for limb and execution classification.
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_limb_classes: int = 4,
        n_exec_classes: int = 2,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        
        # Temporal convolutions
        self.temporal1 = nn.Sequential(
            nn.Conv2d(1, 32, (1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU()
        )
        
        self.spatial = nn.Sequential(
            nn.Conv2d(32, 64, (n_channels, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.ELU()
        )
        
        self.temporal2 = nn.Sequential(
            nn.Conv2d(64, d_model, (1, 10), stride=(1, 2), padding=(0, 4), bias=False),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        
        self.temporal3 = nn.Sequential(
            nn.Conv2d(d_model, d_model, (1, 5), stride=(1, 2), padding=(0, 2), bias=False),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        
        # Calculate sequence length
        seq_len = self._get_seq_len()
        
        # Positional encoding
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        
        # Shared representation
        self.shared_fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Task-specific heads
        self.limb_head = nn.Linear(d_model // 2, n_limb_classes)
        self.exec_head = nn.Linear(d_model // 2, n_exec_classes)
    
    def _get_seq_len(self) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            x = self.temporal1(x)
            x = self.spatial(x)
            x = self.temporal2(x)
            x = self.temporal3(x)
            return x.shape[-1]
    
    def forward(self, x: torch.Tensor):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Convolutional backbone
        x = self.temporal1(x)
        x = self.spatial(x)
        x = self.temporal2(x)
        x = self.temporal3(x)
        
        # Reshape for transformer
        x = x.squeeze(2).permute(0, 2, 1)  # (batch, seq, d_model)
        x = x + self.pos_embed[:, :x.size(1)]
        
        # Transformer
        x = self.transformer(x)
        x = self.norm(x)
        
        # Global pooling
        x = x.mean(dim=1)
        
        # Shared representation
        shared = self.shared_fc(x)
        
        # Task outputs
        limb_logits = self.limb_head(shared)
        exec_logits = self.exec_head(shared)
        
        return limb_logits, exec_logits


class MultiTaskTrainer:
    """
    Trainer for multi-task learning.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        limb_weight: float = 1.0,
        exec_weight: float = 1.0
    ):
        self.model = model.to(device)
        self.device = device
        self.limb_weight = limb_weight
        self.exec_weight = exec_weight
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.best_val_acc = 0
        self.patience_counter = 0
    
    def train_epoch(self, train_loader) -> dict:
        self.model.train()
        total_loss = 0
        limb_correct = 0
        exec_correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            limb_y = batch_y[:, 0].to(self.device)
            exec_y = batch_y[:, 1].to(self.device)
            
            self.optimizer.zero_grad()
            
            limb_logits, exec_logits = self.model(batch_x)
            
            # Multi-task loss
            limb_loss = self.criterion(limb_logits, limb_y)
            exec_loss = self.criterion(exec_logits, exec_y)
            loss = self.limb_weight * limb_loss + self.exec_weight * exec_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            _, limb_pred = limb_logits.max(1)
            _, exec_pred = exec_logits.max(1)
            
            total += limb_y.size(0)
            limb_correct += limb_pred.eq(limb_y).sum().item()
            exec_correct += exec_pred.eq(exec_y).sum().item()
        
        return {
            'loss': total_loss / len(train_loader),
            'limb_acc': 100. * limb_correct / total,
            'exec_acc': 100. * exec_correct / total
        }
    
    @torch.no_grad()
    def validate(self, val_loader) -> dict:
        self.model.eval()
        total_loss = 0
        limb_correct = 0
        exec_correct = 0
        total = 0
        
        all_limb_preds = []
        all_exec_preds = []
        all_limb_labels = []
        all_exec_labels = []
        
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(self.device)
            limb_y = batch_y[:, 0].to(self.device)
            exec_y = batch_y[:, 1].to(self.device)
            
            limb_logits, exec_logits = self.model(batch_x)
            
            limb_loss = self.criterion(limb_logits, limb_y)
            exec_loss = self.criterion(exec_logits, exec_y)
            loss = self.limb_weight * limb_loss + self.exec_weight * exec_loss
            
            total_loss += loss.item()
            
            _, limb_pred = limb_logits.max(1)
            _, exec_pred = exec_logits.max(1)
            
            total += limb_y.size(0)
            limb_correct += limb_pred.eq(limb_y).sum().item()
            exec_correct += exec_pred.eq(exec_y).sum().item()
            
            all_limb_preds.extend(limb_pred.cpu().numpy())
            all_exec_preds.extend(exec_pred.cpu().numpy())
            all_limb_labels.extend(limb_y.cpu().numpy())
            all_exec_labels.extend(exec_y.cpu().numpy())
        
        return {
            'loss': total_loss / len(val_loader),
            'limb_acc': 100. * limb_correct / total,
            'exec_acc': 100. * exec_correct / total,
            'limb_preds': np.array(all_limb_preds),
            'exec_preds': np.array(all_exec_preds),
            'limb_labels': np.array(all_limb_labels),
            'exec_labels': np.array(all_exec_labels)
        }
    
    def train(
        self,
        train_loader,
        val_loader,
        epochs: int = 100,
        patience: int = 15,
        checkpoint_dir: str = None
    ) -> dict:
        history = {
            'train_loss': [], 'train_limb_acc': [], 'train_exec_acc': [],
            'val_loss': [], 'val_limb_acc': [], 'val_exec_acc': []
        }
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=1e-6
        )
        
        best_combined_acc = 0
        best_model_state = None
        
        for epoch in range(epochs):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)
            
            scheduler.step()
            
            history['train_loss'].append(train_metrics['loss'])
            history['train_limb_acc'].append(train_metrics['limb_acc'])
            history['train_exec_acc'].append(train_metrics['exec_acc'])
            history['val_loss'].append(val_metrics['loss'])
            history['val_limb_acc'].append(val_metrics['limb_acc'])
            history['val_exec_acc'].append(val_metrics['exec_acc'])
            
            # Combined accuracy (average of limb and exec)
            combined_acc = (val_metrics['limb_acc'] + val_metrics['exec_acc']) / 2
            
            if combined_acc > best_combined_acc:
                best_combined_acc = combined_acc
                self.patience_counter = 0
                best_model_state = self.model.state_dict().copy()
                
                if checkpoint_dir:
                    torch.save(best_model_state, f"{checkpoint_dir}/best_model.pt")
            else:
                self.patience_counter += 1
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}")
                print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                      f"Limb Acc: {train_metrics['limb_acc']:.2f}%, "
                      f"Exec Acc: {train_metrics['exec_acc']:.2f}%")
                print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                      f"Limb Acc: {val_metrics['limb_acc']:.2f}%, "
                      f"Exec Acc: {val_metrics['exec_acc']:.2f}%")
            
            if self.patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        if best_model_state:
            self.model.load_state_dict(best_model_state)
        
        self.best_val_acc = best_combined_acc
        return history


class ChallengeDataset(torch.utils.data.Dataset):
    """Dataset for challenge task with multi-label."""
    
    def __init__(self, X, y_limb, y_exec, transform=None, augmentor=None):
        self.X = torch.FloatTensor(X)
        self.y = torch.stack([
            torch.LongTensor(y_limb),
            torch.LongTensor(y_exec)
        ], dim=1)
        self.transform = transform
        self.augmentor = augmentor
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augmentor is not None:
            x = self.augmentor(x)
        return x, self.y[idx]


def main():
    parser = argparse.ArgumentParser(description='Advanced Challenge Training')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    # Device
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
    
    # Output
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint_dir = project_root / 'checkpoints' / f'challenge_{timestamp}'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Load challenge data
    print("Loading challenge dataset...")
    loader = EEGDataLoader(data_root, task='challenge')
    X, y, participant_ids = loader.get_combined_training_data(encode_labels=True)
    
    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    # y should be (N, 2) with [limb_idx, exec_idx]
    y_limb = y[:, 0]
    y_exec = y[:, 1]
    
    print(f"Limb distribution: {np.bincount(y_limb)}")
    print(f"Exec distribution: {np.bincount(y_exec)}")
    
    # Preprocess
    preprocessor = EEGPreprocessor()
    X_processed = preprocessor.process(X)
    
    # Split
    from sklearn.model_selection import train_test_split
    
    # Stratify by combined labels
    y_combined = y_limb * 2 + y_exec  # 8 combined classes
    
    X_train, X_val, y_limb_train, y_limb_val, y_exec_train, y_exec_val = train_test_split(
        X_processed, y_limb, y_exec,
        test_size=0.15,
        stratify=y_combined,
        random_state=args.seed
    )
    
    # Create datasets
    augmentor = EEGAugmentor()
    train_dataset = ChallengeDataset(X_train, y_limb_train, y_exec_train, augmentor=augmentor)
    val_dataset = ChallengeDataset(X_val, y_limb_val, y_exec_val)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True
    )
    
    n_channels = X.shape[1]
    n_timepoints = X.shape[2]
    
    # Train MultiTaskCTNet
    print("\n--- Training MultiTaskCTNet ---")
    ctnet_dir = checkpoint_dir / 'MultiTaskCTNet'
    os.makedirs(ctnet_dir, exist_ok=True)
    
    model = MultiTaskCTNet(n_channels, n_timepoints)
    trainer = MultiTaskTrainer(model, device=device)
    
    history = trainer.train(
        train_loader, val_loader,
        epochs=args.epochs,
        patience=15,
        checkpoint_dir=ctnet_dir
    )
    
    print(f"\nBest combined accuracy: {trainer.best_val_acc:.2f}%")
    
    # Train MultiTaskEEGNet
    print("\n--- Training MultiTaskEEGNet ---")
    eegnet_dir = checkpoint_dir / 'MultiTaskEEGNet'
    os.makedirs(eegnet_dir, exist_ok=True)
    
    model2 = MultiTaskEEGNet(n_channels, n_timepoints)
    trainer2 = MultiTaskTrainer(model2, device=device)
    
    history2 = trainer2.train(
        train_loader, val_loader,
        epochs=args.epochs,
        patience=15,
        checkpoint_dir=eegnet_dir
    )
    
    print(f"\nBest combined accuracy: {trainer2.best_val_acc:.2f}%")
    
    # Final evaluation
    print("\n" + "="*60)
    print("FINAL EVALUATION")
    print("="*60)
    
    val_metrics = trainer.validate(val_loader)
    print(f"\nMultiTaskCTNet:")
    print(f"  Limb Classification Accuracy: {val_metrics['limb_acc']:.2f}%")
    print(f"  Execution Classification Accuracy: {val_metrics['exec_acc']:.2f}%")
    
    val_metrics2 = trainer2.validate(val_loader)
    print(f"\nMultiTaskEEGNet:")
    print(f"  Limb Classification Accuracy: {val_metrics2['limb_acc']:.2f}%")
    print(f"  Execution Classification Accuracy: {val_metrics2['exec_acc']:.2f}%")
    
    print(f"\nModels saved to {checkpoint_dir}")


if __name__ == '__main__':
    main()
