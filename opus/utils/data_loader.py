"""
EEG Data Loading Utilities for Rice Datathon 2026 Neurotech Challenge

This module handles loading, organizing, and serving EEG data for both
the primary challenge (real movement classification) and the advanced
challenge (real vs imagined + limb classification).
"""

import os
import re
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold


@dataclass
class ParticipantData:
    """Container for a single participant's EEG data."""
    participant_id: int
    X: np.ndarray  # Shape: (N, 64, 656)
    y: Optional[np.ndarray] = None  # Shape: (N,) or (N, 2) for challenge
    baseline_open: Optional[np.ndarray] = None
    baseline_closed: Optional[np.ndarray] = None


class LabelEncoder:
    """Encode string labels to integers and back."""
    
    PRIMARY_CLASSES = ['left_hand', 'right_hand', 'both_hands', 'both_feet']
    EXECUTION_TYPES = ['real', 'imagined']
    
    def __init__(self, task: str = 'primary'):
        """
        Args:
            task: 'primary' for limb classification only,
                  'challenge' for limb + execution type
        """
        self.task = task
        self.limb_to_idx = {c: i for i, c in enumerate(self.PRIMARY_CLASSES)}
        self.idx_to_limb = {i: c for i, c in enumerate(self.PRIMARY_CLASSES)}
        self.exec_to_idx = {e: i for i, e in enumerate(self.EXECUTION_TYPES)}
        self.idx_to_exec = {i: e for i, e in enumerate(self.EXECUTION_TYPES)}
    
    def encode(self, labels: np.ndarray) -> np.ndarray:
        """Convert string labels to integer indices."""
        if self.task == 'primary':
            # labels might be numpy records with 'limb' field
            encoded = []
            for l in labels:
                # Handle numpy records
                if hasattr(l, 'limb'):
                    limb_str = str(l.limb)
                elif isinstance(l, (tuple, np.void)) and len(l) >= 1:
                    limb_str = str(l[0])
                else:
                    limb_str = str(l)
                encoded.append(self.limb_to_idx[limb_str])
            return np.array(encoded)
        else:
            # labels are numpy records with 'limb' and 'execution_type' fields
            encoded = np.zeros((len(labels), 2), dtype=np.int64)
            for i, l in enumerate(labels):
                # Handle numpy records
                if hasattr(l, 'limb') and hasattr(l, 'execution_type'):
                    limb_str = str(l.limb)
                    exec_str = str(l.execution_type)
                elif isinstance(l, (tuple, np.void)) and len(l) >= 2:
                    limb_str = str(l[0])
                    exec_str = str(l[1])
                else:
                    raise ValueError(f"Unexpected label format: {l}")
                encoded[i, 0] = self.limb_to_idx[limb_str]
                encoded[i, 1] = self.exec_to_idx[exec_str]
            return encoded
    
    def decode(self, indices: np.ndarray) -> np.ndarray:
        """Convert integer indices back to string labels."""
        if self.task == 'primary':
            return np.array([self.idx_to_limb[int(i)] for i in indices])
        else:
            decoded = []
            for limb_idx, exec_idx in indices:
                decoded.append([
                    self.idx_to_limb[int(limb_idx)],
                    self.idx_to_exec[int(exec_idx)]
                ])
            return np.array(decoded, dtype=object)
    
    @property
    def n_classes(self) -> int:
        """Number of limb classes."""
        return len(self.PRIMARY_CLASSES)


class EEGDataLoader:
    """
    Main data loader for the Rice Datathon EEG challenge.
    
    Handles both primary (real movement only) and advanced challenge
    (real + imagined movement) datasets.
    """
    
    def __init__(
        self,
        data_root: str,
        task: str = 'primary',
        load_baseline: bool = True
    ):
        """
        Args:
            data_root: Path to Dataset directory
            task: 'primary' or 'challenge'
            load_baseline: Whether to load baseline recordings
        """
        self.data_root = Path(data_root)
        self.task = task
        self.load_baseline = load_baseline
        self.label_encoder = LabelEncoder(task)
        
        # Set directories based on task
        if task == 'primary':
            self.training_dir = self.data_root / 'Training'
            self.evaluation_dir = self.data_root / 'Evaluation'
        else:
            self.training_dir = self.data_root / 'Challenge_Dataset' / 'Training_Challenge'
            self.evaluation_dir = self.data_root / 'Challenge_Dataset' / 'Evaluation_Challenge'
        
        self.baseline_dir = self.data_root / 'Baseline'
    
    def _extract_participant_id(self, filename: str) -> int:
        """Extract participant ID from filename."""
        match = re.search(r'_(\d+)\.npy$', filename)
        if match:
            return int(match.group(1))
        raise ValueError(f"Could not extract participant ID from {filename}")
    
    def _load_baseline(self, participant_id: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Load baseline recordings for a participant."""
        open_file = self.baseline_dir / f'baseline_open_{participant_id}.npy'
        closed_file = self.baseline_dir / f'baseline_closed_{participant_id}.npy'
        
        baseline_open = np.load(open_file) if open_file.exists() else None
        baseline_closed = np.load(closed_file) if closed_file.exists() else None
        
        return baseline_open, baseline_closed
    
    def load_training_data(self) -> Dict[int, ParticipantData]:
        """
        Load all training data.
        
        Returns:
            Dictionary mapping participant_id to ParticipantData
        """
        participants = {}
        
        # Find all X_train files
        if self.task == 'primary':
            pattern = 'X_train_*.npy'
            y_prefix = 'y_train_'
        else:
            pattern = 'X_train_challenge_*.npy'
            y_prefix = 'y_train_challenge_'
        
        x_files = list(self.training_dir.glob(pattern))
        
        for x_file in x_files:
            pid = self._extract_participant_id(x_file.name)
            
            # Load X data
            X = np.load(x_file)
            
            # Load y labels
            y_file = self.training_dir / f'{y_prefix}{pid}.npy'
            y = np.load(y_file, allow_pickle=True) if y_file.exists() else None
            
            # Load baseline if requested
            baseline_open, baseline_closed = None, None
            if self.load_baseline:
                baseline_open, baseline_closed = self._load_baseline(pid)
            
            participants[pid] = ParticipantData(
                participant_id=pid,
                X=X,
                y=y,
                baseline_open=baseline_open,
                baseline_closed=baseline_closed
            )
        
        return participants
    
    def load_evaluation_data(self) -> Dict[int, ParticipantData]:
        """
        Load all evaluation data (no labels).
        
        Returns:
            Dictionary mapping participant_id to ParticipantData
        """
        participants = {}
        
        # Find all X_eval files
        if self.task == 'primary':
            x_files = list(self.evaluation_dir.glob('X_eval_*.npy'))
        else:
            x_files = list(self.evaluation_dir.glob('X_eval_challenge_*.npy'))
        
        for x_file in x_files:
            pid = self._extract_participant_id(x_file.name)
            
            # Load X data only (no labels for evaluation)
            X = np.load(x_file)
            
            # Load baseline if requested
            baseline_open, baseline_closed = None, None
            if self.load_baseline:
                baseline_open, baseline_closed = self._load_baseline(pid)
            
            participants[pid] = ParticipantData(
                participant_id=pid,
                X=X,
                y=None,
                baseline_open=baseline_open,
                baseline_closed=baseline_closed
            )
        
        return participants
    
    def get_combined_training_data(
        self,
        encode_labels: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get all training data combined into single arrays.
        
        Returns:
            X: Combined EEG data, shape (total_epochs, 64, 656)
            y: Combined labels
            participant_ids: Array mapping each epoch to participant
        """
        participants = self.load_training_data()
        
        X_list = []
        y_list = []
        pid_list = []
        
        for pid, data in sorted(participants.items()):
            X_list.append(data.X)
            y_list.append(data.y)
            pid_list.extend([pid] * len(data.X))
        
        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        participant_ids = np.array(pid_list)
        
        if encode_labels:
            y = self.label_encoder.encode(y)
        
        return X, y, participant_ids


class EEGDataset(Dataset):
    """
    PyTorch Dataset for EEG data.
    
    Supports both training (with labels) and evaluation (without labels).
    """
    
    def __init__(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        transform=None,
        augmentor=None
    ):
        """
        Args:
            X: EEG data, shape (N, 64, 656)
            y: Labels (optional for evaluation)
            transform: Optional preprocessing transform
            augmentor: Optional augmentation module (only for training)
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y) if y is not None else None
        self.transform = transform
        self.augmentor = augmentor
        self.training = y is not None
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.X[idx]
        
        # Apply preprocessing transform
        if self.transform is not None:
            x = self.transform(x)
        
        # Apply augmentation during training
        if self.training and self.augmentor is not None:
            x = self.augmentor(x)
        
        if self.y is not None:
            return x, self.y[idx]
        return x


def create_data_loaders(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 32,
    val_split: float = 0.2,
    n_folds: int = None,
    fold_idx: int = 0,
    transform=None,
    augmentor=None,
    random_state: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.
    
    Args:
        X: EEG data
        y: Labels
        batch_size: Batch size
        val_split: Validation split ratio (if n_folds is None)
        n_folds: Number of cross-validation folds
        fold_idx: Which fold to use for validation
        transform: Preprocessing transform
        augmentor: Data augmentation
        random_state: Random seed
        
    Returns:
        train_loader, val_loader
    """
    if n_folds is not None:
        # Stratified K-Fold cross-validation
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        splits = list(skf.split(X, y))
        train_idx, val_idx = splits[fold_idx]
    else:
        # Simple train-val split
        indices = np.arange(len(X))
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_split,
            stratify=y,
            random_state=random_state
        )
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    
    train_dataset = EEGDataset(X_train, y_train, transform=transform, augmentor=augmentor)
    val_dataset = EEGDataset(X_val, y_val, transform=transform, augmentor=None)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for compatibility
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == '__main__':
    # Test the data loader
    data_root = Path(__file__).parent.parent.parent / '[Public] Dataset + Challenge Statement' / 'Dataset'
    
    # Test primary task
    loader = EEGDataLoader(data_root, task='primary')
    X, y, pids = loader.get_combined_training_data()
    print(f"Primary Task - X shape: {X.shape}, y shape: {y.shape}")
    print(f"Unique labels: {np.unique(y)}")
    print(f"Unique participants: {len(np.unique(pids))}")
