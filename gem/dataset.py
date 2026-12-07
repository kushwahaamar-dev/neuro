
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from config import Config

class NeuroTrackDataset(Dataset):
    def __init__(self, file_paths, mode='train', transform=None):
        self.file_paths = file_paths
        self.mode = mode
        self.transform = transform
        
        self.X, self.y = self._load_data()
        

        
    def _load_data(self):
        X_list = []
        y_list = []
        
        for fp in self.file_paths:
            x_data = np.load(fp)
            
            if self.mode != 'test':
                dirname = os.path.dirname(fp)
                basename = os.path.basename(fp)
                y_basename = basename.replace('X_', 'y_')
                y_path = os.path.join(dirname, y_basename)
                
                y_data = np.load(y_path, allow_pickle=True)
                y_labels = [str(item['limb']) for item in y_data]
                y_ids = [self._label_to_id(l) for l in y_labels]
                
                y_list.append(np.array(y_ids))
                
            X_list.append(x_data)
            
        X_concat = np.concatenate(X_list, axis=0) # (Total, 64, 656)
        X_concat = X_concat.astype(np.float32)

        # --- Gemini-Z: Euclidean Alignment (EA) ---
        # 1. Center the data (Mean removal per trial)
        X_concat = X_concat - np.mean(X_concat, axis=2, keepdims=True)
        
        # 2. Calculate Covariances (N, C, C)
        covs = np.matmul(X_concat, X_concat.transpose(0, 2, 1)) / (X_concat.shape[2] - 1)
        
        # 3. Arithmetic Mean of Covariances
        R = np.mean(covs, axis=0) # (C, C)
        
        # Regularization for Stability (Gemini-Z Fix)
        # R += alpha * Identity
        R = R + 1e-5 * np.eye(R.shape[0])
        
        # 4. Calculate R^(-1/2) using SVD
        try:
            u, s, vh = np.linalg.svd(R)
            # Clip small eigenvalues
            s = np.clip(s, 1e-5, None)
            
            R_inv_sqrt = np.matmul(u * (1.0 / np.sqrt(s)), vh)
            
            # 5. Apply Alignment: X_ea = R^(-1/2) @ X
            X_concat = np.matmul(R_inv_sqrt, X_concat)
            
            # 6. Final NaN Check
            if np.isnan(X_concat).any():
                print("EA produced NaNs. Reverting to Z-score.")
                raise ValueError("Encountered NaN in EA")
                
            print("Euclidean Alignment Applied Successfully (Regularized).")
        except Exception as e:
            print(f"EA Failed: {e}. Fallback to Z-score.")
            mean = np.mean(X_concat, axis=2, keepdims=True)
            std = np.std(X_concat, axis=2, keepdims=True) + 1e-8
            X_concat = (X_concat - mean) / std

        # Clamp robustly
        X_concat = np.clip(X_concat, -20, 20)
        X_concat = np.nan_to_num(X_concat, nan=0.0, posinf=20.0, neginf=-20.0)
        
        # Expand dims for channel-first convs: (N, C, T) -> (N, 1, C, T)
        X_concat = np.expand_dims(X_concat, axis=1) 
        
        if self.mode != 'test':
            y_concat = np.concatenate(y_list, axis=0)
            return X_concat, y_concat
        else:
            return X_concat, None

    def _label_to_id(self, label):
        mapping = {
            'left_hand': 0,
            'right_hand': 1,
            'both_hands': 2,
            'both_feet': 3
        }
        return mapping.get(label, -1)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        
        if self.mode == 'train' and self.transform:
            x = self.transform(x)
            
        x_tensor = torch.from_numpy(x)
        
        if self.mode == 'test':
            return x_tensor
        
        y = self.y[idx]
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        return x_tensor, y_tensor

def get_train_val_files(data_path, val_subjects=10):
    # Escape path for glob because it contains brackets
    search_path = os.path.join(glob.escape(data_path), "X_train_*.npy")
    all_x = glob.glob(search_path)

    # Sort numerically by subject ID to ensure reproducibility
    all_x.sort(key=lambda x: int(os.path.basename(x).split('_')[2].split('.')[0]))

    if val_subjects < 0 or val_subjects > len(all_x):
        raise ValueError(f"val_subjects ({val_subjects}) must be in [0, {len(all_x)}]")
    if val_subjects == 0:
        return list(all_x), []

    split_idx = len(all_x) - val_subjects
    return all_x[:split_idx], all_x[split_idx:]
