
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler


class MiniRocketLike:
    """
    A simplified MiniRocket implementation using PyTorch for speed.
    Generates random convolutional kernels and extracts PPV (Proportion of Positive Values).
    """
    def __init__(self, num_kernels=5000, kernel_len=9, num_channels=64):
        self.num_kernels = num_kernels
        self.kernel_len = kernel_len
        self.num_channels = num_channels

    def fit(self, X):
        return self

    def transform(self, X):
        return self._torch_transform(X)

    def _torch_transform(self, X):
        device = torch.device(
            'cuda' if torch.cuda.is_available()
            else 'mps' if torch.backends.mps.is_available()
            else 'cpu'
        )
        N, C, T = X.shape

        torch.manual_seed(42)
        conv = nn.Conv1d(
            C, self.num_kernels, self.kernel_len, padding=self.kernel_len // 2, bias=True
        ).to(device)
        for p in conv.parameters():
            p.requires_grad = False

        batch_size = 64
        feats = []
        with torch.no_grad():
            for i in range(0, N, batch_size):
                x_batch = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
                out = conv(x_batch)
                ppv = torch.mean((out > 0).float(), dim=2)
                feats.append(ppv.cpu().numpy())

        return np.concatenate(feats, axis=0)

class RocketWrapper:
    def __init__(self):
        self.rocket = MiniRocketLike(num_kernels=4000) # 4k features
        self.classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        self.scaler = StandardScaler()
        
    def fit(self, X, y):
        # X: (N, C, T) normalized (N, 1, C, T) from loader
        if X.ndim == 4:
            X = X.squeeze(1)
            
        print("Transforming with ROCKET...")
        X_feats = self.rocket.transform(X)
        print(f"ROCKET Output Shape: {X_feats.shape}")
        if X_feats.ndim > 2:
            print(f"Flattening X_feats from {X_feats.shape}...")
            X_feats = X_feats.reshape(X_feats.shape[0], -1)
            
        print(f"Features shape for Scaling/Ridge: {X_feats.shape}")
        
        try:
            X_feats = self.scaler.fit_transform(X_feats)
        except Exception as e:
            print(f"Scaler failed: {e}. X_feats shape: {X_feats.shape}")
            raise e
        
        print("Fitting Ridge Classifier...")
        # Check y shape
        if y.ndim > 1:
             print(f"Warning: y has shape {y.shape}. Flattening...")
             y = y.ravel()
             
        self.classifier.fit(X_feats, y)
        print(f"Best Alpha: {self.classifier.alpha_}")
        
    def predict(self, X):
        if X.ndim == 4:
            X = X.squeeze(1)
        X_feats = self.rocket.transform(X)
        if X_feats.ndim > 2:
            X_feats = X_feats.reshape(X_feats.shape[0], -1)
        X_feats = self.scaler.transform(X_feats)
        return self.classifier.predict(X_feats)
        
    def predict_proba(self, X):
        # Ridge doesn't support proba natively well, use decision function + softmax or just hard vote
        # For ensemble, we need proba.
        # Use decision function
        if X.ndim == 4:
            X = X.squeeze(1)
        X_feats = self.rocket.transform(X)
        if X_feats.ndim > 2:
            X_feats = X_feats.reshape(X_feats.shape[0], -1)
        X_feats = self.scaler.transform(X_feats)
        d = self.classifier.decision_function(X_feats)
        if d.ndim == 1:
            d = np.column_stack([-d, d])
        probs = F.softmax(torch.tensor(d, dtype=torch.float32), dim=1).numpy()
        return probs

    def save(self, path):
         with open(path, 'wb') as f:
             pickle.dump(self, f)
             
    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
