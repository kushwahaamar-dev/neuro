
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import pickle
import os

class MiniRocketLike:
    """
    A simplified MiniRocket implementation using PyTorch for speed.
    Generates 10,000 random convolutional kernels and extracts PPV (Proportion of Positive Values).
    """
    def __init__(self, num_kernels=5000, kernel_len=9, num_channels=64):
        self.num_kernels = num_kernels
        self.kernel_len = kernel_len
        self.num_channels = num_channels
        self.kernels = None
        self.bias = None
        
    def fit(self, X):
        # X: (N, C, T)
        # Generate random kernels
        # Kernels: (num_kernels, 1, kernel_len) - we apply per channel or mix? 
        # ROCKET applies to each channel or mixes. Let's do random channel mixing.
        
        # Simplification: Randomly select a channel for each kernel, or sum across random subset.
        # Let's use 1D convs with random weights applied to random channels.
        pass # Fixed random weights, no fitting needed for kernels
        
    def transform(self, X):
        # X: (N, C, T) -> numpy
        
        N, C, T = X.shape
        
        if self.kernels is None:
            # Init random kernels
            # Weight: {-1, 2} mostly mostly sparse? 
            # MiniRocket uses specific set. We will use random normal for "RandConv"
            # Shape: (Num_Kernels, C, K_Len) is too big.
            # We use depthwise or grouped.
            # Let's do: Create K random project matrix (C -> D) then conv?
            
            # Efficient implementation:
            # 1. Randomly select 1 channel per kernel
            # 2. Convolve
            
            np.random.seed(42)
            self.channel_indices = np.random.randint(0, C, self.num_kernels)
            self.weights = np.random.randn(self.num_kernels, 1, self.kernel_len).astype(np.float32)
            self.bias = np.random.randn(self.num_kernels).astype(np.float32)
            
        # Do in batches in PyTorch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        features = []
        batch_size = 128
        
        with torch.no_grad():
            weights_t = torch.tensor(self.weights).to(device)
            bias_t = torch.tensor(self.bias).to(device)
            
            for i in range(0, N, batch_size):
                x_batch = X[i:i+batch_size] # (B, C, T)
                x_b_t = torch.tensor(x_batch).to(device)
                
                # Select channels
                # x_selected: (B, K, T) - We need to index intelligently
                # This is slow. 
                
                # Alternative: Just run pure random conv on ALL channels sum
                # Weights: (K, C, L)
                # Too memory heavy.
                
                # Let's use a standard Random Conv model (RandConv)
                # Conv1d(C, K, kernel_size, groups=1)
                
                # Re-init for speed:
                # Weights: (K, C, 9)
                layer = nn.Conv1d(C, self.num_kernels, self.kernel_len, padding='same', bias=True).to(device)
                
                # We freeze this layer
                # But we need consistent weights.
                # Let's use seed inside fit/transform or pass constant.
                pass 
                
        # Fallback to a simpler approach:
        # Just use PyTorch random projection
        return self._torch_transform(X)

    def _torch_transform(self, X):
         device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
         N, C, T = X.shape
         
         torch.manual_seed(42)
         
         # Random Convolution Layer
         # 5000 kernels, length 9
         conv = nn.Conv1d(C, self.num_kernels, self.kernel_len, padding=4, bias=True).to(device)
         for p in conv.parameters():
             p.requires_grad = False
             
         batch_size = 64
         feats = []
         
         with torch.no_grad():
             for i in range(0, N, batch_size):
                x_batch = torch.tensor(X[i:i+batch_size], dtype=torch.float32).to(device)
                out = conv(x_batch) # (B, K, T)
                
                # Max pooling (PPV is better but Max is standard for RandConv)
                # PPV: Fraction of output > 0
                ppv = torch.mean((out > 0).float(), dim=2) # (B, K)
                
                # Max
                # mx, _ = torch.max(out, dim=2)
                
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
        # Softmax it
        probs = F.softmax(torch.tensor(d), dim=1).numpy()
        return probs

    def save(self, path):
         with open(path, 'wb') as f:
             pickle.dump(self, f)
             
    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
