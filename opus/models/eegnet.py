"""
EEGNet: A Compact Convolutional Neural Network for EEG-based BCIs

Reference:
Lawhern, V.J., Solon, A.J., Waytowich, N.R., Gordon, S.M., Hung, C.P. and Lance, B.J., 2018.
EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces.
Journal of neural engineering, 15(5), p.056013.
https://doi.org/10.1088/1741-2552/aace8c

Architecture:
1. Temporal convolution for frequency filtering
2. Depthwise convolution for spatial filtering
3. Separable convolution for feature mixing
4. Classification head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class Conv2dWithConstraint(nn.Conv2d):
    """
    Convolutional layer with max-norm constraint on weights.
    
    Helps prevent overfitting by limiting weight magnitude.
    """
    
    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply max-norm constraint during training
        if self.training:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super().forward(x)


class LinearWithConstraint(nn.Linear):
    """Linear layer with max-norm constraint on weights."""
    
    def __init__(self, *args, max_norm: float = 0.25, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super().forward(x)


class EEGNet(nn.Module):
    """
    EEGNet: Compact CNN for EEG-based Brain-Computer Interfaces.
    
    A highly efficient architecture that captures:
    - Temporal patterns (frequency filtering)
    - Spatial patterns (electrode relationships)
    - Higher-order features (separable convolution)
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_classes: int = 4,
        F1: int = 8,
        F2: int = 16,
        D: int = 2,
        kernel_length: int = 64,
        dropout: float = 0.5,
        sampling_rate: int = 160
    ):
        """
        Args:
            n_channels: Number of EEG channels
            n_timepoints: Number of time samples per epoch
            n_classes: Number of output classes
            F1: Number of temporal filters
            F2: Number of pointwise filters
            D: Depth multiplier for depthwise conv
            kernel_length: Length of temporal convolution kernel
            dropout: Dropout probability
            sampling_rate: EEG sampling rate (for kernel size calculation)
        """
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        
        # Calculate kernel sizes based on sampling rate
        # Half the sampling rate captures 2Hz resolution
        self.kernel1 = kernel_length  # ~64 for 160Hz, covers ~0.4s
        self.kernel2 = 16  # Separable conv kernel
        
        # Block 1: Temporal Convolution + Depthwise Spatial Convolution
        # Temporal convolution - learns frequency filters
        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=F1,
            kernel_size=(1, self.kernel1),
            padding=(0, self.kernel1 // 2),
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(F1)
        
        # Depthwise convolution - learns spatial filters for each temporal filter
        self.spatial_conv = Conv2dWithConstraint(
            in_channels=F1,
            out_channels=F1 * D,
            kernel_size=(n_channels, 1),
            groups=F1,  # Depthwise
            bias=False,
            max_norm=1.0
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d(kernel_size=(1, 4))
        self.dropout1 = nn.Dropout(dropout)
        
        # Block 2: Separable Convolution
        # Depthwise temporal
        self.separable_depthwise = nn.Conv2d(
            in_channels=F1 * D,
            out_channels=F1 * D,
            kernel_size=(1, self.kernel2),
            padding=(0, self.kernel2 // 2),
            groups=F1 * D,
            bias=False
        )
        # Pointwise
        self.separable_pointwise = nn.Conv2d(
            in_channels=F1 * D,
            out_channels=F2,
            kernel_size=(1, 1),
            bias=False
        )
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 8))
        self.dropout2 = nn.Dropout(dropout)
        
        # Classifier
        # Calculate feature size after convolutions and pooling
        feature_size = self._get_feature_size()
        self.classifier = LinearWithConstraint(
            feature_size,
            n_classes,
            max_norm=0.25
        )
    
    def _get_feature_size(self) -> int:
        """Calculate the flattened feature size after conv layers."""
        with torch.no_grad():
            x = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            x = self._forward_features(x)
            return x.numel()
    
    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through feature extraction layers."""
        # Block 1
        x = self.temporal_conv(x)
        x = self.bn1(x)
        x = self.spatial_conv(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.separable_depthwise(x)
        x = self.separable_pointwise(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor, shape (batch, n_channels, n_timepoints)
               or (batch, 1, n_channels, n_timepoints)
               
        Returns:
            Logits, shape (batch, n_classes)
        """
        # Add channel dimension if needed
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (batch, 1, channels, timepoints)
        
        # Feature extraction
        x = self._forward_features(x)
        
        # Flatten and classify
        x = x.flatten(start_dim=1)
        x = self.classifier(x)
        
        return x
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features without classification.
        
        Useful for ensemble methods or transfer learning.
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self._forward_features(x)
        return x.flatten(start_dim=1)


class EEGNetv4(nn.Module):
    """
    EEGNet-4: Optimized version with 4 temporal filter banks.
    
    Smaller model suitable for limited training data.
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_classes: int = 4,
        dropout: float = 0.5
    ):
        super().__init__()
        self.model = EEGNet(
            n_channels=n_channels,
            n_timepoints=n_timepoints,
            n_classes=n_classes,
            F1=4,
            F2=8,
            D=2,
            kernel_length=64,
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class EEGNetv8(nn.Module):
    """
    EEGNet-8: Standard version with 8 temporal filter banks.
    
    Good balance between capacity and generalization.
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_classes: int = 4,
        dropout: float = 0.5
    ):
        super().__init__()
        self.model = EEGNet(
            n_channels=n_channels,
            n_timepoints=n_timepoints,
            n_classes=n_classes,
            F1=8,
            F2=16,
            D=2,
            kernel_length=64,
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class EEGNetAttention(nn.Module):
    """
    EEGNet with self-attention mechanism.
    
    Adds attention after the depthwise separable convolution
    to capture long-range temporal dependencies.
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_classes: int = 4,
        F1: int = 8,
        F2: int = 16,
        D: int = 2,
        n_heads: int = 4,
        dropout: float = 0.5
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        
        # EEGNet backbone (partial)
        self.temporal_conv = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        
        self.spatial_conv = Conv2dWithConstraint(
            F1, F1 * D, (n_channels, 1), groups=F1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout)
        
        # Separable conv
        self.sep_depthwise = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.sep_pointwise = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        
        # Self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=F2,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(F2)
        
        self.dropout2 = nn.Dropout(dropout)
        
        # Classifier
        feature_size = self._get_feature_size()
        self.classifier = LinearWithConstraint(feature_size, n_classes)
    
    def _get_feature_size(self) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            x = self._forward_features(x)
            return x.numel()
    
    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Conv blocks
        x = F.elu(self.bn1(self.temporal_conv(x)))
        x = F.elu(self.bn2(self.spatial_conv(x)))
        x = self.dropout1(self.pool1(x))
        
        x = self.sep_depthwise(x)
        x = self.sep_pointwise(x)
        x = F.elu(self.bn3(x))
        x = self.pool2(x)
        
        # Attention
        # x shape: (batch, channels, 1, time)
        batch, channels, _, time = x.shape
        x = x.squeeze(2).permute(0, 2, 1)  # (batch, time, channels)
        
        attn_out, _ = self.attention(x, x, x)
        x = self.layer_norm(x + attn_out)
        
        x = x.permute(0, 2, 1).unsqueeze(2)  # Back to conv format
        x = self.dropout2(x)
        
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self._forward_features(x)
        x = x.flatten(start_dim=1)
        x = self.classifier(x)
        
        return x


if __name__ == '__main__':
    # Test models
    print("Testing EEGNet models...")
    
    batch_size = 16
    n_channels = 64
    n_timepoints = 656
    n_classes = 4
    
    x = torch.randn(batch_size, n_channels, n_timepoints)
    
    # Test EEGNet
    model = EEGNet(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)
    out = model(x)
    print(f"EEGNet output shape: {out.shape}")
    print(f"EEGNet parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test EEGNet with Attention
    model_attn = EEGNetAttention(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)
    out_attn = model_attn(x)
    print(f"EEGNet-Attention output shape: {out_attn.shape}")
    print(f"EEGNet-Attention parameters: {sum(p.numel() for p in model_attn.parameters()):,}")
