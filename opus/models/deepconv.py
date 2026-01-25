"""
DeepConvNet and ShallowConvNet for EEG Classification

Reference:
Schirrmeister, R.T., Springenberg, J.T., Fiederer, L.D.J., Glasstetter, M., 
Eggensperger, K., Tangermann, M., Hutter, F., Burgard, W. and Ball, T., 2017.
Deep learning with convolutional neural networks for EEG decoding and visualization.
Human brain mapping, 38(11), pp.5391-5420.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ShallowConvNet(nn.Module):
    """
    Shallow ConvNet - optimized for capturing band power features.
    
    A simple but effective architecture that mimics filter bank common
    spatial patterns (FBCSP) with deep learning.
    
    Architecture:
    1. Temporal convolution (frequency filtering)
    2. Spatial convolution (electrode mixing)
    3. Squaring nonlinearity + average pooling + log (mimics band power)
    4. Classification
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_classes: int = 4,
        n_filters: int = 40,
        filter_time_length: int = 25,
        pool_time_length: int = 75,
        pool_stride: int = 15,
        dropout: float = 0.5
    ):
        """
        Args:
            n_channels: Number of EEG channels
            n_timepoints: Number of time samples
            n_classes: Number of output classes
            n_filters: Number of temporal filters
            filter_time_length: Length of temporal filter (in samples)
            pool_time_length: Length of pooling window
            pool_stride: Stride of pooling
            dropout: Dropout probability
        """
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        
        # Temporal convolution
        self.temporal_conv = nn.Conv2d(
            1, n_filters,
            kernel_size=(1, filter_time_length),
            stride=1,
            bias=False
        )
        
        # Spatial convolution
        self.spatial_conv = nn.Conv2d(
            n_filters, n_filters,
            kernel_size=(n_channels, 1),
            stride=1,
            bias=False
        )
        
        self.bn = nn.BatchNorm2d(n_filters, momentum=0.1)
        
        # Pooling
        self.pool = nn.AvgPool2d(
            kernel_size=(1, pool_time_length),
            stride=(1, pool_stride)
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Calculate feature size
        feature_size = self._get_feature_size()
        
        # Classifier
        self.classifier = nn.Linear(feature_size, n_classes)
    
    def _get_feature_size(self) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            x = self._forward_features(x)
            return x.numel()
    
    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Temporal convolution
        x = self.temporal_conv(x)
        
        # Spatial convolution
        x = self.spatial_conv(x)
        x = self.bn(x)
        
        # Squaring nonlinearity (emphasizes power)
        x = x ** 2
        
        # Average pooling
        x = self.pool(x)
        
        # Log transform (stabilizes variance, mimics log band power)
        x = torch.log(torch.clamp(x, min=1e-6))
        
        x = self.dropout(x)
        
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self._forward_features(x)
        x = x.flatten(start_dim=1)
        x = self.classifier(x)
        
        return x


class DeepConvNet(nn.Module):
    """
    Deep ConvNet - captures hierarchical features through multiple conv blocks.
    
    Deeper architecture that learns increasingly abstract representations
    through a series of temporal convolutions and pooling operations.
    
    Architecture:
    1. Initial temporal + spatial convolution
    2. Multiple conv-pool blocks with increasing channels
    3. Classification
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_classes: int = 4,
        n_filters: Tuple[int, ...] = (25, 50, 100, 200),
        filter_time_length: int = 10,
        pool_time_length: int = 3,
        pool_stride: int = 3,
        dropout: float = 0.5
    ):
        """
        Args:
            n_channels: Number of EEG channels
            n_timepoints: Number of time samples
            n_classes: Number of output classes
            n_filters: Number of filters in each block
            filter_time_length: Length of temporal filters
            pool_time_length: Length of pooling window
            pool_stride: Stride of pooling
            dropout: Dropout probability
        """
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        
        # First block: temporal + spatial convolution
        self.temporal_conv = nn.Conv2d(
            1, n_filters[0],
            kernel_size=(1, filter_time_length),
            stride=1,
            bias=False
        )
        
        self.spatial_conv = nn.Conv2d(
            n_filters[0], n_filters[0],
            kernel_size=(n_channels, 1),
            stride=1,
            bias=False
        )
        
        self.bn1 = nn.BatchNorm2d(n_filters[0], momentum=0.1)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, pool_time_length), stride=(1, pool_stride))
        self.dropout1 = nn.Dropout(dropout)
        
        # Subsequent blocks
        self.blocks = nn.ModuleList()
        in_channels = n_filters[0]
        
        for out_channels in n_filters[1:]:
            block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, (1, filter_time_length), bias=False),
                nn.BatchNorm2d(out_channels, momentum=0.1),
                nn.ELU(),
                nn.MaxPool2d((1, pool_time_length), stride=(1, pool_stride)),
                nn.Dropout(dropout)
            )
            self.blocks.append(block)
            in_channels = out_channels
        
        # Calculate feature size
        feature_size = self._get_feature_size()
        
        # Classifier
        self.classifier = nn.Linear(feature_size, n_classes)
    
    def _get_feature_size(self) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            x = self._forward_features(x)
            return x.numel()
    
    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # First block
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Subsequent blocks
        for block in self.blocks:
            x = block(x)
        
        return x
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self._forward_features(x)
        x = x.flatten(start_dim=1)
        x = self.classifier(x)
        
        return x


class ResBlock(nn.Module):
    """Residual block for EEG processing."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        dropout: float = 0.3
    ):
        super().__init__()
        
        padding = kernel_size // 2
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=(0, padding), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, (1, kernel_size), padding=(0, padding), bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.dropout = nn.Dropout(dropout)
        
        # Skip connection
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.elu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = out + identity
        out = F.elu(out)
        
        return out


class EEGResNet(nn.Module):
    """
    ResNet-style architecture for EEG classification.
    
    Uses residual connections to enable training of deeper networks.
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_classes: int = 4,
        channels: Tuple[int, ...] = (32, 64, 128, 256),
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        
        # Input projection
        self.input_conv = nn.Conv2d(1, channels[0], (1, 15), padding=(0, 7), bias=False)
        self.input_bn = nn.BatchNorm2d(channels[0])
        
        # Spatial reduction
        self.spatial_conv = nn.Conv2d(channels[0], channels[0], (n_channels, 1), bias=False)
        self.spatial_bn = nn.BatchNorm2d(channels[0])
        
        # Residual blocks
        self.blocks = nn.ModuleList()
        in_ch = channels[0]
        
        for out_ch in channels:
            self.blocks.append(ResBlock(in_ch, out_ch, dropout=dropout))
            self.blocks.append(nn.AvgPool2d((1, 2)))
            in_ch = out_ch
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels[-1], n_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Input projection
        x = self.input_conv(x)
        x = self.input_bn(x)
        x = F.elu(x)
        
        # Spatial reduction
        x = self.spatial_conv(x)
        x = self.spatial_bn(x)
        x = F.elu(x)
        
        # Residual blocks
        for block in self.blocks:
            x = block(x)
        
        # Global pooling and classify
        x = self.global_pool(x)
        x = x.flatten(start_dim=1)
        x = self.dropout(x)
        x = self.classifier(x)
        
        return x


if __name__ == '__main__':
    # Test models
    print("Testing ConvNet models...")
    
    batch_size = 16
    n_channels = 64
    n_timepoints = 656
    n_classes = 4
    
    x = torch.randn(batch_size, n_channels, n_timepoints)
    
    # Test ShallowConvNet
    model = ShallowConvNet(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)
    out = model(x)
    print(f"ShallowConvNet output shape: {out.shape}")
    print(f"ShallowConvNet parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test DeepConvNet
    model2 = DeepConvNet(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)
    out2 = model2(x)
    print(f"DeepConvNet output shape: {out2.shape}")
    print(f"DeepConvNet parameters: {sum(p.numel() for p in model2.parameters()):,}")
    
    # Test EEGResNet
    model3 = EEGResNet(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)
    out3 = model3(x)
    print(f"EEGResNet output shape: {out3.shape}")
    print(f"EEGResNet parameters: {sum(p.numel() for p in model3.parameters()):,}")
