"""
CTNet: Convolutional Transformer Network for EEG Motor Imagery Classification

A hybrid architecture combining:
- Convolutional layers for local spatial-temporal feature extraction
- Transformer encoder for global dependency modeling

Reference:
CTNet achieves state-of-the-art results on BCI Competition IV datasets
by leveraging both CNN efficiency and Transformer expressiveness.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for transformer.
    
    Injects position information into the sequence embeddings.
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor, shape (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class LearnablePositionalEncoding(nn.Module):
    """
    Learnable positional encoding.
    
    Often works better than sinusoidal for fixed-length sequences.
    """
    
    def __init__(self, seq_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pos_embed[:, :x.size(1), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism.
    
    Allows the model to attend to different representation subspaces.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        bias: bool = True
    ):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor, shape (batch, seq_len, d_model)
            mask: Optional attention mask
            
        Returns:
            output: Attended tensor
            attention_weights: Attention weights
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        
        # Transpose for attention: (batch, n_heads, seq_len, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Compute attention scores
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.out_proj(attn_output)
        
        return output, attn_weights


class TransformerEncoderLayer(nn.Module):
    """
    Transformer Encoder Layer with pre-norm architecture.
    
    Pre-norm (LayerNorm before attention) is more stable for training.
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        activation: str = 'gelu'
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)
        
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU() if activation == 'gelu' else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm)
        x = x + self.dropout1(attn_out)
        
        # Feed-forward with residual
        x = x + self.ff(self.norm2(x))
        
        return x


class TransformerEncoder(nn.Module):
    """
    Full Transformer Encoder with multiple layers.
    """
    
    def __init__(
        self,
        d_model: int,
        n_layers: int,
        n_heads: int,
        dim_feedforward: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, dim_feedforward, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class ConvBlock(nn.Module):
    """
    Convolutional block for initial feature extraction.
    
    Combines spatial and temporal convolutions to extract
    local patterns from raw EEG signals.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dropout: float = 0.1,
        spatial_conv: bool = False,
        n_electrodes: int = 64
    ):
        super().__init__()
        
        padding = kernel_size // 2
        
        if spatial_conv:
            # Spatial convolution across electrodes
            self.conv = nn.Conv2d(
                in_channels, out_channels,
                kernel_size=(n_electrodes, 1),
                stride=1,
                padding=0,
                bias=False
            )
        else:
            # Temporal convolution
            self.conv = nn.Conv2d(
                in_channels, out_channels,
                kernel_size=(1, kernel_size),
                stride=(1, stride),
                padding=(0, padding),
                bias=False
            )
        
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.elu(x)
        x = self.dropout(x)
        return x


class CTNet(nn.Module):
    """
    Convolutional Transformer Network for EEG Classification.
    
    Architecture:
    1. Temporal convolution for frequency filtering
    2. Spatial convolution for electrode mixing
    3. Additional temporal convolutions for feature refinement
    4. Transformer encoder for global dependencies
    5. Classification head
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_classes: int = 4,
        conv_channels: Tuple[int, ...] = (32, 64, 128),
        kernel_sizes: Tuple[int, ...] = (25, 10, 5),
        n_transformer_layers: int = 4,
        n_heads: int = 8,
        ff_dim: int = 256,
        dropout: float = 0.3
    ):
        """
        Args:
            n_channels: Number of EEG channels
            n_timepoints: Number of time samples
            n_classes: Number of output classes
            conv_channels: Output channels for each conv block
            kernel_sizes: Kernel sizes for temporal convolutions
            n_transformer_layers: Number of transformer layers
            n_heads: Number of attention heads
            ff_dim: Feed-forward dimension in transformer
            dropout: Dropout probability
        """
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        
        # Initial temporal convolution
        self.temporal_conv1 = ConvBlock(
            1, conv_channels[0],
            kernel_size=kernel_sizes[0],
            dropout=dropout
        )
        
        # Spatial convolution
        self.spatial_conv = ConvBlock(
            conv_channels[0], conv_channels[1],
            kernel_size=1,
            dropout=dropout,
            spatial_conv=True,
            n_electrodes=n_channels
        )
        
        # Additional temporal convolutions
        self.temporal_conv2 = ConvBlock(
            conv_channels[1], conv_channels[2],
            kernel_size=kernel_sizes[1],
            stride=2,
            dropout=dropout
        )
        
        self.temporal_conv3 = ConvBlock(
            conv_channels[2], conv_channels[2],
            kernel_size=kernel_sizes[2],
            stride=2,
            dropout=dropout
        )
        
        # Calculate sequence length after convolutions
        seq_len = self._get_seq_len()
        
        # Positional encoding
        self.pos_encoding = LearnablePositionalEncoding(
            seq_len, conv_channels[2], dropout
        )
        
        # Transformer encoder
        self.transformer = TransformerEncoder(
            d_model=conv_channels[2],
            n_layers=n_transformer_layers,
            n_heads=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(conv_channels[2], conv_channels[2] // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(conv_channels[2] // 2, n_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _get_seq_len(self) -> int:
        """Calculate sequence length after conv layers."""
        with torch.no_grad():
            x = torch.zeros(1, 1, self.n_channels, self.n_timepoints)
            x = self.temporal_conv1(x)
            x = self.spatial_conv(x)
            x = self.temporal_conv2(x)
            x = self.temporal_conv3(x)
            return x.shape[-1]
    
    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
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
        
        # Convolutional feature extraction
        x = self.temporal_conv1(x)  # (batch, C1, 64, T)
        x = self.spatial_conv(x)     # (batch, C2, 1, T)
        x = self.temporal_conv2(x)   # (batch, C3, 1, T/2)
        x = self.temporal_conv3(x)   # (batch, C3, 1, T/4)
        
        # Reshape for transformer: (batch, seq_len, d_model)
        x = x.squeeze(2).permute(0, 2, 1)  # (batch, T', C3)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoder
        x = self.transformer(x)
        
        # Global average pooling
        x = x.mean(dim=1)  # (batch, C3)
        
        # Classification
        x = self.classifier(x)
        
        return x
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before classification."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self.temporal_conv1(x)
        x = self.spatial_conv(x)
        x = self.temporal_conv2(x)
        x = self.temporal_conv3(x)
        
        x = x.squeeze(2).permute(0, 2, 1)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        
        return x


class TCFormer(nn.Module):
    """
    Temporal Convolutional Transformer with TCN head.
    
    Combines:
    - Multi-kernel CNN for spatial-temporal features
    - Transformer encoder with grouped query attention
    - Temporal Convolutional Network head with dilated convolutions
    
    Reference: TCFormer (2025) - State-of-the-art on BCI benchmarks.
    """
    
    def __init__(
        self,
        n_channels: int = 64,
        n_timepoints: int = 656,
        n_classes: int = 4,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 4,
        tcn_channels: int = 64,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        
        # Multi-kernel temporal convolution
        self.conv_k3 = nn.Conv2d(1, 32, (1, 3), padding=(0, 1), bias=False)
        self.conv_k5 = nn.Conv2d(1, 32, (1, 5), padding=(0, 2), bias=False)
        self.conv_k7 = nn.Conv2d(1, 32, (1, 7), padding=(0, 3), bias=False)
        self.bn1 = nn.BatchNorm2d(96)
        
        # Spatial convolution
        self.spatial = nn.Conv2d(96, d_model, (n_channels, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(d_model)
        self.pool = nn.AvgPool2d((1, 4))
        
        # Calculate sequence length
        seq_len = n_timepoints // 4
        
        # Positional encoding
        self.pos_enc = LearnablePositionalEncoding(seq_len, d_model, dropout)
        
        # Transformer
        self.transformer = TransformerEncoder(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout
        )
        
        # TCN head with dilated convolutions
        self.tcn = nn.Sequential(
            nn.Conv1d(d_model, tcn_channels, 3, padding=1, dilation=1),
            nn.BatchNorm1d(tcn_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(tcn_channels, tcn_channels, 3, padding=2, dilation=2),
            nn.BatchNorm1d(tcn_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(tcn_channels, tcn_channels, 3, padding=4, dilation=4),
            nn.BatchNorm1d(tcn_channels),
            nn.ReLU(),
        )
        
        # Classifier
        self.classifier = nn.Linear(tcn_channels, n_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Multi-kernel convolution
        x1 = self.conv_k3(x)
        x2 = self.conv_k5(x)
        x3 = self.conv_k7(x)
        x = torch.cat([x1, x2, x3], dim=1)
        x = F.elu(self.bn1(x))
        
        # Spatial convolution
        x = self.spatial(x)
        x = F.elu(self.bn2(x))
        x = self.pool(x)
        
        # Transformer
        x = x.squeeze(2).permute(0, 2, 1)  # (batch, seq, d_model)
        x = self.pos_enc(x)
        x = self.transformer(x)
        
        # TCN head
        x = x.permute(0, 2, 1)  # (batch, d_model, seq)
        x = self.tcn(x)
        
        # Global average pooling and classify
        x = x.mean(dim=-1)
        x = self.classifier(x)
        
        return x


if __name__ == '__main__':
    # Test models
    print("Testing CTNet models...")
    
    batch_size = 16
    n_channels = 64
    n_timepoints = 656
    n_classes = 4
    
    x = torch.randn(batch_size, n_channels, n_timepoints)
    
    # Test CTNet
    model = CTNet(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)
    out = model(x)
    print(f"CTNet output shape: {out.shape}")
    print(f"CTNet parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test TCFormer
    model2 = TCFormer(n_channels=n_channels, n_timepoints=n_timepoints, n_classes=n_classes)
    out2 = model2(x)
    print(f"TCFormer output shape: {out2.shape}")
    print(f"TCFormer parameters: {sum(p.numel() for p in model2.parameters()):,}")
