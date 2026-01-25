
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce

# ==========================================
# EEGNet Implementation
# ==========================================
class EEGNet(nn.Module):
    def __init__(self, nb_classes, Chans=64, Samples=656, 
                 dropoutRate=0.5, kernLength=64, F1=8, 
                 D=2, F2=16, norm_rate=0.25, dropoutType='Dropout'):
        super(EEGNet, self).__init__()
        self.nb_classes = nb_classes
        self.Chans = Chans
        self.Samples = Samples
        self.dropoutRate = dropoutRate
        self.kernLength = kernLength
        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.norm_rate = norm_rate
        self.dropoutType = dropoutType
        
        # Block 1
        self.conv1 = nn.Conv2d(1, F1, (1, kernLength), padding=(0, kernLength//2), bias=False)
        self.batchnorm1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1*D, (Chans, 1), groups=F1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(F1*D)
        self.activation = nn.ELU()
        self.avg_pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropoutRate)
        
        # Block 2
        self.separable = nn.Conv2d(F1*D, F2, (1, 16), padding=(0, 8), bias=False)
        self.batchnorm3 = nn.BatchNorm2d(F2)
        self.avg_pool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropoutRate)
        
        self.flatten = nn.Flatten()
        
        # Calculate output size to define linear layer
        # Output after pooling:
        # T1 = Samples // 4
        # T2 = T1 // 8 = Samples // 32
        # Final T = 656 // 32 = 20.5 -> 20
        self.final_time_points = Samples // 32 
        self.dense = nn.Linear(F2 * self.final_time_points, nb_classes)

    def forward(self, x):
        # Input: (N, 1, C, T)
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.depthwise(x)
        x = self.batchnorm2(x)
        x = self.activation(x)
        x = self.avg_pool1(x)
        x = self.dropout1(x)
        
        x = self.separable(x)
        x = self.batchnorm3(x)
        x = self.activation(x)
        x = self.avg_pool2(x)
        x = self.dropout2(x)
        
        x = self.flatten(x)
        x = self.dense(x)
        return x

# ==========================================
# EEG-Conformer Implementation (Simplified SOTA adaptation)
# ==========================================
class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40):
        super().__init__()
        # Using shallow convs similar to EEGNet start
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (22, 1), (1, 1)), # NOTE: 22 assumes specific channel set, likely need adjustment for 64
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 75), (1, 15)),
            nn.Dropout(0.5),
        )
        # 64 channels case:
        # We need to adjust kernel size to match channel count if we want full temporal conv
        # Or use a generic Conv2d over channels
        
        # Let's use a more robust embedding for general case
        self.projection = nn.Sequential(
            nn.Conv2d(1, emb_size, (1, 25), stride=(1, 1)),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            # Cross-channel conv
            nn.Conv2d(emb_size, emb_size, (64, 1), stride=(1, 1)), # 64 is num channels
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
            nn.AvgPool2d((1, 5), stride=(1, 5)) # Downsample time
        )
        
    def forward(self, x):
        # x: (B, 1, C, T)
        x = self.projection(x) # (B, E, 1, T')
        x = x.squeeze(2) # (B, E, T')
        x = x.permute(0, 2, 1) # (B, T', E)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)
        
    def forward(self, x, mask=None):
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys) # batch, num_heads, query_len, key_len
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)
            
        scaling = self.emb_size ** (1/2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        
        out = torch.einsum('bhal, bhlv -> bhav', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out

class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        
    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        return x + res

class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, dropout):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * emb_size, emb_size),
        )

class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size, num_heads=10, drop_p=0.5, forward_expansion=4, forward_drop_p=0.5):
        super().__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size, expansion=forward_expansion, dropout=forward_drop_p),
                nn.Dropout(drop_p)
            )
            ))

class EEGConformer(nn.Module):
    def __init__(self, nb_classes=4, Chans=64, Samples=656, emb_size=40, depth=4, num_heads=4):
        super().__init__()
        self.embedding = PatchEmbedding(emb_size)
        
        self.transformer = nn.Sequential(
            *[TransformerEncoderBlock(emb_size, num_heads=num_heads) for _ in range(depth)]
        )
        
        self.classifier = nn.Sequential(
            Reduce('b n e -> b e', reduction='mean'),
            nn.Linear(emb_size, nb_classes)
        )
        
    def forward(self, x):
        # x: (N, 1, C, T)
        x = self.embedding(x)
        x = self.transformer(x)
        x = self.classifier(x)
        return x

# ==========================================
# ShallowConvNet Implementation
# ==========================================
class ShallowConvNet(nn.Module):
    def __init__(self, nb_classes, Chans=64, Samples=656, dropoutRate=0.5):
        super(ShallowConvNet, self).__init__()
        # Block 1: Temporal Conv
        self.conv1 = nn.Conv2d(1, 40, (1, 25), bias=False)
        
        # Block 2: Spatial Conv
        self.conv2 = nn.Conv2d(40, 40, (Chans, 1), bias=False)
        self.batchnorm = nn.BatchNorm2d(40)
        
        # Pooling: Mean pooling (approx square->pool->log)
        # Standard ShallowConvNet uses Square -> AvgPool -> Log
        # We will use ELU -> AvgPool for stability and similarity
        self.activation = nn.ELU() 
        self.avg_pool = nn.AvgPool2d((1, 75), (1, 15))
        self.dropout = nn.Dropout(dropoutRate)
        
        # Output size calc
        # T_in = 656
        # After conv1 (1, 25): T = 656 - 25 + 1 = 632
        # After conv2: T = 632
        # After pool (1, 75), stride 15:
        # T_out = floor((632 - 75)/15) + 1 = floor(557/15) + 1 = 37 + 1 = 38
        
        self.final_time_points = 38 # Tune this if input size changes
        self.dense = nn.Linear(40 * self.final_time_points, nb_classes)

    def forward(self, x):
        # x: (N, 1, C, T)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.batchnorm(x)
        x = x * x # Square
        x = self.avg_pool(x)
        x = torch.log(torch.clamp(x, min=1e-6)) # Log
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = self.dense(x)
        return x

# ==========================================
# ATCNet Implementation (Simplified)
# ==========================================
class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=self.padding, dilation=dilation)

    def forward(self, x):
        x = self.conv(x)
        return x[:, :, :-self.padding] if self.padding > 0 else x

class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout=0.2):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu1 = nn.ELU()
        self.dropout1 = nn.Dropout(dropout)
        
        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu2 = nn.ELU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        
    def forward(self, x):
        res = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        return out + res

class ATCNet(nn.Module):
    def __init__(self, nb_classes, Chans=64, Samples=656, emb_size=32, num_heads=4):
        super().__init__()
        
        # 1. Conv Block (Representation Learning)
        self.conv1 = nn.Conv2d(1, 16, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, (Chans, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool = nn.AvgPool2d((1, 8))
        self.dropout = nn.Dropout(0.5)
        
        # Features shape: (N, 32, 1, T/8) -> (N, 32, T')
        
        # 2. TCN (Temporal Modeling)
        self.tcn = nn.Sequential(
            TCNBlock(32, 32, kernel_size=3, dilation=1),
            TCNBlock(32, 32, kernel_size=3, dilation=2),
            TCNBlock(32, 32, kernel_size=3, dilation=4)
        )
        
        # 3. Attention
        self.mha = nn.MultiheadAttention(embed_dim=32, num_heads=num_heads, batch_first=True)
        
        # Classifier
        self.flatten = nn.Flatten()
        # Input samples 656 / 8 = 82
        self.dense = nn.Linear(32 * 82, nb_classes)

    def forward(self, x):
        # x: (N, 1, C, T)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # Reshape for TCN: (N, C, T)
        x = x.squeeze(2) 
        
        x = self.tcn(x)
        
        # Reshape for Attention: (N, T, C)
        x_perm = x.permute(0, 2, 1)
        # MHA expects (N, L, E)
        attn_out, _ = self.mha(x_perm, x_perm, x_perm)
        x = attn_out.permute(0, 2, 1) # Back to (N, C, T) for consistency or flatten
        
        x = self.flatten(x)
        x = self.dense(x)
        return x
