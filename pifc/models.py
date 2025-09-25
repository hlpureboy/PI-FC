"""
Neural network models for brain functional connectivity analysis.

This module contains the core models used in the PIFC framework:
- BasicCNN: Convolutional neural network for feature extraction
- DownStream: Multi-task prediction head (age, gender)
- Rebuild: Reconstruction network for self-supervised learning
"""

import torch
from torch import nn
from torch.nn import functional as F


def create_conv_block(in_channels: int, out_channels: int, kernel_size: int, 
                     norm='batch', act='relu', dropout=0, bias=True):
    """Create a convolutional block with normalization, activation and dropout."""
    if norm == 'batch':
        norm_layer = nn.BatchNorm1d(271)
    elif norm == 'layer':
        norm_layer = nn.LayerNorm(271)
    elif norm == 'instance':
        norm_layer = nn.InstanceNorm1d(271)
    else:
        norm_layer = nn.Identity()
        
    if act == 'relu':
        act_layer = nn.ReLU()
    elif act == 'leaky_relu':
        act_layer = nn.LeakyReLU(0.33)
    elif act == 'elu':
        act_layer = nn.ELU()
    else:
        act_layer = nn.Identity()
        
    if dropout > 0:
        dropout_layer = nn.Dropout(dropout)
    else:
        dropout_layer = nn.Identity()

    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel_size, bias=bias),
        norm_layer,
        act_layer,
        dropout_layer
    )


class ConvBlock(nn.Module):
    """Convolutional block with residual connections."""
    
    def __init__(self, in_channels, out_channels, kernel=3, pool=None):
        super().__init__()
        padding = (kernel - 1) // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel, padding=padding),
            nn.LayerNorm([out_channels, 1]),
            nn.ELU(),
            nn.Dropout(0.2)
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.pool = nn.MaxPool1d(pool) if pool else None

    def forward(self, x):
        residual = x
        x = self.block(x)
        if self.downsample:
            residual = self.downsample(residual)
        x += residual
        if self.pool:
            x = self.pool(x)
        return x


class BasicCNN(nn.Module):
    """Basic CNN model for functional connectivity feature extraction."""
    
    def __init__(self, layers, roi_num, kernel_size: int, norm='batch', 
                 act='relu', dropout=0, bias=True):
        super(BasicCNN, self).__init__()
        self.layers = layers
        self.kernel_size = kernel_size
        self.norm = norm
        self.act = act
        self.dropout = dropout
        self.bias = bias
        self.conv = nn.ModuleList()
        
        for i in range(1, len(layers)):
            self.conv.append(
                create_conv_block(layers[i-1], layers[i], kernel_size, norm, act, dropout, bias)
            )
        self.fusion = nn.Linear(layers[-1] * roi_num, 2048)

    def forward(self, x):
        b, _ = x.shape
        zeros_tensor = torch.ones(b, 271, 271, device=x.device).float()
        triu_indices = torch.triu_indices(271, 271, offset=1)
        zeros_tensor[:, triu_indices[0], triu_indices[1]] = x
        zeros_tensor = zeros_tensor + zeros_tensor.transpose(1, 2)
        x = zeros_tensor

        for conv in self.conv:
            x = conv(x)
        x = x.view(b, -1)
        x = self.fusion(x)
        return x

    def features(self, x):
        """Extract features without final projection."""
        b, _ = x.shape
        zeros_tensor = torch.ones(b, 271, 271, device=x.device).float()
        triu_indices = torch.triu_indices(271, 271, offset=1)
        zeros_tensor[:, triu_indices[0], triu_indices[1]] = x
        zeros_tensor = zeros_tensor + zeros_tensor.transpose(1, 2)
        x = zeros_tensor

        for conv in self.conv:
            x = conv(x)
            
        embedding = x.view(b, -1)
        embedding2 = self.fusion(embedding)
        return torch.cat([embedding, embedding2], dim=1)


class DownStream(nn.Module):
    """Multi-task prediction head for age and gender prediction."""
    
    def __init__(self, input_dim, hidden_dim, dropout=0, bias=True):
        super(DownStream, self).__init__()
        self.share_embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=bias),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.LeakyReLU(),
        )
        self.regress_head = nn.Linear(hidden_dim, 1)
        self.gender_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.share_embedding(x)
        regress = self.regress_head(x)
        gender = self.gender_head(x)
        return regress, gender

    def features(self, x):
        """Extract shared embeddings."""
        return self.share_embedding(x)


class Rebuild(nn.Module):
    """Reconstruction network for self-supervised learning."""
    
    def __init__(self, hidden_dim, output_dim):
        super(Rebuild, self).__init__()
        self.hidden = hidden_dim
        self.output = output_dim
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 5120),
            nn.BatchNorm1d(5120),
            nn.LeakyReLU(),
            nn.Linear(5120, output_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.fc(x)


class UnifiedModel(nn.Module):
    """Unified model combining encoder, downstream tasks and reconstruction."""
    
    def __init__(self, encoder, downstream, rebuild):
        super(UnifiedModel, self).__init__()
        self.encoder = encoder
        self.downstream = downstream
        self.rebuild = rebuild

    def forward(self, x):
        features = self.encoder(x)
        features2 = self.encoder.features(x)
        age, gender = self.downstream(features2)
        rebuild = self.rebuild(features2)
        return features, age, gender, rebuild

    def features(self, x):
        """Extract shared features."""
        x = self.encoder.features(x)
        x = self.downstream.share_embedding(x)
        return x