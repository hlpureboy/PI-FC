"""
Loss functions for brain functional connectivity analysis.

This module contains various loss functions used in the PIFC framework:
- Contrastive losses for self-supervised learning
- Pearson correlation losses for feature alignment
- Masked losses for handling missing data
- Regularization losses for structure preservation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from lightly.loss import NTXentLoss


def pearson_loss_batch_dim1(y_true, y_pred):
    """
    Calculate Pearson correlation coefficient loss for batch_size x 1 tensors.
    Treats the entire batch as a sequence to compute correlation.
    
    Args:
        y_true: shape (batch_size, 1) true values
        y_pred: shape (batch_size, 1) predicted values
    Returns:
        loss: scalar loss value (1 - correlation coefficient)
    """
    y_true = y_true.view(-1)
    y_pred = y_pred.view(-1)
    
    mask = ~torch.isnan(y_true)
    y_true_valid = y_true[mask]
    y_pred_valid = y_pred[mask]
    
    if y_true_valid.size(0) < 2:
        return torch.tensor(0.0, device=y_true.device)
    
    n = y_true_valid.size(0)
    mu_x = torch.mean(y_true_valid)
    mu_y = torch.mean(y_pred_valid)
    
    x_centered = y_true_valid - mu_x
    y_centered = y_pred_valid - mu_y
    
    cov = torch.sum(x_centered * y_centered) / (n - 1)
    std_x = torch.sqrt(torch.sum(x_centered**2) / (n - 1))
    std_y = torch.sqrt(torch.sum(y_centered**2) / (n - 1))
    
    r = cov / (std_x * std_y + 1e-8)
    
    if torch.isnan(r) or torch.isinf(r):
        r = torch.tensor(0.0, device=y_true.device)
    
    r = torch.clamp(r, -1.0, 1.0)
    loss = 1 - r
    
    return loss


def pearson_loss(y_true, y_pred):
    """
    Calculate Pearson correlation coefficient loss for each sample's features.
    
    Args:
        y_true: shape (batch_size, feature_dim)
        y_pred: shape (batch_size, feature_dim)
    Returns:
        loss: average loss value
    """
    if y_true.dim() == 1:
        y_true = y_true.unsqueeze(1)
    if y_pred.dim() == 1:
        y_pred = y_pred.unsqueeze(1)
    
    mask = ~torch.isnan(y_true)
    count = mask.sum(dim=1, keepdim=True).float()
    valid_mask = (count > 0)
    safe_count = torch.max(count, torch.ones_like(count))
    
    y_true_sum = torch.sum(torch.where(mask, y_true, torch.zeros_like(y_true)), dim=1, keepdim=True)
    y_pred_sum = torch.sum(torch.where(mask, y_pred, torch.zeros_like(y_pred)), dim=1, keepdim=True)
    
    mu_x = y_true_sum / safe_count
    mu_y = y_pred_sum / safe_count
    
    x_centered = torch.where(mask, y_true - mu_x, torch.zeros_like(y_true))
    y_centered = torch.where(mask, y_pred - mu_y, torch.zeros_like(y_pred))
    
    cov = torch.sum(x_centered * y_centered, dim=1)
    std_x = torch.sqrt(torch.sum(x_centered**2, dim=1) + 1e-8)
    std_y = torch.sqrt(torch.sum(y_centered**2, dim=1) + 1e-8)
    
    r = cov / (std_x * std_y)
    r = torch.where(torch.isnan(r) | torch.isinf(r), torch.zeros_like(r), r)
    r = torch.clamp(r, -1.0, 1.0)
    
    sample_losses = 1 - r
    
    if not torch.any(valid_mask.squeeze()):
        return torch.tensor(0.0, device=y_true.device)
    
    valid_losses = sample_losses[valid_mask.squeeze()]
    loss = torch.mean(valid_losses)
    
    return loss


def masked_mse_loss(y_pred, y_true):
    """
    Calculate column-wise MSE loss with NaN masking.
    
    Args:
        y_pred: predicted values, shape (n, m)
        y_true: target values, shape (n, m), may contain NaN
    Returns:
        loss: scalar loss value representing average MSE across all columns
    """
    mask = ~torch.isnan(y_true)
    y_true_masked = torch.where(mask, y_true, torch.zeros_like(y_true))
    y_pred_masked = torch.where(mask, y_pred, torch.zeros_like(y_pred))
    
    se = (y_pred_masked - y_true_masked) ** 2
    sum_se = torch.sum(se, dim=0)
    count = torch.sum(mask.float(), dim=0)
    count = torch.clamp(count, min=1.0)
    
    mse_per_column = sum_se / count
    loss = torch.mean(mse_per_column)
    return loss


def regularization_loss(out0, out1, relation_matrix):
    """
    Calculate graph-based regularization loss to align embeddings with relation matrix.
    
    Args:
        out0: first view embeddings [batch_size, embedding_dim]
        out1: second view embeddings [batch_size, embedding_dim]
        relation_matrix: sample relation matrix [batch_size, batch_size]
    Returns:
        graph_loss: graph-based regularization loss
    """
    batch_size = out0.shape[0]
    
    out0_norm = F.normalize(out0, dim=1)
    out1_norm = F.normalize(out1, dim=1)

    logits_00 = torch.mm(out0_norm, out0_norm.t())
    logits_01 = torch.mm(out0_norm, out1_norm.t())
    logits_11 = torch.mm(out1_norm, out1_norm.t())
    
    diag_mask = torch.eye(batch_size, device=out0.device, dtype=torch.bool)
    
    logits_00_no_diag = logits_00.masked_select(~diag_mask).view(batch_size, -1)
    logits_11_no_diag = logits_11.masked_select(~diag_mask).view(batch_size, -1)
    relation_matrix_self = relation_matrix.masked_select(~diag_mask).view(batch_size, -1)
    
    logits_combined_0 = torch.cat([logits_01, logits_00_no_diag], dim=1)
    logits_combined_1 = torch.cat([logits_01.t(), logits_11_no_diag], dim=1)
    
    relation_combined_0 = torch.cat([relation_matrix, relation_matrix_self], dim=1)
    relation_combined_1 = torch.cat([relation_matrix, relation_matrix_self], dim=1)
    
    all_logits = torch.cat([logits_combined_0, logits_combined_1], dim=0)
    all_relations = torch.cat([relation_combined_0, relation_combined_1], dim=0)
    
    relation_max = all_relations.max().detach()
    if relation_max > 0:
        all_relations = all_relations / relation_max
    all_relations = torch.clamp(all_relations, min=0)
    
    total_elements = all_logits.numel()
    if total_elements > 0:
        graph_loss = torch.sum(torch.abs(all_relations - all_logits)) / total_elements
    else:
        graph_loss = torch.tensor(0.0, device=out0.device)
    
    return graph_loss


def global_mean_loss(embeddings, global_mu=None, momentum=0.9, 
                    target_similarity=0.8, dispersion_weight=1, scale_factor=1):
    """
    Calculate global mean loss considering hypersphere distribution.
    
    Args:
        embeddings: model output embeddings, shape (batch_size, embed_dim)
        global_mu: global mean vector (optional)
        momentum: momentum for moving average update
        target_similarity: target cosine similarity
        dispersion_weight: weight for dispersion loss
        scale_factor: scale factor for total loss
    Returns:
        loss: loss value
        global_mu: updated global mean
    """
    embeddings_normalized = F.normalize(embeddings, p=2, dim=1)
    batch_mu = torch.mean(embeddings_normalized, dim=0)
    batch_mu = F.normalize(batch_mu.unsqueeze(0), p=2, dim=1).squeeze(0)
    
    if global_mu is not None:
        global_mu = momentum * global_mu + (1 - momentum) * batch_mu.detach()
        global_mu = F.normalize(global_mu.unsqueeze(0), p=2, dim=1).squeeze(0)
        mu = global_mu
    else:
        mu = batch_mu
    
    cosine_similarities = torch.sum(embeddings_normalized * mu, dim=1)
    centered_similarities = (cosine_similarities - target_similarity) ** 2
    similarity_loss = torch.mean(centered_similarities)
    
    batch_size = embeddings.size(0)
    similarity_matrix = torch.mm(embeddings_normalized, embeddings_normalized.t())
    
    mask = torch.eye(batch_size, device=embeddings.device)
    masked_similarities = similarity_matrix * (1.0 - mask)
    
    dispersion_loss = torch.sum(masked_similarities) / (batch_size * (batch_size - 1))
    
    combined_loss = similarity_loss + dispersion_weight * dispersion_loss
    loss = scale_factor * combined_loss
    return loss, global_mu


def structure_loss(features, gold_standard):
    """
    Calculate structure preservation loss.
    
    Args:
        features: network output representations [B, D]
        gold_standard: gold standard representations (static_fc) [B, D]
    Returns:
        loss: structure preservation loss
    """
    features_norm = F.normalize(features, p=2, dim=1)
    gold_norm = F.normalize(gold_standard, p=2, dim=1)
    
    sim_features = torch.mm(features_norm, features_norm.t())
    sim_gold = torch.mm(gold_norm, gold_norm.t())
    
    loss = F.mse_loss(sim_features, sim_gold)
    return loss


class WarmupDynamicLoss(nn.Module):
    def __init__(self, warmup_epochs=5, max_lambda=0.5, temp=0.1, device=torch.device('cuda:0')):
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.max_lambda = max_lambda
        self.temp = temp
        
        # 可学习的lambda参数
        self.lambda_param = nn.Parameter(torch.tensor(0.0)).to(device)
        
        # 注册缓冲区存储训练状态
        self.register_buffer('current_epoch', torch.tensor(0).to(device))
    
    def set_epoch(self, epoch):
        self.current_epoch.fill_(epoch)
    
    def forward(self, mse_loss, pearson_loss):
        # 阶段判断
        if self.current_epoch < self.warmup_epochs:
            # 纯Pearson阶段
            with torch.no_grad():
                self.lambda_param.fill_(0.0)
            return pearson_loss
        else:
            
            if self.lambda_param > self.max_lambda:
                self.lambda_param = self.max_lambda
            else:
                self.lambda_param = self.lambda_param+ 0.01
            return (1-self.lambda_param) * mse_loss + ( self.lambda_param) * pearson_loss