import random
import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def accuracy(x1, x2):
    """
    Calculate contrastive accuracy between two feature sets.
    
    Args:
        x1: first set of features
        x2: second set of features
    Returns:
        accuracy: top-1 accuracy of contrastive matching
    """
    x1 = F.normalize(x1, dim=1)
    x2 = F.normalize(x2, dim=1)
    
    logits = torch.mm(x1, x2.T)
    labels = torch.arange(logits.shape[0]).long().to(logits.device)
    top1 = (logits.argmax(dim=1) == labels).float().mean()
    return top1.detach().item()


def replace_inf_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """
    Safely replace infinite values in tensor.
    
    Args:
        tensor: input tensor (supports CPU/CUDA)
    Returns:
        processed tensor with no inf values
    """
    processed = tensor.detach().clone()
    inf_mask = torch.isinf(processed)
    
    if not torch.any(~inf_mask):
        raise ValueError("Tensor contains only infinite values")
    
    finite_vals = processed[~inf_mask]
    max_val = torch.max(finite_vals, dim=0).values
    min_val = torch.min(finite_vals, dim=0).values
    
    if processed.dim() > 1:
        max_val = max_val.view(-1, *([1]*(processed.dim()-1)))
        min_val = min_val.view(-1, *([1]*(processed.dim()-1)))
    
    positive_inf_mask = (processed == float('inf'))
    negative_inf_mask = (processed == -float('inf'))
    
    processed = torch.where(positive_inf_mask, max_val.to(processed.device), processed)
    processed = torch.where(negative_inf_mask, min_val.to(processed.device), processed)
    
    if torch.any(torch.isnan(processed)):
        raise RuntimeError("NaN values generated during replacement")
    
    return processed


def fill_nan_with_column_mean(tensor: torch.Tensor) -> torch.Tensor:
    """
    Fill NaN values with column means.
    
    Args:
        tensor: input tensor [batch_size, num_features]
    Returns:
        tensor with NaN values filled
    """
    if not torch.isnan(tensor).any():
        return tensor
    
    col_means = torch.nanmean(tensor, dim=0)
    nan_mask = torch.isnan(tensor)
    
    filled_tensor = torch.where(
        nan_mask,
        col_means.expand_as(tensor),
        tensor
    )
    
    return filled_tensor


def normalize_columns(data):
    """
    Normalize data columns (z-score normalization).
    
    Args:
        data: input data array
    Returns:
        normalized_data: z-score normalized data
        means: column means
        stds: column standard deviations
    """
    means = np.nanmean(data, axis=0)
    stds = np.nanstd(data, axis=0)
    
    stds[stds == 0] = 1
    normalized_data = (data - means) / stds
    
    return normalized_data, means, stds


def apply_normalization(new_data, means, stds):
    """
    Apply pre-computed normalization to new data.
    
    Args:
        new_data: data to normalize
        means: pre-computed means
        stds: pre-computed standard deviations
    Returns:
        normalized_data: normalized data
    """
    normalized_data = (new_data - means) / stds
    return normalized_data


def calculate_total_gradient_norm(model):
    """
    Calculate total gradient norm across all model parameters.
    
    Args:
        model: PyTorch model
    Returns:
        total_norm: L2 norm of all gradients
    """
    total_norm = 0
    for param in model.parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    return total_norm


def check_gradients(named_parameters):
    """
    Check for NaN or Inf gradients in model parameters.
    
    Args:
        named_parameters: model named parameters iterator
    Returns:
        has_nan: boolean indicating presence of invalid gradients
    """
    has_nan = False
    for name, param in named_parameters:
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                print(f"NaN gradient in {name}")
                has_nan = True
            if torch.isinf(param.grad).any():
                print(f"Inf gradient in {name}")
                has_nan = True
    return has_nan


def corr2_coeff(A, B):
    """
    Calculate correlation coefficient between two matrices.
    
    Args:
        A: first matrix
        B: second matrix
    Returns:
        correlation coefficient matrix
    """
    A = A.T
    B = B.T
    
    A = np.nan_to_num(A, nan=0.0)
    B = np.nan_to_num(B, nan=0.0)
    
    A_mean = A.mean(axis=1, keepdims=True)
    B_mean = B.mean(axis=1, keepdims=True)
    
    A_mA = A - A_mean
    B_mB = B - B_mean
    
    ssA = (A_mA ** 2).sum(axis=1)
    ssB = (B_mB ** 2).sum(axis=1)
    
    ssA[ssA == 0] = 1e-8
    ssB[ssB == 0] = 1e-8
    
    corr = np.dot(A_mA, B_mB.T) / np.sqrt(np.dot(ssA[:, None], ssB[None]))
    return np.clip(corr, -1.0, 1.0)