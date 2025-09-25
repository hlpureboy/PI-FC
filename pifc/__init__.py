"""
PIFC: Pre-training Individual-specific Functional Connectome

A deep learning framework for brain functional connectivity analysis 
supporting multi-view contrastive learning and downstream tasks.

Authors: Yingjie    
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Yingjie"

from .models import BasicCNN, DownStream, Rebuild, UnifiedModel
from .losses import (
    NTXentLoss, pearson_loss, pearson_loss_batch_dim1, 
    masked_mse_loss, regularization_loss, global_mean_loss, 
    structure_loss, WarmupDynamicLoss
)
from .utils import set_seed, accuracy, fill_nan_with_column_mean, replace_inf_tensor
from .dataloader._data_loder import FCDataset, DatasetRegistry
from .dataloader.csv_loader import *
from .dataloader import HCP, CAMCAN, GSP, HBN, HCPD, UKB, CHCP, HCPEP

__all__ = [
    'BasicCNN', 'DownStream', 'Rebuild', 'UnifiedModel',
    'NTXentLoss', 'pearson_loss', 'pearson_loss_batch_dim1', 'masked_mse_loss',
    'regularization_loss', 'global_mean_loss', 'structure_loss', 'WarmupDynamicLoss',
    'set_seed', 'accuracy', 'fill_nan_with_column_mean',
    'replace_inf_tensor', 'FCDataset', 'DatasetRegistry',
    'HCP', 'CAMCAN', 'GSP', 'HBN', 'HCPD', 'UKB', 'CHCP', 'HCPEP',
    'camcan_csv_loader', 'gsp_csv_loader', 'hbn_csv_loader', 'hcp_csv_loader',
    'hcpd_csv_loader', 'ukb_csv_loader', 'chcp_csv_loader', 'hcpep_csv_loader',
]