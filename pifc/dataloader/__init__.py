"""
Data loading modules for various neuroimaging datasets.

This package contains:
- Individual dataset classes (HCP, CAMCAN, GSP, etc.)
- FCDataset: Unified dataset interface
- CSV loaders for participant and behavioral data
"""

from .camcan import CAMCAN
from .gsp import GSP
from .hbn import HBN
from .hcp import HCP
from .hcpd import HCPD
from .ukb import UKB
from .chcp import CHCP
from .hcpep import HCPEP
from ._data_loder import FCDataset, DatasetRegistry
from .csv_loader import *
