# HCP Experimental Module

This module contains experimental analysis and evaluation scripts specifically for the Human Connectome Project (HCP) dataset, focusing on different aspects of functional connectivity analysis and PI-FC model evaluation.

## Overview

The `hcp_exp` module provides specialized tools for HCP data processing and analysis, including short-time window analysis, state-based clustering, task-specific evaluations, and brain state classification experiments. These experiments explore various aspects of the PI-FC framework's performance on HCP data.

## Structure

### `short/`
Short-time window functional connectivity analysis:

- **`hcp_krr_cov_prepare.py`** - Prepares HCP data for kernel ridge regression analysis
  - Extracts short-window FC from HCP timeseries data (default: 50 TRs)
  - Generates feature matrices and behavioral CSV files
  - Integrates with MATLAB-based KRR analysis pipeline
  - Supports cognitive prediction tasks (e.g., PMAT24_A_CR)

- **`1.run.py`**, **`2.run_age.py`**, **`3.run_gender.py`** - Automated execution scripts
  - Age and gender prediction using short-window FC
  - Batch processing for different cognitive measures

- **`hcp_krr.m`**, **`hcp_krr_cov.m`**, **`hcp_krr_gender.m`** - MATLAB analysis scripts
  - Kernel ridge regression implementation
  - Covariance-based feature extraction
  - Gender-specific analysis pipelines

### `states/`
Brain state clustering and analysis:

- **`get_states.py`** - Brain state identification and clustering
  - Performs K-means clustering on short-window FC patterns (50 TRs)
  - Uses KernelPCA for dimensionality reduction (1000 components)
  - Identifies 4 distinct brain states from HCP resting-state data
  - Generates state-specific FC averages for downstream analysis

- **`hcp_cov_krr.py`** - State-based covariance analysis
- **`init_subs.py`** - Subject initialization for state analysis

### `rest2task/`
Resting-state to task generalization analysis:

- **`hcp_cov_krr.py`** - Cross-paradigm analysis between resting-state and task conditions
- **`run.py`** - Automated execution for rest-to-task experiments

### `alertness/`
Alertness and arousal state analysis:

- **`hcp_krr_cov.m`** - MATLAB implementation for alertness-related analysis
- **`run.py`** - Python wrapper for alertness experiments

### `mix/`
Mixed analysis combining multiple approaches:

- **`hcp_cov_krr_mix.py`** - Combined analysis pipeline
- **`init_subjects.py`** - Subject initialization for mixed experiments

## Dependencies

- Python: NumPy, SciPy, Pandas, Scikit-learn, Nilearn, H5PY
- MATLAB: Required for kernel ridge regression analysis
- **CBIG Toolbox**: Thomas Yeo Lab's computational brain imaging group toolbox
  - Repository: https://github.com/ThomasYeoLab/CBIG
  - Required for advanced neuroimaging analysis functions and KRR implementation

## Notes

This experimental module is specifically designed for HCP data analysis and may require path modifications for different datasets. The integration with MATLAB components requires proper CBIG toolbox installation and path configuration.