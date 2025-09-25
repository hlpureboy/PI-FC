# Clinical Module

This module contains the clinical evaluation components of the PI-FC framework, focusing on downstream disease prediction tasks and result analysis.

## Structure

### `downstream/`
Contains scripts for disease prediction using pre-trained PI-FC models:

- **`disease_prediction_v1.py`** - Primary disease prediction pipeline using PI-FC embeddings
  - Supports cross-validation strategies (5-fold for single-center, leave-one-site-out for multi-center)
  - Evaluates across multiple pre-trained models: `hcp`, `hcpd`, `ukb`, `hbn`, `camcan`, `gsp`, `chcp`, `hcpep`
  - Extracts features, age, and gender predictions from PI-FC models
  
- **`disease_prediction_v2.py`** - Enhanced disease prediction using PI-FC+ embeddings
  - Uses improved `Inferv2` model with additional outputs (predicted values, reconstruction)
  - Same cross-validation and multi-model evaluation framework
  
- **`fc_baseline.py`** - Functional connectivity baseline comparisons
  - Direct FC-based classification without PI-FC embeddings
  - Provides performance baselines for comparison
  
- **`downstream.py`** - Core downstream evaluation framework
  - Implements `Downstream` class for standardized model evaluation
  - Supports multiple classification models (LogisticRegression, SVM)
  - Handles both single-center (5×5 cross-validation) and multi-center (leave-one-site-out) strategies
  
- **`infer.py`** - Inference utilities for pre-trained PI-FC models
  - Defines model architectures (`BasicCNN`, neural networks)
  - Implements inference pipelines for extracting embeddings from functional connectivity data

### `analysis/`
Analysis and visualization tools:

- **`classfication_result.py`** - Comprehensive result analysis and visualization
  - Compares performance across FC baselines, PI-FC, and PI-FC+
  - Generates classification metrics (AUC, accuracy, precision, recall, F1, MCC, balanced accuracy)
  - Creates performance comparison tables and visualizations
  
- **`Infer_result.ipynb`** - Jupyter notebook for zero-shot result
