# PI-FC: Pre-training Individual-specific Functional Connectome through State-invariant Contrastive Learning

A deep learning framework that leverages state-invariant contrastive learning to extract stable individual brain signatures from functional MRI data, addressing fundamental challenges in precision neuroimaging and clinical translation.This GitHub repository provides an overview of the research concept as well as a detailed implementation of the proposed framework.


![workflow](./fig/YJ_model_S1.jpg)

## Dependencies

```bash
# Clone repository
git clone https://github.com/hlpureboy/PI-FC.git
cd pifc_train

# Install dependencies
pip install -r requirements.txt
```

### Core Requirements

#### Deep Learning Framework
- **PyTorch ≥ 1.9.0**: Core deep learning framework with CUDA support
- **torchvision ≥ 0.10.0**: Computer vision utilities for PyTorch

#### Scientific Computing
- **numpy ≥ 1.21.0**: Numerical computing foundation
- **scipy ≥ 1.7.0**: Scientific computing algorithms
- **pandas ≥ 1.3.0**: Data manipulation and analysis
- **scikit-learn ≥ 1.0.0**: Machine learning algorithms and utilities

#### Specialized PI-FC Components
- **lightly ≥ 1.2.0**: Contrastive learning utilities (NTXentLoss)
- **nilearn ≥ 0.8.0**: Neuroimaging data preprocessing and analysis
- **h5py ≥ 3.1.0**: Large-scale neuroimaging data storage and retrieval

#### Experiment Management
- **wandb ≥ 0.12.0**: Experiment tracking and visualization (offline mode supported)
- **tqdm ≥ 4.62.0**: Progress monitoring for training loops

#### Analysis and Visualization
- **matplotlib ≥ 3.4.0**: Scientific plotting and visualization
- **seaborn ≥ 0.11.0**: Statistical data visualization
- **tabulate ≥ 0.8.0**: Table formatting for result presentation

## Usage

### Training Commands

#### PI-FC: Multi-Site State-Invariant Learning
```bash
cd training/pifc_train/
python basic_training.py <dataset_name>
```
*Core demographic predictions (age, gender) with functional connectivity reconstruction*
#### Config On yourself Dataset
- Config timeseries paths: you have to change the path of `DatasetRegistry` in  'pifc/datatloader/_data_loader.py'
- Config behavioral csvs: you have to change the csv paths in 'pifc/dataloader/csv_loader.py'


## Citation


```bibtex
@article{Peng, Y. et al. PI-FC: Pre-training Individual-specific Functional Connectome through State-invariant Contrastive Learning. bioRxiv 2025.09.21.677570 (2025) doi:10.1101/2025.09.21.677570.
}
```

## License

This project is released under the MIT License. See LICENSE file for details.

## Acknowledgments

We thank the neuroimaging community for open data sharing through HCP, UKBB, Cam-CAN, and other major initiatives that made this research possible. Special recognition to the thousands of research participants who contributed to advancing precision neuroimaging.