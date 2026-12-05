# ExplainerTFM

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

ExplainerTFM is a novel explainability method. This project provides **fast,
zero-shot feature importance estimation** without requiring access to the
original prediction model, making it ideal for model-agnostic explainability in
tabular data scenarios.

## Key Features

- **Zero-shot Explainability**: Predict feature contributions without retraining or access to the original model
- **Fast Inference**: Leverages TabPFN's efficient transformer architecture for rapid explanations
- **SHAP-compatible**: Uses SHAP values as ground truth for validation and benchmarking
- **Model-agnostic**: Works with any black-box model's predictions
- **Customizable Corrections**: Multiple correction methods (statistical, linear, multiplicative, additive) to improve explanation quality
- **Fine-tuning Support**: Ability to fine-tune the foundation model on custom datasets
- **Comprehensive Metrics**: Built-in evaluation metrics for explanation quality (fidelity, consistency, sensitivity)

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ExplainerTFM.git
cd ExplainerTFM

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- NumPy
- pandas
- scikit-learn
- PyTorch
- TabPFN 2.1.2
- SHAP
- matplotlib
- tqdm

## Quick Start

### Basic Usage

```python
from explainertfm.base import ExplainerTFM
import numpy as np

# Initialize the explainer
explainer = ExplainerTFM(
    model_path="checkpoints/final_model.ckp",
    device="auto",  # Automatically selects GPU/CPU
    r2_threshold=0.9,  # exact linear SHAP when a linear fit of the scores reaches this R^2
    quantile_transform=True,  # map numeric features to their background quantiles
)

# Fit on background data
# X: feature matrix (n_samples, n_features)
# y: target values or model predictions
explainer.fit(X_train, y_train)

# Get feature importance explanations
explanations = explainer.predict(X_test, y_test)

# Apply correction (optional but recommended)
corrected_explanations = explainer.apply_correction(
    y_test, 
    explanations, 
    kind=["statistical", "additive"]
)
```

### Training

Training uses online synthetic data with exact do-Shapley labels:

```bash
./scripts/start_explainertfm.sh          # see scripts/train/train_explainertfm.py for all options
```

## Architecture

ExplainerTFM follows the sequence below for generating feature importance
explanations:

```
Input (X, y, feature_idx)
    ↓
Preprocessing Pipeline
    ├── Categorical encoding
    ├── Feature distribution reshaping
    └── Target transformations
    ↓
TabPFN Transformer Encoder
    ↓
Bar Distribution Logits
    ↓
Statistical Corrections
    ↓
Feature Importance Values
```

### Key Components

- **`ExplainerTFM`**: Main class implementing the explainer interface
- **Inference Engine**: Efficient batched inference with caching
- **Preprocessing**: Customizable feature transformations and ensembling
- **Metrics Module**: Evaluation tools for explanation quality
- **Training Module**: Synthetic data generation for pre-training

## Research & Experiments

The `notebooks/` directory contains Jupyter notebooks demonstrating:

1. **SHAP value estimation**: Comparison with traditional SHAP methods
2. **Cross-dataset evaluation**: Performance across multiple tabular datasets
3. **Ablation studies**: Component-wise analysis of the method
4. **Case studies**: Real-world application examples
5. **Synthetic data generation**: DAG-based synthetic data for training
6. **Model multiplicity analysis**: Understanding explanation variance

## Project Structure

```
ExplainerTFM/
├── explainertfm/           # Main package
│   ├── base.py            # Core ExplainerTFM class
│   ├── inference.py       # Inference engine implementation
│   ├── preprocessing.py   # Data preprocessing utilities
│   ├── config.py          # Configuration settings
│   ├── metrics/           # Evaluation metrics
│   ├── model/             # Model architecture components
│   ├── train/             # Training utilities and data generation
│   └── visualization/     # Plotting and visualization tools
├── notebooks/             # Example notebooks and experiments
│   └── paper_results/     # Generated tables/figures/pickles (git-ignored)
├── scripts/               # Training, evaluation and paper-artifact scripts
│   ├── train/             # Train the foundation model and validate its data
│   ├── eval/              # Benchmark checkpoints and baselines
│   └── results/           # Build the paper's tables and figures
├── requirements.txt       # Package dependencies
├── Makefile              # Utility commands
└── README.md             # This file
```

## Citation

If you use ExplainerTFM in your research, please cite:

```bibtex
@inproceedings{
    TBD
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built on top of [TabPFN](https://github.com/PriorLabs/TabPFN) by Prior Labs
- Uses [SHAP](https://github.com/slundberg/shap) for ground truth explanations

