[![PyPI version](https://img.shields.io/pypi/v/zachvit.svg)](https://pypi.org/project/zachvit/)
[![arXiv](https://img.shields.io/badge/arXiv-2602.17929-b31b1b.svg)](https://arxiv.org/abs/2602.17929)
[![Project status](https://img.shields.io/badge/status-MedMNIST%20Edition-success.svg)]()

# ZACH-ViT (MedMNIST Edition)

### Regime-Dependent Inductive Bias in Compact Vision Transformers for Medical Imaging

Official repository for the paper:

**ZACH-ViT: Regime-Dependent Inductive Bias in Compact Vision Transformers for Medical Imaging**  
**arXiv:** [2602.17929](https://arxiv.org/abs/2602.17929)

ZACH-ViT is a compact Vision Transformer designed to study when removing positional priors is beneficial in medical imaging. The model is **positional-embedding-free**, **[CLS]-free**, and operates as a lightweight architectural probe for **inductive-bias alignment** under varying spatial-structure regimes.

---

## Highlights

- Compact ViT with **~0.25M parameters**
- No positional embeddings and no `[CLS]` token
- Evaluation across **7 MedMNIST datasets**
- Comparison against scratch-trained and ImageNet-pretrained baselines
- Analysis of:
  - regime spectrum
  - parameter efficiency
  - generalization gap
  - inference efficiency
  - hyperparameter sensitivity
  - component ablation
  - pooling ablation

---

## Main paper

- **Primary manuscript:** [arXiv:2602.17929](https://arxiv.org/abs/2602.17929)
- **Repository:** this codebase

---

## Experimental protocol

- **50 training samples per class**
- **5 seeds:** `3, 5, 7, 11, 13`
- **23 epochs**
- **batch size = 16**
- **Adam**
- **learning rate = 1e-4**

### Datasets
- BloodMNIST
- PathMNIST
- BreastMNIST
- PneumoniaMNIST
- DermaMNIST
- OCTMNIST
- OrganAMNIST

---

## Installation

```bash
git clone https://github.com/Bluesman79/ZACH-ViT.git
cd ZACH-ViT

python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

pip install -e .
