[![PyPI version](https://img.shields.io/pypi/v/zachvit.svg)](https://pypi.org/project/zachvit/)

# ZACH-ViT and hZACH-ViT for PyTorch

ZACH-ViT is a compact vision transformer that uses global average pooling over patch representations. It omits positional embeddings and the class token. The hZACH-ViT family pairs the same backbone with a Poincaré, Klein or spherical prototype classifier.

The PyTorch models use the definitions from the NeurReps 2026 experiments. For eight classes, the linear model has 248,712 trainable parameters and the fixed-curvature prototype models have 248,705. Models initialise with fresh weights.

## Installation

Python 3.10 or later is required. An existing compatible PyTorch installation can be used.

```bash
python -m pip install --upgrade zachvit
```

For the original ultrasound tools and TensorFlow training pipeline, install the optional dependencies with `python -m pip install "zachvit[legacy]"`.

## Models

```python
import torch
from zachvit import create_model

baseline = create_model()  # ZACH-ViT, binary classification, CPU
model = create_model(model="hZACH-ViT", geometry="poincare", num_classes=8, curvature=0.1)
model.eval()
images = torch.rand(2, 3, 224, 224)
with torch.no_grad():
    logits = model(images)
print(logits.shape)  # torch.Size([2, 8])
```

The default `model="ZACH-ViT"` uses the linear classifier. For `model="hZACH-ViT"`, select `geometry="poincare"` (default), `geometry="klein"` or `geometry="spherical"`. Both `"poincare"` and `"Poincaré"` work. You can also pass a direct model name from this table to select a specific head, including the Euclidean prototype control.

| Direct model name | Class | Head |
| --- | --- | --- |
| zachvit_linear | ZACHViTLinear (also ZACHViT) | Linear |
| zachvit_euclidean | ZACHViTEuclidean | Euclidean prototypes |
| hzachvit_poincare | HZACHViTPoincare | Poincaré ball |
| hzachvit_klein | HZACHViTKlein | Klein ball |
| hzachvit_spherical | HZACHViTSpherical | Sphere |

The default input shape is (224, 224, 3) with 16 × 16 patches. Supply tensors in batch, channel, height, width order. The default binary model returns one logit per sample with shape (N, 1). Multiclass models return (N, num_classes). The method `model.features(images)` returns the representation before classification.

## Device and curvature

All five models default to CPU, including on CUDA machines. Set `gpu` to the zero-based index of a visible CUDA device. A request for an unavailable GPU raises an error. Move input tensors to the same device as the model.

```python
import torch
from zachvit import HZACHViTKlein, create_model

model = create_model(model="hZACH-ViT", geometry="spherical", num_classes=8, curvature=0.1, gpu=0)
images = torch.rand(2, 3, 224, 224, device=next(model.parameters()).device)
klein = HZACHViTKlein(num_classes=8, curvature=1.0, gpu=0)
```

For the three geometric heads, `curvature` is the positive magnitude c. Poincaré and Klein have sectional curvature −c, and the sphere has +c. The default is fixed c = 1.0. The alias `c` is accepted. Supply either `curvature` or `c`. To optimise c from a chosen starting value, pass `learnable_curvature=True`. The effective learned magnitude is constrained to [0.001, 10]. Inspect it with `model.hyper_head.c.item()`. The linear and Euclidean heads have no curvature parameter.

## Checkpoints and tests

Use `from zachvit import load_checkpoint` and `load_checkpoint(model, "weights.pt")` for a compatible PyTorch state dictionary. Select the same geometry, number of classes and curvature mode as in training. A saved fixed curvature buffer restores the checkpoint's value. The loader accepts the original notebooks' unused linear output keys for prototype models.

Run `python -m unittest discover -s tests -v` from the source directory after installation. The hardware CUDA test runs when a CUDA device is available.

## MedMNIST study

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

## MedMNIST experimental protocol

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

## Development installation

```bash
git clone https://github.com/Bluesman79/ZACH-ViT.git
cd ZACH-ViT

python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

pip install -e .
```

---

## Repository structure

- `zachvit/` — core model code
- `scripts/` — training and evaluation scripts
- `requirements.txt` — dependencies
- `pyproject.toml` / `setup.py` — installation metadata
- `environment_report.txt` — experiment environment snapshot

---

## Citation

For the geometric variants, cite Athanasios Angelakis and Marta Gomez-Barrero, [Curvature Under Attack in hZACH-ViT: Gauge Symmetry, Boundary Saturation, and Adversarial Failure](https://arxiv.org/abs/2610.00680), NeurReps at NeurIPS 2026.

For the ZACH-ViT MedMNIST study, cite the following paper.

```bibtex
@article{angelakis2026zachvit,
  title   = {ZACH-ViT: Regime-Dependent Inductive Bias in Compact Vision Transformers for Medical Imaging},
  author  = {Angelakis, Athanasios},
  journal = {arXiv preprint arXiv:2602.17929},
  year    = {2026}
}
```

---

## Legacy exploratory pipeline

This repository also preserves the earlier exploratory ZACH-ViT pipeline for lung ultrasound and ShuffleStrides Data Augmentation (SSDA).

- **Legacy manuscript:** [arXiv:2510.17650](https://arxiv.org/abs/2510.17650)
- **Legacy documentation:** [LEGACY_LUS_SSDA.md](https://github.com/Bluesman79/ZACH-ViT/blob/main/LEGACY_LUS_SSDA.md)

The MedMNIST protocol is reported in [arXiv:2602.17929](https://arxiv.org/abs/2602.17929).

---

## License

Apache-2.0

---
