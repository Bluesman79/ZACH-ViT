# ZACH-ViT and hZACH-ViT for PyTorch

ZACH-ViT is a compact vision transformer that averages patch representations without positional embeddings or a class token. hZACH-ViT uses the same backbone and lets you choose the geometry and curvature of the prototype classifier.

## Research papers

### hZACH-ViT · NeurReps at NeurIPS 2026

**[Curvature Under Attack in hZACH-ViT: Gauge Symmetry, Boundary Saturation, and Adversarial Failure](https://arxiv.org/abs/2610.00680)**

Athanasios Angelakis and Marta Gomez-Barrero

[Symmetry and Geometry in Neural Representations](https://neurreps.org/), NeurIPS 2026, Sydney, 11 December 2026

The study examines how changing curvature affects clean classification and adversarial robustness. It traces the behaviour of the Poincaré head to feature clipping near the boundary and uses the spherical head to isolate the effect of scale.

[arXiv:2610.00680](https://arxiv.org/abs/2610.00680) · [Full paper (PDF)](https://arxiv.org/pdf/2610.00680) · [NeurIPS workshop page](https://neurips.cc/virtual/2026/loc/sydney/workshop/137485)

### ZACH-ViT · Architecture and MedMNIST study

**[ZACH-ViT: Regime-Dependent Inductive Bias in Compact Vision Transformers for Medical Imaging](https://arxiv.org/abs/2602.17929)**

Athanasios Angelakis

The study asks when removing positional information helps medical image classification. It compares ZACH-ViT with models trained from scratch and models pretrained on ImageNet across seven MedMNIST datasets.

[arXiv:2602.17929](https://arxiv.org/abs/2602.17929) · [Full paper (PDF)](https://arxiv.org/pdf/2602.17929)

## Installation

Python 3.10 or later is required. An existing compatible PyTorch installation can be used.

```bash
python -m pip install --upgrade zachvit
```

## Models

The models initialise with fresh weights. For eight classes, the linear classifier and its backbone have 248,712 trainable parameters in total. Each fixed-curvature prototype model has 248,705.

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

## MedMNIST reference protocol

The ZACH-ViT study used BloodMNIST, PathMNIST, BreastMNIST, PneumoniaMNIST, DermaMNIST, OCTMNIST and OrganAMNIST. Each run used 50 training examples per class, 23 epochs, batches of 16 and Adam with a learning rate of 0.0001. The five seeds were 3, 5, 7, 11 and 13.

## Development installation

```bash
git clone https://github.com/Bluesman79/ZACH-ViT.git
cd ZACH-ViT

python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

pip install -e .
```

## How to cite

For research using the geometric heads, cite the hZACH-ViT paper. For the backbone and MedMNIST protocol, cite the ZACH-ViT paper.

```bibtex
@misc{angelakis2026hzachvit,
  title         = {Curvature Under Attack in {hZACH-ViT}: Gauge Symmetry, Boundary Saturation, and Adversarial Failure},
  author        = {Angelakis, Athanasios and Gomez-Barrero, Marta},
  year          = {2026},
  note          = {NeurReps Workshop, NeurIPS 2026},
  eprint        = {2610.00680},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.00680}
}

@article{angelakis2026zachvit,
  title   = {{ZACH-ViT}: Regime-Dependent Inductive Bias in Compact Vision Transformers for Medical Imaging},
  author  = {Angelakis, Athanasios},
  journal = {arXiv preprint arXiv:2602.17929},
  year    = {2026},
  url     = {https://arxiv.org/abs/2602.17929}
}
```

## Additional resources

- [Original lung ultrasound pipeline](https://github.com/Bluesman79/ZACH-ViT/blob/main/LEGACY_LUS_SSDA.md) · Optional installation with `python -m pip install "zachvit[legacy]"`.
- [Apache 2.0 licence](https://github.com/Bluesman79/ZACH-ViT/blob/main/LICENSE)
