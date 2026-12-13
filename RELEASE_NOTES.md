# ZACH-ViT and hZACH-ViT 2.0.1

This documentation release puts the two research papers at the top of the project description and adds a BibTeX entry for each. The model code and checkpoint format are identical to 2.0.0.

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

```bash
python -m pip install --upgrade zachvit
```
