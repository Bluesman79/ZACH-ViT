# Legacy exploratory pipeline: Lung Ultrasound + ShuffleStrides Data Augmentation (SSDA)

This document preserves the earlier exploratory version of **ZACH-ViT**, developed for lung ultrasound classification together with the **ShuffleStrides Data Augmentation (SSDA)** pipeline.

Associated exploratory manuscript:

**ZACH-ViT: A Zero-Token Vision Transformer with ShuffleStrides Data Augmentation for Robust Lung Ultrasound Classification**  
**arXiv:** [2510.17650](https://arxiv.org/abs/2510.17650)

> Note: the current **canonical validated version** of ZACH-ViT is the MedMNIST study reported in **arXiv:2602.17929**. This legacy documentation is retained for historical continuity and reproducibility of the earlier exploratory pipeline.

---

## Overview

The original exploratory version of ZACH-ViT was developed as a lightweight Vision Transformer for robust classification of lung ultrasound videos from structured clinical preprocessing.

Main characteristics:

- No positional embeddings or class tokens
- Adaptive hierarchical residuals
- Global pooling for invariant image-level representations
- ShuffleStrides Data Augmentation (SSDA) for permutation-based semi-supervised augmentation

---

## Legacy full pipeline

This repository includes the earlier reproducible pipeline for **preprocessing**, **training**, and **evaluation**, available as both Jupyter notebooks and Python scripts:

1. ROI extraction from raw TALOS DICOM ultrasound recordings
2. VIS (Video Image Sequence) creation per patient, concatenating frame strides from all probe positions
3. ShuffleStrides semi-supervised data augmentation (`0-SSDA`)
4. ShuffleStrides semi-supervised data augmentation (`SSDA_p`)
5. ZACH-ViT training, validation, and testing with automatic timing and metric reporting

---

## Data directory structure

The `../Data` directory evolves from raw patient data to fully structured training datasets.

### Before preprocessing

```bash
../Data/
├── TALOS100/
└── TALOS122/
```

**Description**

- Each folder contains the raw ultrasound recordings (`.dcm` format) for one patient across four transducer positions.
- Data is stored in DICOM format.

---

### After preprocessing

```bash
../Data/
├── 0_SSDA/             # Dataset with all 4! stride permutations (first SSDA regime)
├── 2_3_SSDA/           # Second-level SSDA with partial stride reordering
├── imgs/               # Auto-saved training and validation plots (timestamped)
├── Processed_ROI/      # Extracted pleural ROI frames per position
├── TALOS100/           # Original raw DICOMs
├── TALOS122/           # Original raw DICOMs
├── VIS/                # Generated VIS images per patient
├── train/
│   ├── 0/              # Non-CPE
│   └── 1/              # CPE
├── val/
│   ├── 0/
│   └── 1/
└── test/
    ├── 0/
    └── 1/
```

### Notes

- `VIS` images represent one patient by vertically stacking the four position-specific stride sequences.
- `SSDA` folders contain automatically generated semi-supervised augmentations.
- `train`, `val`, and `test` follow the standard Keras `ImageDataGenerator` directory convention with class subfolders `0` and `1`.
- Training curves from the ZACH-ViT notebook are automatically saved in `../Data/imgs/`.

---

## Installation

```bash
git clone https://github.com/Bluesman79/ZACH-ViT.git
cd ZACH-ViT

python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

python -m pip install -e '.[legacy]'
```

Verify installation:

```bash
python -c 'import zachvit; print("ZACH-ViT installed successfully.")'
```

---

## Legacy Jupyter workflow

### 1. Preprocessing

Open and run the notebook:

```text
Preprocessing_ROI_VIS_0_SSDA_SSDA_p
```

This performs:

- ROI extraction and cropping
- VIS image generation
- `0-SSDA` dataset creation
- `SSDA_p` dataset creation

### 2. Training and evaluation

Open and run the notebook:

```text
ZACH-ViT
```

This performs:

- model training
- evaluation
- training/inference time reporting
- automatic saving of learning curves

---

## Legacy CLI usage

### Preprocessing pipeline

The preprocessing CLI `zachvit-preprocess` automatically runs the four main preprocessing modules:

1. ROI extraction and height compression
2. VIS creation
3. `0-SSDA`
4. `SSDA_p`

Example:

```bash
zachvit-preprocess \
  --talos_path ../Data/TALOS \
  --output_dir ../Data \
  --patient_start 100 \
  --patient_end 122 \
  --primes 2 3
```

Arguments:

- `--talos_path` — path to raw TALOS DICOM patient directories
- `--output_dir` — base directory where processed data will be saved
- `--patient_start` — starting patient ID (inclusive)
- `--patient_end` — ending patient ID (inclusive)
- `--primes` — optional prime numbers for `SSDA_p` augmentation seeds

The CLI automatically generates:

```bash
../Data/
├── Processed_ROI/
├── VIS/
├── 0_SSDA/
├── 2_3_SSDA/
└── imgs/
```

---

### Training ZACH-ViT

The training CLI `zachvit-train` runs end-to-end training, validation, and testing of ZACH-ViT on the prepared datasets.

Example:

```bash
zachvit-train \
  --base_dir ../Data \
  --epochs 23 \
  --batch_size 16 \
  --threshold 53 \
  --class_weights 1.0 2.5
```

Arguments:

- `--base_dir` — root data directory containing `train/`, `val/`, and `test/`
- `--epochs` — number of training epochs
- `--batch_size` — batch size
- `--threshold` — intensity threshold for background removal
- `--class_weights` — optional class weights for labels `0` and `1`

### Output

After training:

- performance plots (loss, accuracy, AUC) are saved in `../Data/imgs/`
- model metrics are printed at the end
- inference time and average epoch duration are reported

---

## Example workflow

```bash
# Step 1: preprocessing
zachvit-preprocess --talos_path ../Data/TALOS --output_dir ../Data --patient_start 100 --patient_end 122 --primes 2 3

# Step 2: training and evaluation
zachvit-train --base_dir ../Data --epochs 23 --batch_size 16 --threshold 53 --class_weights 1.0 2.5
```

---

## Data flow overview

```text
TALOS DICOM
   │
   ▼
ROI Extraction
   │
   ▼
VIS Image Generation
   │
   ▼
ShuffleStrides Data Augmentation (SSDA)
   │
   ▼
Train / Val / Test Sets
   │
   ▼
ZACH-ViT Training and Evaluation
```

---

## Legacy citation

If you use the earlier exploratory lung-ultrasound pipeline, please cite:

```bibtex
@article{angelakis2025zachvit,
  author  = {Angelakis, A. and others},
  title   = {ZACH-ViT: A Zero-Token Vision Transformer with ShuffleStrides Data Augmentation for Robust Lung Ultrasound Classification},
  journal = {arXiv preprint arXiv:2510.17650},
  year    = {2025},
  url     = {https://arxiv.org/abs/2510.17650}
}
```

---

## License

This repository is released under the Apache-2.0 License.
