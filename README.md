# Architectures and Optimizers for Breast Ultrasound Image Classification

Code, data splits and results of the article

> M. Elmorshedy, H. Kandil, S. Sarhan, E.-S. F. Radwan and O. Abu-Elnasr,
> "Architectures and Optimizers for Breast Ultrasound Image Classification: A Controlled Comparative Study",
> *Mansoura Journal for Computer and Information Sciences* (submitted).

Eight ImageNet-pretrained architectures (ResNet-18, VGG-16, DenseNet-121, MobileNetV3-Large,
EfficientNet-B0, ConvNeXt-Tiny, ViT-B/16 and Swin-Tiny) are each trained with four optimizers
(Adam, AdamW, RMSprop and Lion) on BUSI with duplicate-aware grouped five-fold cross-validation,
and the trained models are evaluated without retraining on BUS-BRA.

## Contents

| Path | Content |
|---|---|
| `training/` | training and evaluation of one or more configurations |
| `scripts/run_all.sh` | runs every configuration of the article, then the analysis |
| `analysis/tables.py` | result tables (mean ± SD over the five test folds) |
| `analysis/statistics.py` | Friedman, Wilcoxon and McNemar tests, Holm correction, paired bootstrap on BUS-BRA |
| `analysis/figures.py` | Figures 1–5 and Supplementary Figures S1–S16 |
| `analysis/flops_transformers.py` | operation counts of ViT-B/16 and Swin-Tiny, including self-attention |
| `analysis/duplicate_audit.py` | duplicate audit of BUSI (619 groups) |
| `analysis/export_files.py` | groups and folds, per-image predictions and training records as CSV |
| `data/splits.json` | file names, labels, duplicate groups and the train / inner-validation / test indices of each fold |
| `data/groups_and_folds.csv` | the same as a table |
| `results/runs/` | one record (`.json`) and the saved logits (`.npz`) of every run |
| `results/all_runs_*.csv`, `results/summary_*.csv` | metrics of every run and their summaries |
| `results/predictions_busi.csv`, `results/predictions_busbra.csv.gz` | per-image predicted probabilities |
| `results/training_records.csv` | losses, accuracies and learning rate per epoch |
| `results/tables/` | tables written by `analysis/tables.py` |
| `figures/` | figures written by `analysis/figures.py` |

## Data

The images are not included. Download them from the original sources:

* **BUSI** (Al-Dhabyani et al., *Data in Brief*, 2020, doi:10.1016/j.dib.2019.104863): folder
  `Dataset_BUSI_with_GT` with the sub-folders `benign` (437 images), `malignant` (210) and `normal` (133).
* **BUS-BRA** (Gómez-Flores et al., *Medical Physics*, 2024, doi:10.1002/mp.16812), version 1.0,
  doi:[10.5281/zenodo.8231412](https://doi.org/10.5281/zenodo.8231412): 1,268 benign and 607 malignant
  images, used in a folder `BUS-BRA` with the sub-folders `benign` and `malignant`.

Masks (`*_mask*.png`) are not used.

## Environment

Python 3.12 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The experiments were run with PyTorch 2.6.0 on an Apple M3 Pro (18 GB) through the MPS backend.
Adam, AdamW and RMSprop are those of `torch.optim`; Lion follows the reference implementation of
Chen et al. (2023).

## Reproducing the results

All tables, tests and figures can be recomputed from the saved results, without training:

```bash
python analysis/tables.py
python analysis/statistics.py
python analysis/figures.py
python analysis/flops_transformers.py
```

To train again (several days on a laptop GPU):

```bash
bash scripts/run_all.sh /path/to/datasets
```

The duplicate groups can be checked against the images with

```bash
python analysis/duplicate_audit.py /path/to/Dataset_BUSI_with_GT
```

## Protocol

| Setting | Value |
|---|---|
| Cross-validation | StratifiedGroupKFold, 5 folds, split seed 42; 15 % of each training part as inner validation |
| Input | 224 × 224, three channels, ImageNet normalization |
| Augmentation (training only) | random resized crop (0.85–1.0), horizontal flip, rotation ±10°, translation ±5 %, shear ±5°, brightness and contrast 0.15, speckle noise (σ = 0.08, p = 0.5) |
| Loss | cross-entropy with class weights N / (3 n_c) from the training part of each fold |
| Training | up to 25 epochs, batch size 16, early stopping after 7 epochs, ReduceLROnPlateau (factor 0.5, patience 3) on inner-validation accuracy |
| Adam | lr 1e-4, no weight decay |
| AdamW | lr 1e-4, decoupled weight decay 0.01 |
| RMSprop | lr 1e-5, α 0.99, momentum 0.9, L2 weight decay 1e-4 |
| Lion | lr 2e-5, β (0.9, 0.99), decoupled weight decay 0.01 |
| Seeds | 42 for all configurations; 1 and 2 for the repeated configurations |

## License

The code is released under the MIT License (see `LICENSE`). The datasets are subject to the
terms of their original publishers.
