"""Shared paths, names and loaders for the analysis scripts."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
DATA = ROOT / "data"
TABLES = RESULTS / "tables"
FIGURES = ROOT / "figures"

MODELS = ["resnet18", "vgg16_bn", "densenet121", "mobilenet_v3_large",
          "efficientnet_b0", "convnext_tiny", "vit_b_16", "swin_t"]
MODEL_NAMES = {"resnet18": "ResNet-18", "vgg16_bn": "VGG-16", "densenet121": "DenseNet-121",
               "mobilenet_v3_large": "MobileNetV3-L", "efficientnet_b0": "EfficientNet-B0",
               "convnext_tiny": "ConvNeXt-Tiny", "vit_b_16": "ViT-B/16", "swin_t": "Swin-Tiny"}
OPTIMIZERS = ["adam", "adamw", "rmsprop", "lion"]
OPT_NAMES = {"adam": "Adam", "adamw": "AdamW", "rmsprop": "RMSprop", "lion": "Lion"}
CLASSES = ["benign", "malignant", "normal"]
N_FOLDS = 5
MAIN_SEED = 42


def busi_runs() -> pd.DataFrame:
    """One row per run (model, optimizer, fold, seed) with the BUSI test-fold metrics."""
    return pd.read_csv(RESULTS / "all_runs_busi_cv.csv")


def busbra_runs() -> pd.DataFrame:
    """One row per run with the metrics of that fold model on the whole of BUS-BRA."""
    return pd.read_csv(RESULTS / "all_runs_busbra_external.csv")


def splits() -> dict:
    """File names, labels, duplicate groups and the train / val / test indices of each fold."""
    return json.loads((DATA / "splits.json").read_text())


def run_file(model, optimizer, fold, seed, ext):
    return RUNS / f"{model}__{optimizer}__fold{fold}__seed{seed}.{ext}"


def load_predictions(model, optimizer, fold, seed):
    """Saved logits of one run: BUSI test fold and the whole of BUS-BRA."""
    return np.load(run_file(model, optimizer, fold, seed, "npz"))


def load_record(model, optimizer, fold, seed):
    return json.loads(run_file(model, optimizer, fold, seed, "json").read_text())


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def busbra_malignant_probability(logits):
    """Two-class decision on BUS-BRA: softmax over the benign and malignant outputs only."""
    return softmax(logits[:, :2].astype(float))[:, 1]


def mean_sd(values, digits=3):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def seeds_of(df, model, optimizer):
    return sorted(df[(df.model == model) & (df.optimizer == optimizer)].seed.unique())
