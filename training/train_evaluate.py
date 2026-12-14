#!/usr/bin/env python3
"""
Training and evaluation of the architecture-optimizer configurations.

BUSI is split with stratified, grouped five-fold cross-validation (StratifiedGroupKFold).
The groups (data/BUSI_groups.csv) join exact and near-duplicate images, so that images of one
group never fall into both the training part and the test fold. In each fold:
    * the held-out fold (about 20 % of the images) is the test set and is used for nothing else;
    * the remaining images are split again, stratified and grouped, into a training part
      (about 85 %) and an inner validation set (about 15 %) used only for early stopping,
      ReduceLROnPlateau and the selection of the best checkpoint.

Every model trained on BUSI (three classes) is applied without retraining to all BUS-BRA images
(1,268 benign, 607 malignant). BUS-BRA has no normal class, so the malignant probability is the
softmax over the benign and malignant outputs only: P(malignant) = softmax([z_benign, z_malignant])[1].

For every run the script writes runs/<model>__<optimizer>__fold<k>__seed<s>.json (settings,
metrics, training history) and .npz (logits of the test fold and of BUS-BRA), and at the end
all_runs_*.csv and summary_*.csv (mean +/- SD).

Usage
-----
    python training/train_evaluate.py \
        --busi   data/Dataset_BUSI_with_GT \
        --busbra data/BUS-BRA \
        --busi-groups data/BUSI_groups.csv \
        --out results --seed 42

    # quick test (1 fold, 1 epoch, 2 models, 2 optimizers):
    python training/train_evaluate.py ... --out quick_test --quick

Finished runs (their JSON exists) are skipped, so an interrupted run can be restarted.

Folder layouts
--------------
BUSI:    <busi>/benign/*.png, <busi>/malignant/*.png, <busi>/normal/*.png  (masks are ignored)
BUS-BRA: <busbra>/benign/*.png and <busbra>/malignant/*.png,
         or <busbra>/Images/*.png with <busbra>/bus_data.csv (columns "ID" and "Pathology").
"""
import argparse, json, math, os, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CLASSES = ["benign", "malignant", "normal"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ALL_MODELS = ["resnet18", "vgg16_bn", "densenet121", "mobilenet_v3_large",
              "efficientnet_b0", "convnext_tiny", "vit_b_16", "swin_t"]
ALL_OPTIMS = ["adam", "adamw", "rmsprop", "lion"]

# ----------------------------------------------------------------------------- optimizer settings
# One setting per optimizer, identical for all architectures. RMSprop uses an L2 penalty added to
# the gradient; AdamW and Lion use decoupled weight decay p <- p * (1 - lr * wd).
OPT_HP = {
    "adam":    dict(lr=1e-4, weight_decay=0.0,  betas=(0.9, 0.999), eps=1e-8),
    "adamw":   dict(lr=1e-4, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8),
    "rmsprop": dict(lr=1e-5, weight_decay=1e-4, alpha=0.99, momentum=0.9, eps=1e-8),
    "lion":    dict(lr=2e-5, weight_decay=0.01, betas=(0.9, 0.99)),
}
# Training: batch 16, at most 25 epochs, early stopping after 7 epochs without improvement of the
# inner-validation accuracy, ReduceLROnPlateau(mode="max", factor=0.5, patience=3), image size 224,
# speckle noise (sigma 0.08, p 0.5), ImageNet-pretrained weights, new linear head, all layers
# trained, cross-entropy with inverse-frequency class weights.


# ----------------------------------------------------------------------------- utils
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)


# ----------------------------------------------------------------------------- data
def load_busi(root):
    """Returns absolute paths, labels and paths RELATIVE to root (e.g. 'benign/benign (1).png')."""
    root = Path(root)
    paths, labels, rel = [], [], []
    for ci, c in enumerate(CLASSES):
        d = root / c
        if not d.is_dir():
            raise FileNotFoundError(f"BUSI class folder not found: {d}")
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMG_EXT and "_mask" not in p.stem.lower():
                paths.append(str(p)); labels.append(ci); rel.append(f"{c}/{p.name}")
    return np.array(paths), np.array(labels), rel


def load_groups(csv_path, rel_paths):
    """Duplicate groups of BUSI (data/BUSI_groups.csv), aligned with rel_paths."""
    df = pd.read_csv(csv_path)
    df["file"] = df["file"].str.replace("\\", "/", regex=False)
    m = dict(zip(df["file"], df["group"]))
    missing = [r for r in rel_paths if r not in m]
    if missing:
        raise ValueError(f"{len(missing)} BUSI images are not in {csv_path}, e.g. {missing[:3]}")
    return np.array([m[r] for r in rel_paths])


def load_busbra(root):
    """Returns paths and binary labels (0 = benign, 1 = malignant)."""
    root = Path(root)
    paths, labels = [], []
    if (root / "benign").is_dir() and (root / "malignant").is_dir():
        for ci, c in enumerate(["benign", "malignant"]):
            for p in sorted((root / c).iterdir()):
                if p.suffix.lower() in IMG_EXT and "_mask" not in p.stem.lower():
                    paths.append(str(p)); labels.append(ci)
    else:
        csv = root / "bus_data.csv"
        if not csv.exists() or not (root / "Images").is_dir():
            raise FileNotFoundError(f"BUS-BRA: need benign/ and malignant/ folders, or Images/ + bus_data.csv in {root}")
        df = pd.read_csv(csv)
        cols = {c.lower(): c for c in df.columns}
        id_col, path_col = cols.get("id"), cols.get("pathology")
        if id_col is None or path_col is None:
            raise ValueError(f"{csv} must contain 'ID' and 'Pathology' columns; found {list(df.columns)}")
        img_dir = root / "Images"
        for _, r in df.iterrows():
            stem = str(r[id_col])
            cand = [img_dir / f"{stem}{e}" for e in (".png", ".jpg", ".bmp")] + [img_dir / stem]
            p = next((c for c in cand if c.exists()), None)
            lab = str(r[path_col]).strip().lower()
            if p is None or lab not in ("benign", "malignant"):
                continue
            paths.append(str(p)); labels.append(0 if lab == "benign" else 1)
    if not paths:
        raise RuntimeError("No BUS-BRA images found - check --busbra")
    return np.array(paths), np.array(labels)


class SpeckleNoise:
    """Multiplicative speckle noise: x * (1 + sigma * N(0,1)), clamped to [0, 1]."""
    def __init__(self, sigma=0.08, p=0.5):
        self.sigma, self.p = sigma, p

    def __call__(self, x):
        if random.random() < self.p:
            x = torch.clamp(x + x * (torch.randn_like(x) * self.sigma), 0.0, 1.0)
        return x

    def __repr__(self):
        return f"SpeckleNoise(sigma={self.sigma}, p={self.p})"


MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_transforms(a):
    """Augmentation for training; resizing and normalization only for evaluation."""
    s = a.img_size
    train = transforms.Compose([
        transforms.RandomResizedCrop(s, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),          # no vertical flip: the depth axis is fixed
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), shear=5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        SpeckleNoise(a.speckle_sigma, a.speckle_p),
        transforms.Normalize(MEAN, STD),
    ])
    evalt = transforms.Compose([
        transforms.Resize((s, s)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, evalt


class ImgDS(Dataset):
    def __init__(self, paths, labels, tf):
        self.paths, self.labels, self.tf = list(paths), list(labels), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), int(self.labels[i])


# ----------------------------------------------------------------------------- models
def pretrained_weights(name):
    """The torchvision weights that 'DEFAULT' resolves to (e.g. IMAGENET1K_V2 for MobileNetV3-L)."""
    return models.get_model_weights(name).DEFAULT


def build_model(name, n_classes, pretrained=True):
    """The last linear layer is replaced by nn.Linear(in, n_classes); the built-in dropout
    layers (EfficientNet 0.2, MobileNetV3 0.2, VGG 0.5) are kept."""
    m = getattr(models, name)(weights=pretrained_weights(name) if pretrained else None)
    if name == "resnet18":
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif name == "densenet121":
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
    elif name in ("vgg16_bn", "mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    elif name == "vit_b_16":
        m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
    elif name == "swin_t":
        m.head = nn.Linear(m.head.in_features, n_classes)
    else:
        raise ValueError(name)
    return m


# ----------------------------------------------------------------------------- Lion
class Lion(Optimizer):
    """Lion (Chen et al., 2023): sign of the interpolated momentum as update, decoupled weight decay."""
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr, (b1, b2), wd = g["lr"], g["betas"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                if wd != 0.0:
                    p.mul_(1 - lr * wd)
                st = self.state[p]
                if len(st) == 0:
                    st["momentum"] = torch.zeros_like(p)
                m = st["momentum"]
                p.add_(torch.sign(m.mul(b1).add(p.grad, alpha=1 - b1)), alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss


def optimizer_config(name, a):
    cfg = dict(OPT_HP[name])
    if a.uniform_wd is not None:            # optional: the same weight decay for every optimizer
        cfg["weight_decay"] = a.uniform_wd
    if a.lr_scale != 1.0:
        cfg["lr"] = cfg["lr"] * a.lr_scale
    return cfg


def build_optimizer(name, params, a):
    cfg = optimizer_config(name, a)
    if name == "adam":
        return torch.optim.Adam(params, **cfg), cfg          # coupled L2
    if name == "adamw":
        return torch.optim.AdamW(params, **cfg), cfg         # decoupled
    if name == "rmsprop":
        return torch.optim.RMSprop(params, **cfg), cfg
    if name == "lion":
        return Lion(params, **cfg), cfg
    raise ValueError(name)


def class_weights(y_train, n_classes=3):
    """Inverse-frequency class weights N / (n_classes * n_c), from the training part only."""
    counts = np.bincount(y_train, minlength=n_classes).astype(float)
    return counts.sum() / (n_classes * np.maximum(counts, 1))


# ----------------------------------------------------------------------------- splits
def make_folds(Y, groups, n_folds, inner_val, seed):
    """Outer: StratifiedGroupKFold(n_folds). Inner: one fold of StratifiedGroupKFold with
    round(1/inner_val) splits taken from the outer training part (~inner_val of it)."""
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    n_inner = max(2, int(round(1.0 / inner_val)))
    folds = []
    for k, (trval, te) in enumerate(outer.split(np.zeros(len(Y)), Y, groups)):
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed + k)
        tr_i, va_i = next(inner.split(np.zeros(len(trval)), Y[trval], groups[trval]))
        tr, va = trval[tr_i], trval[va_i]
        assert not (set(groups[tr]) & set(groups[va])) and not (set(groups[trval]) & set(groups[te]))
        folds.append(dict(train=sorted(tr.tolist()), val=sorted(va.tolist()), test=sorted(te.tolist())))
    return folds


# ----------------------------------------------------------------------------- metrics
def per_class_sens_spec(cm):
    out = {}
    tot = cm.sum()
    for i in range(cm.shape[0]):
        tp = cm[i, i]; fn = cm[i].sum() - tp; fp = cm[:, i].sum() - tp; tn = tot - tp - fn - fp
        out[i] = (tp / (tp + fn) if tp + fn else float("nan"),
                  tn / (tn + fp) if tn + fp else float("nan"))
    return out


def metrics_busi(y, prob):
    pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    ss = per_class_sens_spec(cm)
    r = dict(
        accuracy=accuracy_score(y, pred),
        macro_precision=precision_score(y, pred, average="macro", zero_division=0),
        macro_recall=recall_score(y, pred, average="macro", zero_division=0),
        macro_f1=f1_score(y, pred, average="macro", zero_division=0),
        confusion_matrix=cm.tolist(),
    )
    try:
        r["macro_auc_ovr"] = roc_auc_score(y, prob, multi_class="ovr", average="macro")
    except ValueError:
        r["macro_auc_ovr"] = float("nan")
    for i, c in enumerate(CLASSES):
        r[f"sens_{c}"], r[f"spec_{c}"] = ss[i]
        try:
            r[f"auc_{c}"] = roc_auc_score((y == i).astype(int), prob[:, i])
        except ValueError:
            r[f"auc_{c}"] = float("nan")
    return r


def busbra_p_malignant(logits3):
    return torch.softmax(torch.tensor(logits3[:, [0, 1]]), 1).numpy()[:, 1]


def metrics_busbra(y, logits3):
    """y: 0 benign / 1 malignant; logits3: 3-class BUSI logits."""
    p_mal = busbra_p_malignant(logits3)
    pred = (p_mal >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    pred3 = logits3.argmax(1)       # how often the three-class model predicts "normal"
    return dict(
        accuracy=accuracy_score(y, pred),
        macro_precision=precision_score(y, pred, average="macro", zero_division=0),
        macro_recall=recall_score(y, pred, average="macro", zero_division=0),
        macro_f1=f1_score(y, pred, average="macro", zero_division=0),
        sens_malignant=tp / (tp + fn) if tp + fn else float("nan"),
        spec_malignant=tn / (tn + fp) if tn + fp else float("nan"),
        auc_malignant=roc_auc_score(y, p_mal) if len(set(y)) == 2 else float("nan"),
        frac_predicted_normal=float((pred3 == 2).mean()),
        frac_predicted_normal_malignant=float((pred3[y == 1] == 2).mean()) if (y == 1).any() else float("nan"),
        confusion_matrix=cm.tolist(),
    )


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, outs = [], []
    for x, y in loader:
        outs.append(model(x.to(device)).float().cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(outs).numpy()


def train_one(model_name, opt_name, fold, tr_idx, va_idx, te_idx, P, Y, bb, a, device, out_dir):
    tag = f"{model_name}__{opt_name}__fold{fold}__seed{a.seed}"
    res_file = out_dir / "runs" / f"{tag}.json"
    if res_file.exists():
        print(f"[skip] {tag}")
        return
    set_seed(a.seed + fold)
    tf_train, tf_eval = build_transforms(a)
    nw = a.workers
    g = torch.Generator(); g.manual_seed(a.seed + fold)
    dl_tr = DataLoader(ImgDS(P[tr_idx], Y[tr_idx], tf_train), batch_size=a.batch_size,
                       shuffle=True, num_workers=nw, drop_last=False,
                       worker_init_fn=seed_worker, generator=g)
    dl_va = DataLoader(ImgDS(P[va_idx], Y[va_idx], tf_eval), batch_size=a.batch_size, num_workers=nw)
    dl_te = DataLoader(ImgDS(P[te_idx], Y[te_idx], tf_eval), batch_size=a.batch_size, num_workers=nw)

    model = build_model(model_name, 3, pretrained=not a.no_pretrained).to(device)
    opt, opt_cfg = build_optimizer(opt_name, model.parameters(), a)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=a.lr_factor,
                                                       patience=a.lr_patience)
    cw = class_weights(Y[tr_idx])
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    best_acc, best_ep, bad, hist = -1.0, -1, 0, []
    best_state = None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); run_loss, run_correct = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = crit(out, y); loss.backward(); opt.step()
            run_loss += loss.item() * len(y)
            run_correct += (out.argmax(1) == y).sum().item()
        yv, lv = predict(model, dl_va, device)
        va_acc = accuracy_score(yv, lv.argmax(1))
        va_loss = float(nn.functional.cross_entropy(torch.tensor(lv), torch.tensor(yv),
                                                    weight=crit.weight.cpu()))
        sched.step(va_acc)
        hist.append(dict(epoch=ep, train_loss=run_loss / len(tr_idx), train_acc=run_correct / len(tr_idx),
                         val_loss=va_loss, val_acc=va_acc, lr=opt.param_groups[0]["lr"]))
        print(f"  {tag} ep{ep:02d} loss={hist[-1]['train_loss']:.4f} val_acc={va_acc:.4f} lr={hist[-1]['lr']:.1e}")
        if va_acc > best_acc:
            best_acc, best_ep, bad = va_acc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if a.patience > 0 and bad >= a.patience:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    # ---- BUSI test fold (not used for training or model selection)
    yt, lt = predict(model, dl_te, device)
    prob = torch.softmax(torch.tensor(lt), 1).numpy()
    busi = metrics_busi(yt, prob)

    # ---- BUS-BRA, external test without retraining
    ext, yb, lb = None, None, None
    if bb is not None:
        bp, by = bb
        dl_bb = DataLoader(ImgDS(bp, by, tf_eval), batch_size=a.batch_size, num_workers=nw)
        yb, lb = predict(model, dl_bb, device)
        ext = metrics_busbra(yb, lb)

    rec = dict(model=model_name, optimizer=opt_name, fold=fold, seed=a.seed,
               pretrained_weights=None if a.no_pretrained else str(pretrained_weights(model_name)),
               n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx),
               class_weights=dict(zip(CLASSES, map(float, cw))),
               best_epoch=best_ep, best_val_acc=best_acc, epochs_run=len(hist),
               train_time_s=train_time, optimizer_config=opt_cfg,
               busi_test=busi, busbra_external=ext, history=hist)
    res_file.parent.mkdir(parents=True, exist_ok=True)
    # per-image outputs for the paired tests
    np.savez_compressed(out_dir / "runs" / f"{tag}.npz", busi_test_idx=te_idx, busi_y=yt, busi_logits=lt,
                        busbra_y=yb if yb is not None else np.array([]),
                        busbra_logits=lb if lb is not None else np.array([]))
    if a.save_checkpoints:
        (out_dir / "checkpoints").mkdir(exist_ok=True)
        torch.save(best_state, out_dir / "checkpoints" / f"{tag}.pt")
    res_file.write_text(json.dumps(rec, indent=2, default=float))   # written last: marks the run as finished
    print(f"[done] {tag}  best_ep={best_ep}  BUSI test acc={busi['accuracy']:.3f}"
          + (f"  BUS-BRA acc={ext['accuracy']:.3f} AUC={ext['auc_malignant']:.3f}" if ext else ""))


# ----------------------------------------------------------------------------- summary
def summarise(out_dir):
    rows_b, rows_e = [], []
    for f in sorted((out_dir / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        base = dict(model=r["model"], optimizer=r["optimizer"], fold=r["fold"], seed=r["seed"],
                    best_epoch=r["best_epoch"], train_time_s=r["train_time_s"])
        rows_b.append({**base, **{k: v for k, v in r["busi_test"].items() if k != "confusion_matrix"}})
        if r.get("busbra_external"):
            rows_e.append({**base, **{k: v for k, v in r["busbra_external"].items() if k != "confusion_matrix"}})
    for rows, name in ((rows_b, "busi_cv"), (rows_e, "busbra_external")):
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"all_runs_{name}.csv", index=False)
        metric_cols = [c for c in df.columns if c not in ("model", "optimizer", "fold", "seed")]
        g = df.groupby(["model", "optimizer"])[metric_cols]
        mean, sd, n = g.mean(), g.std(ddof=1), g.size()
        summ = pd.DataFrame(index=mean.index)
        summ["n_runs"] = n
        for c in metric_cols:
            summ[c] = [f"{m:.3f} ± {s:.3f}" if not math.isnan(s) else f"{m:.3f}"
                       for m, s in zip(mean[c], sd[c])]
        summ.to_csv(out_dir / f"summary_{name}.csv", encoding="utf-8-sig")
        print(f"\nSummary ({name}) -> {out_dir / f'summary_{name}.csv'}")
        print(summ[["n_runs", "accuracy", "macro_f1"] + [c for c in ("auc_malignant", "sens_malignant") if c in summ]].to_string())


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--busi", required=True)
    ap.add_argument("--busbra", default=None, help="omit to skip external validation")
    ap.add_argument("--busi-groups", default=None,
                    help="data/BUSI_groups.csv (duplicate groups); without it duplicated images "
                         "can fall into both the training part and the test fold")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--optimizers", nargs="+", default=ALL_OPTIMS, choices=ALL_OPTIMS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-folds", type=int, nargs="+", default=None, help="run a subset of folds, e.g. 0 1")
    ap.add_argument("--inner-val", type=float, default=0.15, help="fraction of each training part used for validation")
    ap.add_argument("--seed", type=int, default=42, help="training seed (42, 1 or 2 in the article)")
    ap.add_argument("--split-seed", type=int, default=42, help="keeps folds identical across seeds/configs")
    # training settings of the article
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--lr-patience", type=int, default=3)
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--speckle-sigma", type=float, default=0.08)
    ap.add_argument("--speckle-p", type=float, default=0.5)
    ap.add_argument("--uniform-wd", type=float, default=None,
                    help="optional: use this weight decay for all optimizers instead of OPT_HP "
                         "(use a different --out folder)")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="multiply the learning rate of every optimizer (0.1 for the learning-rate test)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true", help="random initialization (for testing)")
    ap.add_argument("--save-checkpoints", action="store_true")
    ap.add_argument("--quick", action="store_true", help="quick test: 1 fold, 1 epoch, 2 models, 2 optimizers")
    a = ap.parse_args()

    if a.quick:
        a.only_folds, a.epochs = [0], 1
        a.models, a.optimizers = a.models[:2], a.optimizers[:2]

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = pick_device(a.device)
    print("Device:", device)

    P, Y, REL = load_busi(a.busi)
    print(f"BUSI: {len(P)} images  " + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, np.bincount(Y, minlength=3))))
    if a.busi_groups:
        G = load_groups(a.busi_groups, REL)
        print(f"BUSI duplicate groups: {len(set(G))} groups for {len(G)} images (from {a.busi_groups})")
    else:
        G = np.array([f"img{i:04d}" for i in range(len(P))])
        print("WARNING: --busi-groups not given -> every image is its own group; "
              "duplicated BUSI images may end up in both training and test folds.")
    bb = None
    if a.busbra:
        bp, by = load_busbra(a.busbra)
        print(f"BUS-BRA (external): {len(bp)} images  benign={int((by == 0).sum())}, malignant={int((by == 1).sum())}")
        bb = (bp, by)

    # ---- fixed splits, saved once and reused for every model, optimizer and seed
    split_file = out / "splits.json"
    if split_file.exists():
        splits = json.loads(split_file.read_text())
        assert splits["files"] == REL, "BUSI image list changed since splits.json was written"
        assert splits.get("grouped") == bool(a.busi_groups), \
            "splits.json was made with a different --busi-groups setting; use a new --out folder"
        folds = splits["folds"]
    else:
        folds = make_folds(Y, G, a.folds, a.inner_val, a.split_seed)
        split_file.write_text(json.dumps(dict(files=REL, labels=Y.tolist(), groups=G.tolist(),
                                              grouped=bool(a.busi_groups), folds=folds)))
    rows = []
    for k, f in enumerate(folds):
        for part in ("train", "val", "test"):
            c = np.bincount(Y[f[part]], minlength=3)
            rows.append(dict(fold=k, part=part, n=int(c.sum()), **{CLASSES[i]: int(c[i]) for i in range(3)}))
    pd.DataFrame(rows).to_csv(out / "split_counts.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    cfg = dict(vars(a))
    cfg["optimizer_hyperparameters"] = {o: optimizer_config(o, a) for o in ALL_OPTIMS}
    cfg["pretrained_weights"] = {m: str(pretrained_weights(m)) for m in ALL_MODELS}
    cfg["scheduler"] = dict(type="ReduceLROnPlateau", mode="max", monitor="inner-val accuracy",
                            factor=a.lr_factor, patience=a.lr_patience)
    cfg["early_stopping"] = dict(monitor="inner-val accuracy", patience=a.patience)
    cfg["loss"] = "CrossEntropyLoss, inverse-frequency class weights N/(3*n_c) from the training part of each fold"
    cfg["torch_version"], cfg["torchvision_version"] = torch.__version__, __import__("torchvision").__version__
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))

    fold_ids = a.only_folds if a.only_folds is not None else range(len(folds))
    for m in a.models:
        for o in a.optimizers:
            for k in fold_ids:
                f = folds[k]
                train_one(m, o, k, np.array(f["train"]), np.array(f["val"]), np.array(f["test"]),
                          P, Y, bb, a, device, out)
    summarise(out)


if __name__ == "__main__":
    main()
