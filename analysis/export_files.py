"""Tables of the splits, the per-image predictions and the training records.

    python analysis/export_files.py

data/groups_and_folds.csv        780 BUSI files: class, duplicate group, test fold and the
                                 partition (train / inner_val / test) in each fold
results/predictions_busi.csv     every run: file, fold, true class, three class probabilities
results/predictions_busbra.csv.gz  every run: BUS-BRA image index, file name, true class,
                                 three-class probabilities and the two-class malignant probability
results/training_records.csv     every run and epoch: losses, accuracies, learning rate and the
                                 epoch of the selected checkpoint

BUS-BRA file names follow the loading order of the data loader: the file names of each
class sorted alphabetically, benign first, masks excluded.
"""
import csv
import gzip
import json
import zipfile
import sys
from pathlib import Path

import numpy as np

from common import CLASSES, DATA, RESULTS, RUNS, busbra_malignant_probability, softmax, splits


def busbra_names(zip_or_dir):
    p = Path(zip_or_dir)
    if p.is_dir():
        names = [f"{c}/{f.name}" for c in ("benign", "malignant") for f in sorted((p / c).glob("*.png"))
                 if "_mask" not in f.name]
    else:
        z = zipfile.ZipFile(p)
        names = []
        for c in ("benign", "malignant"):
            names += sorted(n.split("/", 1)[1] for n in z.namelist()
                            if n.startswith(f"BUS-BRA/{c}/") and n.endswith(".png") and "_mask" not in n)
    return names


def main(busbra_source=None):
    s = splits()
    n = len(s["files"])
    partition = [[""] * 5 for _ in range(n)]
    test_fold = [0] * n
    for f, fold in enumerate(s["folds"]):
        for key, name in (("train", "train"), ("val", "inner_val"), ("test", "test")):
            for i in fold[key]:
                partition[i][f] = name
                if key == "test":
                    test_fold[i] = f + 1
    with open(DATA / "groups_and_folds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "duplicate_group", "test_fold"] + [f"partition_fold{i}" for i in range(1, 6)])
        for i in range(n):
            w.writerow([s["files"][i], CLASSES[s["labels"][i]], s["groups"][i], test_fold[i]] + partition[i])

    names = busbra_names(busbra_source) if busbra_source else None
    with open(RESULTS / "predictions_busi.csv", "w", newline="") as fb, \
            gzip.open(RESULTS / "predictions_busbra.csv.gz", "wt", newline="") as fe, \
            open(RESULTS / "training_records.csv", "w", newline="") as ft:
        wb, we, wt = csv.writer(fb), csv.writer(fe), csv.writer(ft)
        wb.writerow(["model", "optimizer", "seed", "fold", "file", "true_class", "p_benign", "p_malignant", "p_normal"])
        we.writerow(["model", "optimizer", "seed", "fold", "image_index", "file", "true_class",
                     "p3_benign", "p3_malignant", "p3_normal", "p2_malignant"])
        wt.writerow(["model", "optimizer", "seed", "fold", "epoch", "train_loss", "train_acc", "inner_val_loss",
                     "inner_val_acc", "learning_rate", "selected_epoch", "epochs_run", "train_time_s"])
        for jf in sorted(RUNS.glob("*.json")):
            rec = json.loads(jf.read_text())
            z = np.load(jf.with_suffix(".npz"))
            key = [rec["model"], rec["optimizer"], rec["seed"], rec["fold"] + 1]
            for i, y, p in zip(z["busi_test_idx"], z["busi_y"], softmax(z["busi_logits"].astype(float))):
                wb.writerow(key + [s["files"][i], CLASSES[y]] + [f"{v:.6f}" for v in p])
            p3 = softmax(z["busbra_logits"].astype(float))
            p2 = busbra_malignant_probability(z["busbra_logits"])
            for i, (y, p, q) in enumerate(zip(z["busbra_y"], p3, p2)):
                we.writerow(key + [i, names[i] if names else "", CLASSES[y]] + [f"{v:.6f}" for v in p] + [f"{q:.6f}"])
            for h in rec["history"]:
                wt.writerow(key + [h["epoch"], f"{h['train_loss']:.6f}", f"{h['train_acc']:.6f}",
                                   f"{h['val_loss']:.6f}", f"{h['val_acc']:.6f}", h["lr"],
                                   rec["best_epoch"], rec["epochs_run"], f"{rec['train_time_s']:.1f}"])
    print("files written")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
