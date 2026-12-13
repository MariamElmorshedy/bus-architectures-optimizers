"""Statistical tests reported in the article.

    python analysis/statistics.py

1. Friedman test of the four optimizers within each architecture (fold-level macro F1,
   seed 42): average ranks for ties and the correction for ties; Holm correction over
   the eight architectures.
2. Paired comparisons of the configurations trained with three seeds: exact Wilcoxon
   signed-rank test over the 15 matched fold-seed runs (exact permutation distribution
   with average ranks, zero differences removed) and exact McNemar test on the pooled
   out-of-fold predictions of each seed (n = 780); Holm correction over the comparisons.
3. Paired bootstrap of the difference in BUS-BRA malignant AUC (mean of the five fold
   models, seed 42): images resampled with replacement within each class.
"""
import itertools

import numpy as np
from scipy import stats

from common import (MAIN_SEED, MODELS, MODEL_NAMES, OPTIMIZERS, OPT_NAMES, TABLES,
                    busbra_malignant_probability, busi_runs, load_predictions, splits)

COMPARISONS = [
    (("vit_b_16", "adam"), ("vit_b_16", "rmsprop")),
    (("convnext_tiny", "adamw"), ("vit_b_16", "adam")),
    (("convnext_tiny", "adamw"), ("swin_t", "lion")),
    (("convnext_tiny", "adamw"), ("vgg16_bn", "adamw")),
    (("vgg16_bn", "adamw"), ("swin_t", "lion")),
    (("convnext_tiny", "adamw"), ("convnext_tiny", "adam")),
]
BOOTSTRAP = [
    (("convnext_tiny", "adamw"), ("densenet121", "lion")),
    (("convnext_tiny", "adamw"), ("efficientnet_b0", "lion")),
    (("convnext_tiny", "adamw"), ("efficientnet_b0", "adam")),
    (("convnext_tiny", "adamw"), ("vgg16_bn", "adamw")),
]


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def friedman(df):
    rows = []
    for m in MODELS:
        sub = df[(df.model == m) & (df.seed == MAIN_SEED)]
        table = sub.pivot(index="fold", columns="optimizer", values="macro_f1")[OPTIMIZERS]
        chi2, p = stats.friedmanchisquare(*table.values.T)  # tie-corrected
        rows.append((MODEL_NAMES[m], chi2, p))
    adjusted = holm([r[2] for r in rows])
    print("Friedman test (fold-level macro F1, seed 42, df = 3)")
    for (name, chi2, p), padj in zip(rows, adjusted):
        print(f"  {name:16s} chi2 = {chi2:5.2f}  p = {p:.3f}  Holm p = {padj:.3f}")


def wilcoxon_exact(d):
    """Two-sided exact signed-rank test with average ranks for ties; zeros removed."""
    d = np.round(np.asarray(d, dtype=float), 10)
    d = d[d != 0]
    ranks = stats.rankdata(np.abs(d))
    observed = ranks[d > 0].sum()
    centre = ranks.sum() / 2
    count = total = 0
    for signs in itertools.product((0, 1), repeat=len(d)):
        total += 1
        count += abs(np.dot(ranks, signs) - centre) >= abs(observed - centre) - 1e-9
    return count / total


def paired_values(df, model, optimizer, metric):
    sub = df[(df.model == model) & (df.optimizer == optimizer)].sort_values(["seed", "fold"])
    return sub[metric].to_numpy()


def correct_out_of_fold(model, optimizer, seed):
    correct = np.zeros(len(splits()["files"]), dtype=bool)
    for fold in range(5):
        z = load_predictions(model, optimizer, fold, seed)
        correct[z["busi_test_idx"]] = z["busi_logits"].argmax(1) == z["busi_y"]
    return correct


def mcnemar_exact(a, b):
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    return stats.binomtest(n01, n01 + n10, 0.5).pvalue


def paired_comparisons(df):
    rows = []
    for a, b in COMPARISONS:
        acc_a, acc_b = paired_values(df, *a, "accuracy"), paired_values(df, *b, "accuracy")
        f1_a, f1_b = paired_values(df, *a, "macro_f1"), paired_values(df, *b, "macro_f1")
        d = acc_a - acc_b
        mc = [mcnemar_exact(correct_out_of_fold(*a, s), correct_out_of_fold(*b, s)) for s in (42, 1, 2)]
        rows.append((a, b, d.mean(), (d > 0).sum(), (d < 0).sum(),
                     wilcoxon_exact(d), wilcoxon_exact(f1_a - f1_b), mc))
    adjusted = holm([r[5] for r in rows])
    print("\nPaired comparisons over 15 fold-seed runs (exact Wilcoxon) and pooled predictions (exact McNemar)")
    for (a, b, dm, w1, w2, pa, pf, mc), padj in zip(rows, adjusted):
        name = f"{MODEL_NAMES[a[0]]} + {OPT_NAMES[a[1]]} vs {MODEL_NAMES[b[0]]} + {OPT_NAMES[b[1]]}"
        print(f"  {name:45s} delta = {dm:+.3f}  wins {w1}/{w2}  p(acc) = {pa:.3f}  p(F1) = {pf:.3f}  "
              f"Holm p = {padj:.3f}  McNemar (42/1/2) = " + " / ".join(f"{p:.3f}" for p in mc))


def busbra_probabilities(model, optimizer, seed=MAIN_SEED):
    probs, y = [], None
    for fold in range(5):
        z = load_predictions(model, optimizer, fold, seed)
        probs.append(busbra_malignant_probability(z["busbra_logits"]))
        y = z["busbra_y"]
    return np.array(probs), y


def auc_rows(scores, y):
    """AUC of every row of scores (one fold model per row), computed from ranks."""
    ranks = stats.rankdata(scores, axis=1)
    n1 = y.sum()
    n0 = len(y) - n1
    return (ranks[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n0 * n1)


def bootstrap(n_resamples=5000, seed=0):
    rng = np.random.default_rng(seed)
    print("\nPaired bootstrap of the BUS-BRA malignant AUC (mean of five fold models, seed 42)")
    for a, b in BOOTSTRAP:
        pa, y = busbra_probabilities(*a)
        pb, _ = busbra_probabilities(*b)
        auc_a, auc_b = auc_rows(pa, y).mean(), auc_rows(pb, y).mean()
        neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
        diffs = np.empty(n_resamples)
        for i in range(n_resamples):
            idx = np.concatenate([rng.choice(neg, len(neg)), rng.choice(pos, len(pos))])
            diffs[i] = auc_rows(pa[:, idx], y[idx]).mean() - auc_rows(pb[:, idx], y[idx]).mean()
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
        print(f"  {MODEL_NAMES[a[0]]} + {OPT_NAMES[a[1]]} ({auc_a:.3f}) vs "
              f"{MODEL_NAMES[b[0]]} + {OPT_NAMES[b[1]]} ({auc_b:.3f}): difference {auc_a - auc_b:+.3f}, "
              f"95% CI [{lo:+.3f}, {hi:+.3f}], p = {p:.3f}")


def main():
    df = busi_runs()
    friedman(df)
    paired_comparisons(df)
    bootstrap()


if __name__ == "__main__":
    main()
