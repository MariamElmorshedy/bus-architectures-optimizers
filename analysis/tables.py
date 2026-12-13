"""Result tables (mean ± SD over the five test folds) written to results/tables/.

    python analysis/tables.py
"""
import numpy as np
import pandas as pd

from common import (MAIN_SEED, MODELS, MODEL_NAMES, OPTIMIZERS, OPT_NAMES, TABLES,
                    busbra_runs, busi_runs, mean_sd)

BUSI_COLUMNS = {
    "busi_cv": ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
    "busi_clinical": ["macro_auc_ovr", "sens_malignant", "spec_malignant", "auc_malignant"],
    "busi_benign": ["sens_benign", "spec_benign", "auc_benign"],
    "busi_malignant": ["sens_malignant", "spec_malignant", "auc_malignant"],
    "busi_normal": ["sens_normal", "spec_normal", "auc_normal"],
}
BUSBRA_COLUMNS = {
    "busbra_external": ["accuracy", "macro_f1", "sens_malignant", "spec_malignant", "auc_malignant"],
    "busbra_additional": ["macro_precision", "macro_recall", "macro_f1",
                          "frac_predicted_normal", "frac_predicted_normal_malignant"],
}


def summary(df, columns, seed=MAIN_SEED):
    rows = []
    for m in MODELS:
        for o in OPTIMIZERS:
            sub = df[(df.model == m) & (df.optimizer == o) & (df.seed == seed)]
            assert len(sub) == 5, (m, o, len(sub))
            rows.append({"Model": MODEL_NAMES[m], "Optimizer": OPT_NAMES[o],
                         **{c: mean_sd(sub[c]) for c in columns}})
    return pd.DataFrame(rows)


def fold_table(df, seed=MAIN_SEED):
    rows = []
    for m in MODELS:
        for o in OPTIMIZERS:
            sub = df[(df.model == m) & (df.optimizer == o) & (df.seed == seed)].sort_values("fold")
            rows.append({"Model": MODEL_NAMES[m], "Optimizer": OPT_NAMES[o],
                         **{f"Fold {f + 1}": f"{a:.3f}" for f, a in zip(sub.fold, sub.accuracy)},
                         "Median epoch": int(np.median(sub.best_epoch))})
    return pd.DataFrame(rows)


def seed_table(busi, busbra):
    """Configurations trained with all three seeds (42, 1 and 2)."""
    rows = []
    for (m, o), sub in busi.groupby(["model", "optimizer"]):
        if sorted(sub.seed.unique()) != [1, 2, 42]:
            continue
        bb = busbra[(busbra.model == m) & (busbra.optimizer == o)]
        rows.append({"Configuration": f"{MODEL_NAMES[m]} + {OPT_NAMES[o]}",
                     "Accuracy (15 runs)": mean_sd(sub.accuracy),
                     "Macro F1 (15 runs)": mean_sd(sub.macro_f1),
                     "Macro AUC (15 runs)": mean_sd(sub.macro_auc_ovr),
                     **{f"Accuracy seed {s}": f"{sub[sub.seed == s].accuracy.mean():.3f}" for s in (42, 1, 2)},
                     "BUS-BRA malignant AUC (15 runs)": mean_sd(bb.auc_malignant)})
    return pd.DataFrame(rows)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    busi, busbra = busi_runs(), busbra_runs()
    for name, cols in BUSI_COLUMNS.items():
        summary(busi, cols).to_csv(TABLES / f"{name}.csv", index=False)
    for name, cols in BUSBRA_COLUMNS.items():
        summary(busbra, cols).to_csv(TABLES / f"{name}.csv", index=False)
    fold_table(busi).to_csv(TABLES / "busi_folds.csv", index=False)
    seed_table(busi, busbra).to_csv(TABLES / "seeds.csv", index=False)
    print(f"tables written to {TABLES}")


if __name__ == "__main__":
    main()
