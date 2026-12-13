"""Figures of the article (vector PDF) from the saved results.

    python analysis/figures.py

Figure 1  preprocessing and evaluation pipeline
Figure 2  BUSI accuracy of the 32 configurations (seed 42)
Figure 3  BUSI confusion matrices of ConvNeXt-Tiny, Swin-Tiny and ViT-B/16
Figure 4  BUS-BRA accuracy and malignant AUC of the 32 configurations
Figure 5  BUS-BRA row-normalized confusion matrices of ConvNeXt-Tiny
S1-S16    confusion matrices of all architectures on BUSI and BUS-BRA (figures/supplementary/)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from common import (FIGURES, MAIN_SEED, MODELS, MODEL_NAMES, OPTIMIZERS, OPT_NAMES,
                    busbra_runs, busi_runs, load_predictions)

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.linewidth": 0.6})
WIDTH = 6.9  # inches, full text width
STYLE = {"adam": ("o", "#1f6fb5"), "adamw": ("s", "#d9622b"),
         "rmsprop": ("^", "#1a9d77"), "lion": ("D", "#b8860b")}
PANEL_ORDER = ["adam", "adamw", "lion", "rmsprop"]
SHORT = {"convnext_tiny": "ConvNeXt-\nTiny", "swin_t": "Swin-\nTiny",
         "mobilenet_v3_large": "MobileNet\nV3-L", "densenet121": "DenseNet-\n121",
         "efficientnet_b0": "EfficientNet-\nB0"}


def model_order(busi):
    sub = busi[busi.seed == MAIN_SEED]
    return list(sub.groupby("model").accuracy.mean().sort_values(ascending=False).index)


def points(ax, df, metric, models, ylabel, ylim):
    for i, m in enumerate(models):
        for j, o in enumerate(OPTIMIZERS):
            v = df[(df.model == m) & (df.optimizer == o) & (df.seed == MAIN_SEED)][metric]
            marker, colour = STYLE[o]
            ax.errorbar(i + (j - 1.5) * 0.17, v.mean(), yerr=v.std(ddof=1), fmt=marker, color=colour,
                        ms=4, elinewidth=0.8, capsize=0, label=OPT_NAMES[o] if i == 0 else None)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([SHORT.get(m, MODEL_NAMES[m]) for m in models])
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.grid(axis="y", lw=0.4, color="#cccccc")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for i in range(1, len(models)):
        ax.axvline(i - 0.5, color="#e5e5e5", lw=0.5)


def busi_confusion(model, optimizer, seed=MAIN_SEED):
    cm = np.zeros((3, 3), dtype=int)
    for fold in range(5):
        z = load_predictions(model, optimizer, fold, seed)
        np.add.at(cm, (z["busi_y"], z["busi_logits"].argmax(1)), 1)
    return cm


def busbra_confusion(model, optimizer, seed=MAIN_SEED):
    """Row-normalized 2x2 matrix, averaged over the five fold models."""
    mats = []
    for fold in range(5):
        z = load_predictions(model, optimizer, fold, seed)
        logits = z["busbra_logits"][:, :2]
        cm = np.zeros((2, 2))
        np.add.at(cm, (z["busbra_y"], (logits[:, 1] > logits[:, 0]).astype(int)), 1)
        mats.append(cm / cm.sum(1, keepdims=True))
    return np.mean(mats, axis=0)


def draw_matrix(ax, values, labels, fmt, shade):
    ax.imshow(shade, cmap="Blues", vmin=0, vmax=1.15)
    n = len(labels)
    for r in range(n):
        for c in range(n):
            ax.text(c, r, fmt(values[r, c]), ha="center", va="center", fontsize=8,
                    color="white" if shade[r, c] > 0.6 else "black")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels)
    ax.tick_params(length=2)


def figure1():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x, y, w, h, title, text):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc="#c5dbd6", ec="#1e3a38", lw=0.6))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8,
                fontweight="bold", color="#1e3a38")
        ax.text(x + w / 2, y + h * 0.30, text, ha="center", va="center", fontsize=8,
                color="#1e3a38", linespacing=1.15)

    arrow = dict(arrowstyle="-|>", color="#1e3a38", lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=9)
    xs, w = [0.3, 17.6, 34.9, 52.2], 15.5
    steps = [("Resizing", "All images to\n224×224 pixels"), ("Tensors", "Conversion to\n3 channels"),
             ("Normalization", "ImageNet mean\nand SD"), ("Grouped CV", "5 folds; duplicate\ngroups together")]
    for x, (t, s) in zip(xs, steps):
        box(x, 11.5, w, 11, t, s)
    for x in xs[:-1]:
        ax.annotate("", xy=(x + w + 1.6, 17), xytext=(x + w + 0.3, 17), arrowprops=arrow)
    parts = [("Training (~68%)", "Ultrasound-specific\naugmentation", 23.5),
             ("Inner validation (~12%)", "Early stopping, LR schedule,\ncheckpoint selection", 12),
             ("Test fold (~20%)", "Final evaluation only;\nresize + normalize", 0.5)]
    ax.plot([68, 69.8], [17, 17], color="#1e3a38", lw=1.0)
    ax.plot([69.8, 69.8], [5.5, 28.5], color="#1e3a38", lw=1.0)
    for t, s, y in parts:
        box(72.3, y, 27.2, 10, t, s)
        ax.annotate("", xy=(72, y + 5), xytext=(69.8, y + 5), arrowprops=arrow)
    fig.tight_layout(pad=0.1)
    fig.savefig(FIGURES / "fig1_pipeline.pdf")
    plt.close(fig)


def figure2(busi, models):
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    points(ax, busi, "accuracy", models, "Accuracy", (0.5, 0.95))
    ax.legend(ncol=4, frameon=False, loc="lower left", handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "fig2_busi_accuracy.pdf")
    plt.close(fig)


def figure3():
    models = ["convnext_tiny", "swin_t", "vit_b_16"]
    fig, axs = plt.subplots(3, 4, figsize=(WIDTH, 5.7))
    for r, m in enumerate(models):
        for c, o in enumerate(PANEL_ORDER):
            cm = busi_confusion(m, o)
            ax = axs[r, c]
            draw_matrix(ax, cm, ["B", "M", "N"], str, cm / cm.sum(1, keepdims=True))
            ax.set_yticklabels(["B", "M", "N"] if c == 0 else [])
            ax.set_title(f"({'abcd'[c]}) {OPT_NAMES[o]}", fontsize=8, pad=3)
            if c == 0:
                ax.set_ylabel(f"{MODEL_NAMES[m]}\nTrue class")
            if r == 2:
                ax.set_xlabel("Predicted class")
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=1.6)
    fig.savefig(FIGURES / "fig3_busi_confusion.pdf")
    plt.close(fig)


def figure4(busbra, models):
    fig, axs = plt.subplots(2, 1, figsize=(WIDTH, 4.4), sharex=True)
    points(axs[0], busbra, "accuracy", models, "Accuracy", (0.55, 0.80))
    axs[0].axhline(1268 / 1875, color="#555555", lw=0.8, ls="--")
    axs[0].text(7.45, 0.679, "all benign: 0.676", ha="right", va="bottom", fontsize=8, color="#333333")
    axs[0].legend(ncol=4, frameon=False, loc="upper left", handletextpad=0.2, columnspacing=1.2)
    points(axs[1], busbra, "auc_malignant", models, "AUC (malignant)", (0.50, 0.80))
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "fig4_busbra_external.pdf")
    plt.close(fig)


def figure5():
    fig, axs = plt.subplots(1, 4, figsize=(WIDTH, 2.0), constrained_layout=True)
    for c, o in enumerate(PANEL_ORDER):
        cm = busbra_confusion("convnext_tiny", o)
        ax = axs[c]
        draw_matrix(ax, cm, ["Benign", "Malignant"], lambda v: f"{100 * v:.1f}%", cm)
        ax.set_yticklabels(["Benign", "Malignant"] if c == 0 else [], rotation=90, va="center")
        ax.set_title(f"({'abcd'[c]}) {OPT_NAMES[o]}", fontsize=8, pad=3)
        ax.set_xlabel("Predicted class")
        if c == 0:
            ax.set_ylabel("True class")
    fig.savefig(FIGURES / "fig5_busbra_confusion.pdf")
    plt.close(fig)


def supplementary():
    out = FIGURES / "supplementary"
    out.mkdir(parents=True, exist_ok=True)
    order = ["convnext_tiny", "densenet121", "efficientnet_b0", "mobilenet_v3_large",
             "resnet18", "swin_t", "vit_b_16", "vgg16_bn"]
    for m in order:
        fig, axs = plt.subplots(2, 2, figsize=(4.6, 4.3))
        for i, o in enumerate(PANEL_ORDER):
            cm = busi_confusion(m, o)
            ax = axs.flat[i]
            draw_matrix(ax, cm, ["Benign", "Malig.", "Normal"], str, cm / cm.sum(1, keepdims=True))
            ax.set_yticklabels(["Benign", "Malig.", "Normal"])
            ax.set_title(f"({'abcd'[i]}) {OPT_NAMES[o]}, accuracy {np.trace(cm) / cm.sum():.3f}", fontsize=8, pad=3)
            if i % 2 == 0:
                ax.set_ylabel("True class")
            if i >= 2:
                ax.set_xlabel("Predicted class")
        fig.tight_layout(pad=0.3, w_pad=0.8, h_pad=1.0)
        fig.savefig(out / f"busi_cm_{m}.pdf")
        plt.close(fig)

        fig, axs = plt.subplots(2, 2, figsize=(4.6, 4.0))
        for i, o in enumerate(PANEL_ORDER):
            cm = busbra_confusion(m, o)
            ax = axs.flat[i]
            draw_matrix(ax, cm, ["Benign", "Malignant"], lambda v: f"{100 * v:.1f}%", cm)
            ax.set_yticklabels(["Benign", "Malignant"], rotation=90, va="center")
            ax.set_title(f"({'abcd'[i]}) {OPT_NAMES[o]}", fontsize=8, pad=3)
            if i % 2 == 0:
                ax.set_ylabel("True class")
            if i >= 2:
                ax.set_xlabel("Predicted class")
        fig.tight_layout(pad=0.3, w_pad=0.8, h_pad=1.0)
        fig.savefig(out / f"busbra_cm_{m}.pdf")
        plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    busi, busbra = busi_runs(), busbra_runs()
    models = model_order(busi)
    figure1()
    figure2(busi, models)
    figure3()
    figure4(busbra, models)
    figure5()
    supplementary()
    print(f"figures written to {FIGURES}")


if __name__ == "__main__":
    main()
