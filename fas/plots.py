"""Matplotlib figures (headless 'Agg' backend)."""
from __future__ import annotations

import os
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from .datasets import BONA_FIDE, Split  # noqa: E402
from .features import convert, lbp_uniform, n_uniform_bins  # noqa: E402
from .metrics import error_curves, roc_curve  # noqa: E402

SYN = "SYNTHETIC data - not real-world performance"
COLOURS = {BONA_FIDE: "tab:green", "print": "tab:orange", "replay": "tab:purple", "attack": "tab:red"}


def _save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def example_grid(split: Split, path: str, n_cols: int = 6, title_note: str = SYN):
    kinds = [BONA_FIDE] + sorted(set(split.attack_types) - {BONA_FIDE})
    fig, axes = plt.subplots(len(kinds), n_cols, figsize=(1.6 * n_cols, 1.75 * len(kinds)))
    axes = np.atleast_2d(axes)
    for r, k in enumerate(kinds):
        idx = [i for i, t in enumerate(split.attack_types) if t == k][:n_cols]
        for c in range(n_cols):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            if c < len(idx):
                ax.imshow(split.images[idx[c]], interpolation="nearest")
            if c == 0:
                ax.set_ylabel(k.replace("_", " "), fontsize=10)
    fig.suptitle(f"Example images ({title_note})", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def mean_lbp_histograms(split: Split, path: str, channels=(("gray", 0, "Gray"),
                                                            ("hsv", 1, "HSV: S"),
                                                            ("ycbcr", 2, "YCbCr: Cr")),
                        R: float = 1, title_note: str = SYN):
    kinds = [BONA_FIDE] + sorted(set(split.attack_types) - {BONA_FIDE})
    stack = np.stack(split.images)
    types = np.asarray(split.attack_types)
    nb = n_uniform_bins(8)
    fig, axes = plt.subplots(len(channels), 1, figsize=(8.5, 2.3 * len(channels)), sharex=True)
    for ax, (space, ch, label) in zip(np.atleast_1d(axes), channels):
        lab = lbp_uniform(convert(stack, space)[..., ch], 8, R)
        for k in kinds:
            sel = lab[types == k].reshape(-1)
            h = np.bincount(sel, minlength=nb) / sel.size
            ax.plot(np.arange(nb), h, marker=".", lw=1.2, label=k.replace("_", " "), color=COLOURS.get(k))
        ax.set_ylabel("frequency")
        ax.set_title(f"Mean uniform LBP(8,{R:g}) histogram - {label}", fontsize=9)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=8, ncol=3)
    np.atleast_1d(axes)[-1].set_xlabel("uniform pattern label (58 = non-uniform)")
    fig.suptitle(title_note, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def score_distributions(scores, split: Split, threshold: float, path: str, name: str,
                        title_note: str = SYN):
    scores = np.asarray(scores)
    types = np.asarray(split.attack_types)
    kinds = [BONA_FIDE] + sorted(set(types) - {BONA_FIDE})
    bins = np.linspace(scores.min(), scores.max(), 40)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k in kinds:
        ax.hist(scores[types == k], bins=bins, alpha=0.5, label=k.replace("_", " "),
                color=COLOURS.get(k), density=True)
    ax.axvline(threshold, color="k", ls="--", label=f"threshold from devel EER ({threshold:.2f})")
    ax.set_xlabel("bona fide score (higher = more likely bona fide)")
    ax.set_ylabel("density")
    ax.set_title(f"Test score distributions - {name}\n{title_note}", fontsize=9)
    ax.legend(fontsize=8)
    return _save(fig, path)


def roc_det(results: Dict[str, Dict], test_labels, path: str, title_note: str = SYN):
    labels = np.asarray(test_labels)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ticks = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6])
    for name, r in results.items():
        s = np.asarray(r["scores"]["test"])
        b, a = s[labels == 1], s[labels == 0]
        fpr, tpr, _ = roc_curve(b, a)
        a1.plot(fpr, tpr, lw=1.4, label=f"{name} (EER {100 * r['test']['EER_on_this_set']:.1f}%)")
        _, ap, bp = error_curves(b, a)
        eps = 0.5 / max(len(a), len(b))
        a2.plot(norm.ppf(np.clip(ap, eps, 1 - eps)), norm.ppf(np.clip(bp, eps, 1 - eps)), lw=1.4, label=name)
    a1.plot([0, 1], [0, 1], "k:", lw=0.8)
    a1.set_xlabel("APCER (attacks accepted)"); a1.set_ylabel("1 - BPCER (bona fide accepted)")
    a1.set_title("ROC (test)", fontsize=10); a1.legend(fontsize=7, loc="lower right"); a1.grid(alpha=0.3)
    t = norm.ppf(ticks)
    a2.set_xticks(t); a2.set_xticklabels([f"{100 * v:g}" for v in ticks])
    a2.set_yticks(t); a2.set_yticklabels([f"{100 * v:g}" for v in ticks])
    a2.set_xlim(t[0], t[-1]); a2.set_ylim(t[0], t[-1])
    a2.plot(t, t, "k:", lw=0.8)
    a2.set_xlabel("APCER (%)"); a2.set_ylabel("BPCER (%)")
    a2.set_title("DET (test, normal-deviate axes)", fontsize=10); a2.legend(fontsize=7, loc="lower left"); a2.grid(alpha=0.3)
    fig.suptitle(title_note, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def ablation_bars(results: Dict[str, Dict], path: str, names: Sequence[str] = None,
                  title_note: str = SYN):
    names = list(names or results)
    metrics = [("ACER", lambda r: r["test"]["ACER"]), ("HTER", lambda r: r["test"]["HTER"]),
               ("test EER", lambda r: r["test"]["EER_on_this_set"])]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(1.5 * len(names) + 2.5, 3.8))
    for i, (m, f) in enumerate(metrics):
        vals = [100 * f(results[n]) for n in names]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("error (%) - lower is better")
    ax.set_title(f"Colour-space ablation, uniform LBP + linear SVM (test)\n{title_note}", fontsize=9)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)
