"""PAD metrics following ISO/IEC 30107-3 terminology.

Convention: scores are "bona fide scores" (higher = more likely bona fide);
a presentation is ACCEPTED as bona fide when ``score >= threshold``.

* APCER(species) - proportion of attack presentations of one PAI species
  wrongly accepted as bona fide. ISO/IEC 30107-3 asks for APCER per species;
  the overall APCER reported here is the maximum over species (worst case),
  as in the OULU-NPU protocols.
* BPCER - proportion of bona fide presentations wrongly rejected.
* ACER = (APCER_max + BPCER) / 2 - widely reported in the literature, although
  the 2017 edition of ISO/IEC 30107-3 discourages combining the two errors.
* HTER = (FAR + FRR) / 2 with all attacks pooled (Replay-Attack style).
* EER - operating point where pooled APCER equals BPCER.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .datasets import BONA_FIDE


def apcer(attack_scores, threshold: float) -> float:
    s = np.asarray(attack_scores, float)
    return float(np.mean(s >= threshold)) if s.size else float("nan")


def bpcer(bona_scores, threshold: float) -> float:
    s = np.asarray(bona_scores, float)
    return float(np.mean(s < threshold)) if s.size else float("nan")


def error_curves(bona_scores, attack_scores):
    """Return (thresholds, apcer, bpcer) evaluated at every distinct score (+inf)."""
    b = np.asarray(bona_scores, float)
    a = np.asarray(attack_scores, float)
    thr = np.unique(np.concatenate([b, a, [np.inf]]))
    a_sorted, b_sorted = np.sort(a), np.sort(b)
    ap = 1.0 - np.searchsorted(a_sorted, thr, side="left") / a.size   # P(attack >= t)
    bp = np.searchsorted(b_sorted, thr, side="left") / b.size         # P(bona < t)
    return thr, ap, bp


def eer(bona_scores, attack_scores):
    """Equal error rate and the threshold achieving it.

    Scans every candidate threshold and returns the one minimising
    |APCER - BPCER|; the EER is the mean of the two at that point (ties are
    broken by the smallest mean error). A perfect separator gives 0.
    """
    thr, ap, bp = error_curves(bona_scores, attack_scores)
    gap = np.abs(ap - bp)
    best = np.flatnonzero(gap == gap.min())
    mean = (ap + bp) / 2.0
    i = best[np.argmin(mean[best])]
    t = thr[i]
    if not np.isfinite(t):  # everything rejected; pick a finite threshold just above max
        t = float(np.max(np.concatenate([np.ravel(bona_scores), np.ravel(attack_scores)]))) + 1e-9
    return float(mean[i]), float(t)


def roc_curve(bona_scores, attack_scores):
    """(APCER, 1 - BPCER) pairs, i.e. false-accept rate vs true-accept rate."""
    thr, ap, bp = error_curves(bona_scores, attack_scores)
    return ap, 1.0 - bp, thr


def auc(bona_scores, attack_scores) -> float:
    fpr, tpr, _ = roc_curve(bona_scores, attack_scores)
    f, t = fpr[::-1], tpr[::-1]   # decreasing threshold -> both rates non-decreasing
    f = np.concatenate([[0.0], f, [1.0]])
    t = np.concatenate([[0.0], t, [1.0]])
    return float(np.sum(np.diff(f) * (t[1:] + t[:-1]) / 2.0))


def bpcer_at_apcer(bona_scores, attack_scores, target: float) -> float:
    """Lowest BPCER among thresholds with pooled APCER <= target."""
    _, ap, bp = error_curves(bona_scores, attack_scores)
    ok = ap <= target + 1e-12
    return float(bp[ok].min())


def pad_report(scores, labels, attack_types: Sequence[str], threshold: float) -> Dict[str, float]:
    """All ISO/IEC 30107-3 style numbers at a fixed (devel-chosen) threshold."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels).astype(int)
    types = np.asarray(attack_types)
    bona = scores[labels == 1]
    att = scores[labels == 0]
    out: Dict[str, float] = {"threshold": float(threshold)}
    species = sorted(set(types[labels == 0]) - {BONA_FIDE})
    per = {}
    for sp in species:
        per[sp] = apcer(scores[(labels == 0) & (types == sp)], threshold)
        out[f"APCER_{sp}"] = per[sp]
    out["APCER_max"] = max(per.values()) if per else float("nan")
    out["APCER_pooled"] = apcer(att, threshold)
    out["BPCER"] = bpcer(bona, threshold)
    out["ACER"] = (out["APCER_max"] + out["BPCER"]) / 2.0
    out["HTER"] = (out["APCER_pooled"] + out["BPCER"]) / 2.0
    out["EER_on_this_set"] = eer(bona, att)[0]
    out["AUC"] = auc(bona, att)
    return out
