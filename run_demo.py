#!/usr/bin/env python3
"""End-to-end demo on a SYNTHETIC dataset (no licensed data needed).

Generates procedural bona fide / print / replay images, extracts colour-texture
LBP features, trains linear classifiers, fixes the threshold on the devel set
(EER point), evaluates on the test set (ISO/IEC 30107-3 metrics) and writes
figures + metrics.json to ``results/``.

THE DATA IS SYNTHETIC: the numbers demonstrate that the pipeline works; they
do NOT measure real-world face anti-spoofing performance.

    python run_demo.py                 # default: 300 bona fide + 2x150 attacks per split
    python run_demo.py --quick         # small/fast run
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np

from fas import plots
from fas.datasets import make_synthetic_dataset
from fas.features import build_extractor
from fas.pipeline import extract_all, run_experiment

ABLATION = ["gray", "hsv", "ycbcr", "hsv+ycbcr"]
EXTRA = ["fft", "lpq-gray", "hsv+ycbcr+fft"]


def _clean(r):
    return {k: v for k, v in r.items() if k not in ("scores", "model")}


def _round(obj, nd=4):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, nd) for v in obj]
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-bona-fide", type=int, default=300, help="bona fide images per split")
    ap.add_argument("--n-per-attack", type=int, default=150, help="images per attack type per split")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2020)
    ap.add_argument("--severity", type=float, default=2.0, help="attack-artefact strength (higher = easier)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="tiny run (60 + 2x30 per split, no extras)")
    a = ap.parse_args(argv)
    if a.quick:
        a.n_bona_fide, a.n_per_attack = 60, 30
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    print(f"[1/5] generating SYNTHETIC data (seed={a.seed}, severity={a.severity}) ...")
    splits = make_synthetic_dataset(a.n_bona_fide, a.n_per_attack, a.size, a.seed, a.severity)
    for k, s in splits.items():
        print(f"      {k:5s}: {s.summary()}")

    print("[2/5] extracting features ...")
    feats = {}
    for sp in ["gray", "hsv", "ycbcr"]:
        feats[sp] = extract_all(build_extractor(sp), splits)
    feats["hsv+ycbcr"] = {k: np.hstack([feats["hsv"][k], feats["ycbcr"][k]]) for k in splits}
    extras = [] if a.quick else EXTRA
    if extras:
        feats["fft"] = extract_all(build_extractor("fft"), splits)
        feats["lpq-gray"] = extract_all(build_extractor("lpq-gray"), splits)
        feats["hsv+ycbcr+fft"] = {k: np.hstack([feats["hsv+ycbcr"][k], feats["fft"][k]]) for k in splits}

    print("[3/5] training (C chosen on devel EER) and evaluating on test ...")
    results = {"svm": {}, "logreg": {}}
    for clf in results:
        for name in ABLATION + extras:
            r = run_experiment(build_extractor(name), splits, classifier=clf, features=feats[name])
            results[clf][name] = r
            t = r["test"]
            print(f"      {clf:6s} {name:14s} dim={r['n_features']:4d} C={r['C']:<6g} devEER={100*r['devel_EER']:5.1f}% "
                  f"| test APCER_max={100*t['APCER_max']:5.1f}% BPCER={100*t['BPCER']:5.1f}% "
                  f"ACER={100*t['ACER']:5.1f}% HTER={100*t['HTER']:5.1f}% EER={100*t['EER_on_this_set']:5.1f}%")

    print("[4/5] figures ...")
    svm = results["svm"]
    best = "hsv+ycbcr"
    plots.example_grid(splits["test"], os.path.join(a.out, "examples.png"))
    plots.mean_lbp_histograms(splits["test"], os.path.join(a.out, "lbp_histograms.png"))
    plots.score_distributions(svm[best]["scores"]["test"], splits["test"],
                              svm[best]["threshold_from_devel"],
                              os.path.join(a.out, "score_distributions.png"), f"LBP {best} + linear SVM")
    plots.roc_det({k: svm[k] for k in ABLATION + extras}, splits["test"].labels,
                  os.path.join(a.out, "roc_det.png"))
    plots.ablation_bars(svm, os.path.join(a.out, "ablation.png"), names=ABLATION)

    print("[5/5] writing metrics.json ...")
    out = {
        "WARNING": "SYNTHETIC procedurally generated data - these numbers do NOT reflect real-world PAD performance.",
        "config": {"n_bona_fide_per_split": a.n_bona_fide, "n_per_attack_type_per_split": a.n_per_attack,
                   "attack_types": ["print", "replay"], "image_size": a.size, "seed": a.seed,
                   "severity": a.severity, "lbp": "uniform LBP P=8, R in {1,2}, global histogram per channel",
                   "protocol": "train on train; C and threshold (EER) chosen on devel; metrics on test",
                   "python": platform.python_version(), "numpy": np.__version__},
        "results": {clf: {k: _round(_clean(v)) for k, v in rs.items()} for clf, rs in results.items()},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(a.out, "results_table.md"), "w") as f:
        f.write("SYNTHETIC data - not real-world performance. Test set, threshold from devel EER.\n\n")
        f.write("| classifier | features | dim | APCER print | APCER replay | APCER max | BPCER | ACER | HTER | test EER | devel EER |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for clf, rs in results.items():
            for k, r in rs.items():
                t = r["test"]
                f.write(f"| {clf} | {k} | {r['n_features']} | {100*t['APCER_print']:.1f} | {100*t['APCER_replay']:.1f} | "
                        f"{100*t['APCER_max']:.1f} | {100*t['BPCER']:.1f} | {100*t['ACER']:.1f} | {100*t['HTER']:.1f} | "
                        f"{100*t['EER_on_this_set']:.1f} | {100*r['devel_EER']:.1f} |\n")
    print(f"done in {time.time() - t0:.0f}s -> {a.out}/")


if __name__ == "__main__":
    main()
