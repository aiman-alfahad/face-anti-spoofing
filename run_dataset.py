#!/usr/bin/env python3
"""Run the PAD pipeline on a REAL dataset stored as image folders.

Public databases (Replay-Attack, CASIA-FASD, NUAA, OULU-NPU, MSU-MFSD) must be
requested from their owners under a licence agreement; nothing is downloaded
here. Extract frames (ideally face crops) into::

    data/<dataset>/{train,devel,test}/real/*.png
    data/<dataset>/{train,devel,test}/attack[/<attack_type>]/*.png

then:

    python run_dataset.py --root data/replay-attack --features hsv+ycbcr
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from fas import plots
from fas.datasets import DATASET_INFO, load_folder_dataset
from fas.features import build_extractor
from fas.pipeline import run_experiment


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset folder containing train/ devel/ test/")
    ap.add_argument("--features", default="hsv+ycbcr",
                    help="e.g. gray | hsv | ycbcr | hsv+ycbcr | hsv+ycbcr+fft | lpq-gray")
    ap.add_argument("--classifier", default="svm", choices=["svm", "logreg"])
    ap.add_argument("--size", type=int, default=64, help="images are resized to size x size")
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="random subsample per class and split (speed)")
    ap.add_argument("--grid", type=int, default=1, help="spatial grid for LBP histograms")
    ap.add_argument("--out", default=None, help="output folder (default results/<dataset name>)")
    a = ap.parse_args(argv)

    try:
        splits = load_folder_dataset(a.root, a.size, a.max_per_class)
    except FileNotFoundError as e:
        print(f"ERROR: could not load a dataset from '{a.root}'.\n{e}\n", file=sys.stderr)
        print("Where to request the public databases (licence agreements required):", file=sys.stderr)
        for k, v in DATASET_INFO.items():
            print(f"  - {k}: {v}", file=sys.stderr)
        return 2

    name = os.path.basename(os.path.normpath(a.root))
    out = a.out or os.path.join("results", name)
    os.makedirs(out, exist_ok=True)
    for k, s in splits.items():
        print(f"{k:5s}: {s.summary()}")
    t0 = time.time()
    r = run_experiment(build_extractor(a.features, grid=a.grid), splits, classifier=a.classifier)
    t = r["test"]
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()}, indent=1))
    res = {k: v for k, v in r.items() if k not in ("scores", "model")}
    res["dataset_root"] = os.path.abspath(a.root)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    plots.score_distributions(r["scores"]["test"], splits["test"], r["threshold_from_devel"],
                              os.path.join(out, "score_distributions.png"), a.features,
                              title_note=f"dataset: {name}")
    plots.roc_det({a.features: r}, splits["test"].labels, os.path.join(out, "roc_det.png"),
                  title_note=f"dataset: {name}")
    print(f"saved -> {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
