#!/usr/bin/env python3
"""Train and export the small model used by the browser demo (docs/index.html).

The web model uses only features that plain JavaScript can recompute exactly:

* uniform LBP(P=8, R=1), one global 59-bin histogram per channel of HSV and
  YCbCr (6 x 59 = 354 values), and
* the 9 FFT descriptors of :func:`fas.features.fft_band_energy` on the gray
  image (8 log radial-band energies + spectral peakiness),

i.e. 363 features in total, followed by the project's own linear SVM
(Hellinger map + standardisation). Training uses the project's SYNTHETIC
dataset with the same fixed seeds as ``run_demo.py`` (seed 2020), C and the
decision threshold are chosen on devel (EER point), test metrics are reported.

Outputs
  tools/web_model.json      weights, normalisation, threshold, test metrics
  tools/web_reference.json  3 reference test images (base64 RGB) with the
                            Python features and scores, checked by
                            tools/check_web_features.js under node
  docs/index.html           the model JSON is embedded between the
                            /*MODEL_JSON_START*/ ... /*MODEL_JSON_END*/ markers,
                            and a compact copy of results/metrics.json between
                            /*RESULTS_JSON_START*/ ... /*RESULTS_JSON_END*/

    python tools/export_web_model.py

THE DATA IS SYNTHETIC: the exported model's numbers say nothing about
real-world face anti-spoofing performance.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fas.datasets import make_synthetic_dataset  # noqa: E402
from fas.features import ColourLBPExtractor, ConcatExtractor, FFTExtractor  # noqa: E402
from fas.pipeline import extract_all, run_experiment  # noqa: E402

SEED = 2020
SEVERITY = 2.0


def build_web_extractor():
    return ConcatExtractor([ColourLBPExtractor(("hsv", "ycbcr"), radii=(1,)), FFTExtractor()])


def main():
    print(f"generating SYNTHETIC data (seed={SEED}, severity={SEVERITY}) ...")
    splits = make_synthetic_dataset(300, 150, 64, SEED, SEVERITY)
    ext = build_web_extractor()
    print("extracting web features (per image, like the browser) ...")
    feats = extract_all(ext, splits)   # ConcatExtractor -> per-image extract()
    print("training linear SVM, C and threshold on devel ...")
    r = run_experiment(ext, splits, classifier="svm", features=feats)
    clf, t = r["model"], r["test"]
    print(f"  dim={r['n_features']} C={r['C']} devel EER={100 * r['devel_EER']:.1f}% "
          f"test APCER print={100 * t['APCER_print']:.1f}% replay={100 * t['APCER_replay']:.1f}% "
          f"BPCER={100 * t['BPCER']:.1f}% ACER={100 * t['ACER']:.1f}% HTER={100 * t['HTER']:.1f}% "
          f"EER={100 * t['EER_on_this_set']:.1f}% AUC={t['AUC']:.3f}")

    model = {
        "description": "Linear SVM on uniform LBP(8,1) of HSV+YCbCr channels + 9 FFT band features (gray). "
                       "Trained on SYNTHETIC data (seed 2020) with fas/ code; not a real-world model.",
        "features": ["lbp_r1:hsv(h,s,v)", "lbp_r1:ycbcr(y,cb,cr)", "fft_band_energy(gray, 8 bands + peak)"],
        "n_features": int(r["n_features"]),
        "sqrt_features": bool(clf.sqrt_features),
        "mean": clf.scaler_.mean_.tolist(),
        "scale": clf.scaler_.scale_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": float(clf.intercept_),
        "threshold": float(r["threshold_from_devel"]),
        "C": r["C"],
        "devel_EER": float(r["devel_EER"]),
        "test": {k: float(v) for k, v in t.items()},
        "data": {"generator": "fas.datasets.SyntheticFASGenerator", "seed": SEED, "severity": SEVERITY,
                 "per_split": "300 bona fide + 150 print + 150 replay"},
    }
    with open(os.path.join(ROOT, "tools", "web_model.json"), "w") as f:
        json.dump(model, f)

    # reference images: first bona fide, print and replay image of the test split
    te = splits["test"]
    refs = []
    for kind in ("bona_fide", "print", "replay"):
        i = te.attack_types.index(kind)
        img = te.images[i]
        x = ext.extract(img)
        refs.append({
            "kind": kind, "test_index": i, "shape": list(img.shape),
            "rgb_base64": base64.b64encode(np.ascontiguousarray(img, dtype=np.uint8).tobytes()).decode(),
            "features": x.tolist(),
            "score": float(clf.decision_function(x[None])[0]),
        })
    with open(os.path.join(ROOT, "tools", "web_reference.json"), "w") as f:
        json.dump({"note": "SYNTHETIC test images; features from fas.features, score from the exported SVM",
                   "references": refs}, f)

    # embed into docs/index.html
    html_path = os.path.join(ROOT, "docs", "index.html")
    if os.path.exists(html_path):
        with open(html_path, encoding="utf-8") as f:
            html = f.read()
        compact = json.dumps(_round_model(model), separators=(",", ":"))
        new, n = re.subn(r"/\*MODEL_JSON_START\*/.*?/\*MODEL_JSON_END\*/",
                         lambda m: "/*MODEL_JSON_START*/" + compact + "/*MODEL_JSON_END*/", html, flags=re.S)
        if n != 1:
            raise SystemExit("model markers not found in docs/index.html")
        res = json.dumps(_results_summary(), separators=(",", ":"))
        new, n = re.subn(r"/\*RESULTS_JSON_START\*/.*?/\*RESULTS_JSON_END\*/",
                         lambda m: "/*RESULTS_JSON_START*/" + res + "/*RESULTS_JSON_END*/", new, flags=re.S)
        if n != 1:
            raise SystemExit("results markers not found in docs/index.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(new)
        print(f"embedded model into {html_path}")
    print("wrote tools/web_model.json and tools/web_reference.json")


def _results_summary():
    """Compact copy of results/metrics.json (written by run_demo.py) for the static results section."""
    with open(os.path.join(ROOT, "results", "metrics.json")) as f:
        d = json.load(f)
    keys = ("APCER_print", "APCER_replay", "APCER_max", "BPCER", "ACER", "HTER", "EER_on_this_set", "AUC")
    out = {"warning": d["WARNING"], "config": {k: d["config"][k] for k in
                                               ("n_bona_fide_per_split", "n_per_attack_type_per_split", "seed",
                                                "severity")}, "results": {}}
    for clf, rs in d["results"].items():
        out["results"][clf] = {name: dict({"dim": r["n_features"], "devel_EER": r["devel_EER"]},
                                          **{k: r["test"][k] for k in keys}) for name, r in rs.items()}
    return out


def _round_model(m):
    """Embedded copy: 9 significant digits keep scores identical to ~1e-7."""
    out = dict(m)
    for k in ("mean", "scale", "coef"):
        out[k] = [float(f"{v:.9g}") for v in m[k]]
    out["test"] = {k: round(v, 4) for k, v in m["test"].items()}
    return out


if __name__ == "__main__":
    main()
