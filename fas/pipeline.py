"""End-to-end PAD protocol: extract -> train -> threshold on devel -> evaluate on test."""
from __future__ import annotations

import time
from typing import Dict, Optional, Sequence

import numpy as np

from .datasets import Split
from .features import FeatureExtractor
from .metrics import eer, pad_report
from .models import build_classifier


def extract_all(extractor: FeatureExtractor, splits: Dict[str, Split]) -> Dict[str, np.ndarray]:
    extractor.fit(splits["train"].images)
    return {name: extractor.transform(sp.images) for name, sp in splits.items()}


def run_experiment(extractor: FeatureExtractor, splits: Dict[str, Split],
                   classifier: str = "svm", Cs: Sequence[float] = (0.001, 0.01, 0.1, 1.0),
                   features: Optional[Dict[str, np.ndarray]] = None) -> Dict:
    """Run the standard protocol.

    1. features are extracted for train/devel/test;
    2. for each regularisation value ``C`` a classifier is trained on train
       and scored on devel; the ``C`` with the lowest devel EER is kept;
    3. the decision threshold is the devel EER threshold;
    4. that fixed threshold is applied to the test scores (APCER, BPCER,
       ACER, HTER), and the threshold-free test EER is also reported.
    The test set is never used for any choice.
    """
    t0 = time.time()
    feats = features if features is not None else extract_all(extractor, splits)
    t_feat = time.time() - t0
    tr, dv, te = splits["train"], splits["devel"], splits["test"]
    best = None
    for C in Cs:
        clf = build_classifier(classifier, C=C).fit(feats["train"], tr.labels)
        s_dev = clf.decision_function(feats["devel"])
        e, thr = eer(s_dev[dv.labels == 1], s_dev[dv.labels == 0])
        if best is None or e < best[0] - 1e-12:
            best = (e, thr, C, clf, s_dev)
    dev_eer, thr, C, clf, s_dev = best
    s_test = clf.decision_function(feats["test"])
    report = pad_report(s_test, te.labels, te.attack_types, thr)
    return {
        "feature_set": extractor.name,
        "classifier": classifier,
        "C": C,
        "n_features": int(feats["train"].shape[1]),
        "devel_EER": dev_eer,
        "threshold_from_devel": thr,
        "test": report,
        "feature_seconds": round(t_feat, 2),
        "scores": {"devel": s_dev, "test": s_test},
        "model": clf,
    }
