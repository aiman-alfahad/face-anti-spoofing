"""fas - lightweight texture-based face presentation-attack detection (PAD).

Modules: features (colour spaces, LBP, LPQ, FFT), datasets (folder loader and
SYNTHETIC demo generator), models (numpy linear classifiers), metrics
(ISO/IEC 30107-3 APCER/BPCER/ACER, HTER, EER), pipeline, plots.
"""
from .datasets import Split, SyntheticFASGenerator, load_folder_dataset, make_synthetic_dataset
from .features import (CNNExtractor, ColourLBPExtractor, ConcatExtractor, FeatureExtractor,
                       FFTExtractor, LPQExtractor, build_extractor)
from .metrics import eer, pad_report
from .models import LinearSVM, LogisticRegression, build_classifier
from .pipeline import extract_all, run_experiment

__version__ = "0.1.0"
__all__ = [
    "Split", "SyntheticFASGenerator", "load_folder_dataset", "make_synthetic_dataset",
    "FeatureExtractor", "ColourLBPExtractor", "LPQExtractor", "FFTExtractor", "ConcatExtractor",
    "CNNExtractor", "build_extractor", "LogisticRegression", "LinearSVM", "build_classifier",
    "eer", "pad_report", "run_experiment", "extract_all",
]
