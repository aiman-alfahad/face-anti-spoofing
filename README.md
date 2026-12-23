# Face Anti-Spoofing: Colour-Texture LBP for Presentation-Attack Detection

[![tests](https://github.com/aiman-alfahad/face-anti-spoofing/actions/workflows/tests.yml/badge.svg)](https://github.com/aiman-alfahad/face-anti-spoofing/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

**[▶ Live demo](https://aiman-alfahad.github.io/face-anti-spoofing/)** — generate synthetic bona fide / print / replay faces in your browser, see their LBP histograms live and score them with a small linear SVM exported from this code (synthetic data only).

A small, fully reproducible Python pipeline for **face presentation-attack detection (PAD)**, sometimes called liveness or anti-spoofing. It uses hand-crafted texture descriptors: uniform Local Binary Patterns computed per channel in grayscale, HSV and YCbCr, plus optional LPQ and FFT features. A linear classifier sits on top, and evaluation follows **ISO/IEC 30107-3** (APCER per attack type, BPCER, ACER, plus HTER and EER).

Everything is written in **numpy / scipy** (no scikit-learn, no deep-learning framework), so it runs on a laptop CPU in about 2 minutes.

> **Important — synthetic demo data.** No licensed face database is included or downloaded. The demo runs on a **procedurally generated SYNTHETIC dataset** of face-like images with simulated print and replay artefacts. All numbers below come from that synthetic data. They show that the code works end-to-end, **not** how well it detects real spoofs. To get meaningful numbers, run `run_dataset.py` on a real database (see [Using a real dataset](#using-a-real-dataset)).

## Motivation

My M.Sc. thesis in Networks & Telecommunications (USTO-MB, Oran, Algeria, 2020), *"Identification de personnes par visage, robuste au spoofing"*, studied face recognition that holds up against spoofing. A related IWAISCA 2020 conference paper looked at CNN-based face anti-spoofing. This repository is a clean, open re-implementation of the classic **texture-based** baseline from that literature. It is written so that a CNN backbone can be plugged into the same evaluation protocol later. It is **not** the thesis code, and it does not reproduce the thesis or paper results.

## Install as a package

```bash
pip install git+https://github.com/aiman-alfahad/face-anti-spoofing.git
```

or download the latest version from [Releases](https://github.com/aiman-alfahad/face-anti-spoofing/releases).

## Method

| Stage | What is implemented | Where |
|---|---|---|
| Colour spaces | Gray (BT.601), HSV, YCbCr (JPEG full range); checked against matplotlib / Pillow in the tests | `fas/features.py` |
| Texture | Circular LBP(P=8, R) with bilinear interpolation, **uniform mapping (59 bins)**, multi-scale R ∈ {1, 2}, one histogram per channel (optional `grid×grid` spatial histograms) | `fas/features.py` |
| Extras | LPQ (Local Phase Quantisation, 256 bins); FFT radial-band energy + spectral peakiness (aimed at moiré and halftone patterns) | `fas/features.py` |
| Classifier | L2-regularised **linear SVM** (squared hinge) and **logistic regression**, solved with L-BFGS. Hellinger (sqrt) map, standardisation, balanced class weights | `fas/models.py` |
| Protocol | Train on *train*; regularisation C **and** decision threshold (EER point) chosen on *devel*; that fixed threshold is applied to *test* | `fas/pipeline.py` |
| Metrics | APCER per attack type and max, BPCER, ACER, HTER, EER, AUC, ROC/DET | `fas/metrics.py` |

The colour-texture idea follows Boulkenafet, Komulainen & Hadid (2015, 2016). Recapture through a printer or a screen changes chroma statistics more than luminance texture, so each channel of HSV and YCbCr is described separately and the histograms are concatenated. Gray LBP is the Määttä et al. (2011) style baseline.

### Plugging in a CNN later

Extractors implement `FeatureExtractor.fit(images)` / `.transform(images) -> (n, d)`. Classifiers implement `fit(X, y)` / `decision_function(X)` (higher = more bona fide). `fas.features.CNNExtractor` is an **interface stub only**: it raises `NotImplementedError`, and its docstring explains how to wrap a PyTorch or TensorFlow backbone. No CNN results are reported here.

## Synthetic demo data (what it is and is not)

`fas.datasets.SyntheticFASGenerator` renders 64×64 RGB images:

* **bona fide**: a shaded ellipsoidal "face" with a random skin tone, eyes, brows, mouth and multi-scale skin texture, on a random background;
* **print attack**: the same kind of scene after reduced colour gamut and contrast, a paper tint, a rotated **halftone dot screen** and ink blur;
* **replay attack**: the scene after a display gamma / colour shift, a rotated **sub-pixel grid**, low-frequency **moiré bands** and **specular glare**;
* **every** image (bona fide or attack) then passes through the same random camera model: white balance, exposure, defocus blur, sensor noise and JPEG (quality 55–95).

Artefact strength is random per image (`severity × U(0.1, 1)`, default `severity = 2.0`), so many attacks are only mildly distorted. The camera model also blurs and adds noise to all classes, so the classes overlap.

The difficulty was **tuned on purpose**. With weaker artefacts (the first version), every feature set was close to chance level (test ACER 40–48%). The artefacts were then strengthened until the task was neither trivial (ACER 0) nor random. You can change this with `--severity` (higher = easier). Seeds are fixed (`--seed 2020`; train, devel and test use different seeds), so every run gives the same numbers.

## Results (SYNTHETIC data — not real-world performance)

Default run: `python run_demo.py`. Each split has 300 bona fide + 150 print + 150 replay images. Test-set metrics in %, with the threshold fixed at the devel-set EER point. Numbers are copied from `results/results_table.md` / `results/metrics.json` produced by that run. It took about 90–100 s on 1.5 shared CPU cores.

**Linear SVM**

| Features | dim | APCER print | APCER replay | APCER max | BPCER | **ACER** | **HTER** | **test EER** | devel EER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LBP gray | 118 | 14.0 | 18.7 | 18.7 | 14.3 | 16.5 | 15.3 | 15.7 | 15.0 |
| LBP HSV | 354 | 11.3 | 15.3 | 15.3 | 16.0 | 15.7 | 14.7 | 14.7 | 16.3 |
| LBP YCbCr | 354 | 10.0 | 17.3 | 17.3 | 18.0 | 17.7 | 15.8 | 15.0 | 15.7 |
| LBP HSV+YCbCr | 708 | 6.7 | 16.7 | 16.7 | 16.7 | 16.7 | 14.2 | 12.7 | 15.0 |
| FFT bands only | 9 | 12.7 | 20.0 | 20.0 | 16.7 | 18.3 | 16.5 | 16.7 | 18.7 |
| LPQ gray | 256 | 29.3 | 13.3 | 29.3 | 25.7 | 27.5 | 23.5 | 23.3 | 19.3 |
| LBP HSV+YCbCr + FFT | 717 | 6.7 | 14.7 | 14.7 | 13.0 | **13.8** | **11.8** | **11.7** | 14.0 |

**Logistic regression** (same features): HSV+YCbCr → ACER 15.3 / HTER 13.5 / EER 13.3; HSV+YCbCr+FFT → ACER 13.3 / HTER 11.7 / EER 10.7; gray → ACER 16.2 / HTER 15.2 / EER 15.7. The full table is in `results/results_table.md`.

**Reading these numbers honestly**

* Each test set has 300 bona fide and 150 images per attack type, so one image is 0.33–0.67 percentage points. Differences of 1–3 points between gray, HSV and YCbCr are within noise.
* On this synthetic data, colour-space LBP helps **print** detection (APCER print 14.0 → 6.7 with HSV+YCbCr). It barely helps against replay. The clearest overall gain comes from **adding the FFT descriptor**, which targets the simulated halftone and moiré patterns. This is a property of the generator, not evidence about real attacks. The colour-texture papers by Boulkenafet et al. report clear gains over gray-scale LBP on real databases.
* Gray LPQ is the weakest descriptor here. Only its basic form is implemented (no decorrelation step).

### Figures

| | |
|---|---|
| ![examples](results/examples.png) | ![ablation](results/ablation.png) |
| Synthetic bona fide / print / replay samples (test split) | Colour-space ablation (gray vs HSV vs YCbCr vs HSV+YCbCr), linear SVM |
| ![scores](results/score_distributions.png) | ![roc](results/roc_det.png) |
| Test score distributions, HSV+YCbCr LBP + SVM, with the devel-EER threshold | ROC and DET curves on test for all feature sets |

![lbp](results/lbp_histograms.png)

*Mean uniform LBP(8,1) histograms of the test split in the Gray, HSV-S and YCbCr-Cr channels (log scale).*

## How to run

```bash
git clone https://github.com/aiman-alfahad/face-anti-spoofing.git
cd face-anti-spoofing
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt                     # numpy, scipy, matplotlib, Pillow

python -m unittest discover tests     # 24 unit tests, a few seconds
python run_demo.py                    # synthetic end-to-end run -> results/
python run_demo.py --quick            # small run (60 + 2x30 images per split)
python run_demo.py --severity 1.5     # harder synthetic attacks

python tools/export_web_model.py      # retrain/export the web-demo model into docs/index.html
node tools/check_web_features.js      # check the page's JavaScript features against Python
```

The demo page (`docs/index.html`) is a single static file. Open it locally in a browser or serve `docs/` with GitHub Pages (Settings → Pages → branch `main`, folder `/docs`).

Outputs in `results/`: `metrics.json` (config + every metric, both classifiers, all feature sets), `results_table.md`, and the five PNG figures above.

## Using a real dataset

The standard public PAD databases are distributed **only under licence or end-user agreements** (usually signed by an institution). This repository does not include or download them:

| Database | Attacks | How to obtain |
|---|---|---|
| Idiap **Replay-Attack** (Chingovska et al., 2012) | print, photo/video replay | EULA, request on Zenodo: https://zenodo.org/records/4593128 |
| **CASIA-FASD** (Zhang et al., 2012) | warped/cut print, video replay | request from the authors at CASIA (CBSR) |
| **NUAA** Photograph Imposter (Tan et al., 2010) | printed photos | distributed by the authors (NUAA) |
| **OULU-NPU** (Boulkenafet et al., 2017) | print, replay, 6 phones | licence agreement: https://sites.google.com/site/oulunpudatabase/ |
| **MSU-MFSD** (Wen et al., 2015) | print, replay | signed agreement: http://biometrics.cse.msu.edu/Publications/Databases/MSUMobileFaceSpoofing/index.htm |

Most of these are **videos**. Extract frames (e.g. every 5th–10th frame with `ffmpeg`), ideally cropped to the face with any face detector. Then place them like this, keeping each database's official subject-disjoint train/devel/test protocol:

```
data/replay-attack/
  train/real/*.png      train/attack/print/*.png   train/attack/replay/*.png
  devel/real/*.png      devel/attack/...
  test/real/*.png       test/attack/...
```

Sub-folders under `attack/` become attack types: APCER is reported for each one and ACER uses the worst. Images directly in `attack/` count as type `attack`. Then run:

```bash
python run_dataset.py --root data/replay-attack --features hsv+ycbcr
python run_dataset.py --root data/oulu-npu --features hsv+ycbcr+fft --classifier logreg --max-per-class 3000
```

If the folder is missing or incomplete, the script stops with a clear message showing the expected layout and where to request each database. Scores here are computed **per frame**. Video-level fusion (averaging frame scores per video, as in most papers) is not implemented yet.

## Project layout

```
face-anti-spoofing/
├── fas/
│   ├── __init__.py
│   ├── features.py    # colour spaces, LBP (uniform, multi-scale, grid), LPQ, FFT, extractor interface, CNN stub
│   ├── datasets.py    # folder loader for real databases + SYNTHETIC generator
│   ├── models.py      # numpy/scipy linear SVM and logistic regression
│   ├── metrics.py     # APCER / BPCER / ACER / HTER / EER / ROC / DET (ISO/IEC 30107-3)
│   ├── pipeline.py    # train -> devel (C + threshold) -> test protocol
│   └── plots.py       # figures
├── tests/test_fas.py  # unittest suite
├── run_demo.py        # synthetic end-to-end demo
├── run_dataset.py     # same pipeline on a real image-folder dataset
├── results/           # outputs of run_demo.py (committed)
├── docs/              # GitHub Pages site: index.html = self-contained interactive demo (no external assets)
├── tools/
│   ├── export_web_model.py    # trains the small web model (LBP R=1 HSV+YCbCr + FFT, linear SVM) and embeds it in docs/index.html
│   ├── check_web_features.js  # node check: JS features/scores == Python on reference images
│   ├── web_model.json         # exported weights, normalisation, threshold, test metrics
│   └── web_reference.json     # reference test images + Python features and scores
├── requirements.txt
├── LICENSE            # MIT
└── README.md
```

## Assumptions and limitations

* **Synthetic results are not a benchmark.** The generator encodes simple assumptions about print and replay artefacts. Real attacks (paper masks, high-quality screens, 3D masks, varied cameras and lighting) are far more diverse, and hand-crafted texture features are known to generalise poorly across databases.
* Images are resized to 64×64 and no face detection or alignment is included. Real data should be face-cropped beforehand.
* Linear classifiers only. The original colour-texture papers used SVMs with non-linear kernels.
* ACER is reported because the literature uses it widely, but ISO/IEC 30107-3 recommends reporting APCER and BPCER separately (both are in `metrics.json`). Overall APCER is the maximum over attack types.
* EER thresholds are taken at observed scores (no interpolation). With small test sets, metrics move in steps of 1/n.

## References

1. J. Määttä, A. Hadid, M. Pietikäinen, "Face spoofing detection from single images using micro-texture analysis," *IJCB 2011*.
2. Z. Boulkenafet, J. Komulainen, A. Hadid, "Face anti-spoofing based on color texture analysis," *IEEE ICIP 2015*.
3. Z. Boulkenafet, J. Komulainen, A. Hadid, "Face spoofing detection using colour texture analysis," *IEEE Trans. Information Forensics and Security*, 11(8), 2016.
4. ISO/IEC 30107-3:2017, *Information technology — Biometric presentation attack detection — Part 3: Testing and reporting*.
5. T. Ojala, M. Pietikäinen, T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE TPAMI*, 24(7), 2002.
6. V. Ojansivu, J. Heikkilä, "Blur insensitive texture classification using local phase quantization," *ICISP 2008*.
7. I. Chingovska, A. Anjos, S. Marcel, "On the effectiveness of local binary patterns in face anti-spoofing," *BIOSIG 2012* (Replay-Attack).
8. Z. Boulkenafet et al., "OULU-NPU: A mobile face presentation attack database with real-world variations," *IEEE FG 2017*.
9. D. Wen, H. Han, A. K. Jain, "Face spoof detection with image distortion analysis," *IEEE TIFS*, 10(4), 2015 (MSU-MFSD).
10. Z. Zhang et al., "A face antispoofing database with diverse attacks," *ICB 2012* (CASIA-FASD).
11. X. Tan, Y. Li, J. Liu, L. Jiang, "Face liveness detection from a single image with sparse low rank bilinear discriminative model," *ECCV 2010* (NUAA).

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 Aiman Mohammed Ali Al-Fahad.
