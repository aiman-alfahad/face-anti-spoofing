"""Texture features for face presentation-attack detection (PAD).

Everything here is implemented with numpy / scipy only:

* colour-space conversions (grayscale, HSV, YCbCr; ITU-R BT.601 / JPEG full range)
* circular Local Binary Patterns (LBP) with bilinear interpolation and the
  "uniform" mapping (59 bins for P=8), as used by Maatta et al. (2011)
* per-channel colour-texture LBP descriptors in the spirit of
  Boulkenafet, Komulainen & Hadid (2015/2016)
* spatial grid histograms
* optional Local Phase Quantisation (LPQ, Ojansivu & Heikkila 2008) and a
  frequency-domain descriptor (radial FFT energy bands, sensitive to moire /
  halftone patterns)

All extractors follow the small :class:`FeatureExtractor` interface so that a
learned (e.g. CNN) backbone can be plugged in later; see :class:`CNNExtractor`.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List, Sequence

import numpy as np
from scipy.signal import convolve2d

# ---------------------------------------------------------------------------
# Colour spaces
# ---------------------------------------------------------------------------


def _as_float_rgb(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim < 3 or img.shape[-1] != 3:
        raise ValueError(f"expected an HxWx3 RGB image, got shape {img.shape}")
    return img.astype(np.float64)


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma, same weights as PIL ``convert('L')``. Range [0, 255]."""
    rgb = _as_float_rgb(img)
    return rgb @ np.array([0.299, 0.587, 0.114])


def rgb_to_ycbcr(img: np.ndarray) -> np.ndarray:
    """Full-range (JPEG) YCbCr from RGB in [0, 255]; same convention as PIL."""
    rgb = _as_float_rgb(img)
    m = np.array([[0.299, 0.587, 0.114],
                  [-0.168736, -0.331264, 0.5],
                  [0.5, -0.418688, -0.081312]])
    out = rgb @ m.T
    out[..., 1:] += 128.0
    return out


def rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    """HSV with H, S, V in [0, 1] (same convention as matplotlib.colors.rgb_to_hsv).

    The input is RGB in [0, 255].
    """
    rgb = _as_float_rgb(img) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = rgb.max(axis=-1)
    minc = rgb.min(axis=-1)
    delta = maxc - minc
    v = maxc
    s = np.where(maxc > 0, delta / np.where(maxc > 0, maxc, 1.0), 0.0)
    safe = np.where(delta > 0, delta, 1.0)
    h = np.zeros_like(maxc)
    is_r = (maxc == r) & (delta > 0)
    is_g = (maxc == g) & (delta > 0) & ~is_r
    is_b = (delta > 0) & ~is_r & ~is_g
    h = np.where(is_r, ((g - b) / safe) % 6.0, h)
    h = np.where(is_g, (b - r) / safe + 2.0, h)
    h = np.where(is_b, (r - g) / safe + 4.0, h)
    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=-1)


COLOUR_SPACES = ("gray", "rgb", "hsv", "ycbcr")


def convert(img: np.ndarray, space: str) -> np.ndarray:
    """Return an HxWxC float array of ``img`` in colour space ``space``."""
    space = space.lower()
    if space == "gray":
        return rgb_to_gray(img)[..., None]
    if space == "rgb":
        return _as_float_rgb(img)
    if space == "hsv":
        return rgb_to_hsv(img)
    if space == "ycbcr":
        return rgb_to_ycbcr(img)
    raise ValueError(f"unknown colour space {space!r}; choose from {COLOUR_SPACES}")


# ---------------------------------------------------------------------------
# Local Binary Patterns
# ---------------------------------------------------------------------------


def lbp_codes(img: np.ndarray, P: int = 8, R: float = 1.0) -> np.ndarray:
    """Raw circular LBP codes of a 2-D image (or a stack ``(..., H, W)``).

    Neighbour ``p`` (p = 0..P-1) sits at angle ``2*pi*p/P`` measured
    counter-clockwise from the positive x axis (p=0 is the right-hand
    neighbour, p=P/4 the one above for P divisible by 4). Off-grid neighbours
    are bilinearly interpolated. Bit ``p`` is ``1`` when ``g_p >= g_c``.
    A border of ``ceil(R)`` pixels is dropped, so the output has shape
    ``(..., H - 2*ceil(R), W - 2*ceil(R))``.
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim < 2:
        raise ValueError("lbp_codes expects a 2-D image or a stack of 2-D images")
    H, W = img.shape[-2:]
    r = int(np.ceil(R))
    if H <= 2 * r or W <= 2 * r:
        raise ValueError(f"image {img.shape} too small for R={R}")
    centre = img[..., r:H - r, r:W - r]
    tol = 1e-9 * max(1.0, float(np.abs(img).max()))
    codes = np.zeros(centre.shape, dtype=np.int64)

    def shifted(oy: int, ox: int) -> np.ndarray:
        return img[..., r + oy:H - r + oy, r + ox:W - r + ox]

    for p in range(P):
        theta = 2.0 * np.pi * p / P
        dy = round(-R * np.sin(theta), 10)   # image rows grow downwards
        dx = round(R * np.cos(theta), 10)
        y0, x0 = int(np.floor(dy)), int(np.floor(dx))
        fy, fx = dy - y0, dx - x0
        nb = np.zeros_like(centre)
        for oy, wy in ((y0, 1.0 - fy), (y0 + 1, fy)):
            for ox, wx in ((x0, 1.0 - fx), (x0 + 1, fx)):
                w = wy * wx
                if w > 1e-12:
                    nb = nb + w * shifted(oy, ox)
        codes |= ((nb - centre) >= -tol).astype(np.int64) << p
    return codes


def _transitions(code: int, P: int) -> int:
    bits = [(code >> i) & 1 for i in range(P)]
    return sum(bits[i] != bits[(i + 1) % P] for i in range(P))


@lru_cache(maxsize=None)
def uniform_lut(P: int = 8) -> np.ndarray:
    """Look-up table mapping raw codes to uniform-LBP labels.

    Uniform patterns (at most 2 circular 0/1 transitions) get their own label
    0..P*(P-1)+1, every non-uniform pattern shares the last label. For P=8 this
    gives 58 uniform labels + 1 = 59 bins.
    """
    lut = np.empty(2 ** P, dtype=np.int64)
    nxt = 0
    non_uniform = P * (P - 1) + 2
    for code in range(2 ** P):
        if _transitions(code, P) <= 2:
            lut[code] = nxt
            nxt += 1
        else:
            lut[code] = non_uniform
    assert nxt == non_uniform
    lut.setflags(write=False)
    return lut


def n_uniform_bins(P: int = 8) -> int:
    return P * (P - 1) + 3


def lbp_uniform(img: np.ndarray, P: int = 8, R: float = 1.0) -> np.ndarray:
    """Uniform LBP label map (values in ``0 .. P*(P-1)+2``); accepts stacks too."""
    return uniform_lut(P)[lbp_codes(img, P, R)]


def grid_histograms(labels: np.ndarray, n_bins: int, grid: int = 1) -> np.ndarray:
    """Concatenate L1-normalised histograms over a ``grid x grid`` partition.

    ``labels`` is ``(H, W)`` -> returns ``(grid*grid*n_bins,)``, or a stack
    ``(N, H, W)`` -> returns ``(N, grid*grid*n_bins)``.
    """
    single = labels.ndim == 2
    lab = labels[None] if single else labels
    N = lab.shape[0]
    feats = []
    for rows in np.array_split(np.arange(lab.shape[1]), grid):
        for cols in np.array_split(np.arange(lab.shape[2]), grid):
            cell = lab[:, rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].reshape(N, -1)
            off = cell + n_bins * np.arange(N)[:, None]
            h = np.bincount(off.ravel(), minlength=N * n_bins).reshape(N, n_bins)
            feats.append(h / max(cell.shape[1], 1))
    out = np.concatenate(feats, axis=1).astype(np.float64)
    return out[0] if single else out


def lbp_histogram(img: np.ndarray, P: int = 8, R: float = 1.0, grid: int = 1) -> np.ndarray:
    return grid_histograms(lbp_uniform(img, P, R), n_uniform_bins(P), grid)


# ---------------------------------------------------------------------------
# Local Phase Quantisation and frequency-domain features (optional)
# ---------------------------------------------------------------------------


def lpq_codes(img: np.ndarray, win: int = 7) -> np.ndarray:
    """Basic LPQ codes (no decorrelation step), values 0..255."""
    img = np.asarray(img, dtype=np.float64)
    a = 1.0 / win
    x = np.arange(win) - (win - 1) / 2.0
    w0 = np.ones_like(x)
    w1 = np.exp(-2j * np.pi * a * x)
    w2 = np.conj(w1)

    def sep(col, row):
        tmp = convolve2d(img, col[:, None], mode="valid")
        return convolve2d(tmp, row[None, :], mode="valid")

    resp = [sep(w0, w1), sep(w1, w0), sep(w1, w1), sep(w1, w2)]
    parts = []
    for f in resp:
        parts += [f.real, f.imag]
    codes = np.zeros(parts[0].shape, dtype=np.int64)
    for i, part in enumerate(parts):
        codes |= (part > 0).astype(np.int64) << i
    return codes


def fft_band_energy(img: np.ndarray, n_bands: int = 8) -> np.ndarray:
    """Log relative spectral energy in ``n_bands`` radial bands + a peakiness score.

    Recaptured faces (halftone print, screen pixel grids / moire) tend to add
    narrow high-frequency peaks; bona fide skin is smoother.
    """
    g = np.asarray(img, dtype=np.float64)
    g = g - g.mean()
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    yy, xx = np.mgrid[0:h, 0:w]
    rad = np.hypot((yy - h // 2) / (h / 2), (xx - w // 2) / (w / 2))
    total = spec[rad <= 1.0].sum() + 1e-12
    edges = np.linspace(0.05, 1.0, n_bands + 1)
    bands = [spec[(rad >= lo) & (rad < hi)].sum() / total for lo, hi in zip(edges[:-1], edges[1:])]
    high = spec[(rad >= 0.4) & (rad <= 1.0)]
    peak = np.log((high.max() + 1e-12) / (np.median(high) + 1e-12))
    return np.concatenate([np.log(np.asarray(bands) + 1e-12), [peak]])


# ---------------------------------------------------------------------------
# Extractor interface
# ---------------------------------------------------------------------------


class FeatureExtractor:
    """Minimal interface: ``fit`` (optional) then ``transform`` images -> matrix.

    ``images`` is a sequence of HxWx3 uint8 RGB arrays (all the same size is
    not required). ``transform`` returns an ``(n_images, n_features)`` float
    array. Stateless extractors simply ignore ``fit``.
    """

    name = "base"

    def fit(self, images: Sequence[np.ndarray]) -> "FeatureExtractor":
        return self

    def extract(self, image: np.ndarray) -> np.ndarray:  # one image
        raise NotImplementedError

    def transform(self, images: Sequence[np.ndarray]) -> np.ndarray:
        return np.stack([self.extract(im) for im in images])

    def fit_transform(self, images: Sequence[np.ndarray]) -> np.ndarray:
        return self.fit(images).transform(images)


class ColourLBPExtractor(FeatureExtractor):
    """Uniform LBP histograms computed per channel of one or more colour spaces.

    ``ColourLBPExtractor(("gray",))`` is the classic grey-scale LBP baseline;
    ``ColourLBPExtractor(("hsv", "ycbcr"))`` is the colour-texture descriptor
    (each channel described separately, histograms concatenated).
    """

    def __init__(self, colour_spaces: Iterable[str] = ("hsv", "ycbcr"),
                 radii: Iterable[float] = (1, 2), P: int = 8, grid: int = 1):
        self.colour_spaces = tuple(colour_spaces)
        self.radii = tuple(radii)
        self.P = P
        self.grid = grid
        self.name = "lbp-" + "+".join(self.colour_spaces)

    def extract(self, image: np.ndarray) -> np.ndarray:
        feats: List[np.ndarray] = []
        for space in self.colour_spaces:
            chans = convert(image, space)
            for c in range(chans.shape[2]):
                for R in self.radii:
                    feats.append(lbp_histogram(chans[..., c], self.P, R, self.grid))
        return np.concatenate(feats)

    def transform(self, images: Sequence[np.ndarray], batch: int = 256) -> np.ndarray:
        """Vectorised over images of equal size (falls back to a loop otherwise)."""
        if len({np.shape(im) for im in images}) != 1:
            return super().transform(images)
        out = []
        for i in range(0, len(images), batch):
            stack = np.stack(images[i:i + batch])
            feats = []
            for space in self.colour_spaces:
                chans = convert(stack, space)
                for c in range(chans.shape[-1]):
                    for R in self.radii:
                        lab = lbp_uniform(chans[..., c], self.P, R)
                        feats.append(grid_histograms(lab, n_uniform_bins(self.P), self.grid))
            out.append(np.concatenate(feats, axis=1))
        return np.concatenate(out, axis=0)


class LPQExtractor(FeatureExtractor):
    def __init__(self, colour_spaces: Iterable[str] = ("gray",), win: int = 7):
        self.colour_spaces = tuple(colour_spaces)
        self.win = win
        self.name = "lpq-" + "+".join(self.colour_spaces)

    def extract(self, image: np.ndarray) -> np.ndarray:
        feats = []
        for space in self.colour_spaces:
            chans = convert(image, space)
            for c in range(chans.shape[2]):
                codes = lpq_codes(chans[..., c], self.win)
                feats.append(np.bincount(codes.ravel(), minlength=256) / codes.size)
        return np.concatenate(feats)


class FFTExtractor(FeatureExtractor):
    name = "fft"

    def __init__(self, n_bands: int = 8):
        self.n_bands = n_bands

    def extract(self, image: np.ndarray) -> np.ndarray:
        return fft_band_energy(rgb_to_gray(image), self.n_bands)


class ConcatExtractor(FeatureExtractor):
    """Concatenate the outputs of several extractors."""

    def __init__(self, extractors: Sequence[FeatureExtractor]):
        self.extractors = list(extractors)
        self.name = "+".join(e.name for e in self.extractors)

    def fit(self, images):
        for e in self.extractors:
            e.fit(images)
        return self

    def extract(self, image):
        return np.concatenate([e.extract(image) for e in self.extractors])


class CNNExtractor(FeatureExtractor):
    """Placeholder for a learned backbone (NOT implemented, no results reported).

    To plug in a CNN later (e.g. a small PyTorch/TensorFlow model trained or
    fine-tuned for PAD):

    1. load the model in ``__init__`` (weights path, device, input size);
    2. in ``extract`` (or a batched ``transform``) resize/normalise the RGB
       face crop and return the penultimate-layer embedding as a 1-D numpy
       array (or the bona fide probability as a 1-element array);
    3. pass the extractor to :func:`fas.pipeline.run_experiment` exactly like
       the LBP extractors; metrics and plots then work unchanged.
    """

    name = "cnn"

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "CNNExtractor is an interface stub. Implement a backbone as described in "
            "its docstring; this repository reports no CNN results.")


def build_extractor(spec: str, radii=(1, 2), grid: int = 1) -> FeatureExtractor:
    """Build an extractor from a short spec such as ``"hsv+ycbcr"``, ``"gray"``,
    ``"hsv+ycbcr+fft"`` or ``"lpq-gray"``."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    spaces = [p for p in parts if p in COLOUR_SPACES]
    others = [p for p in parts if p not in COLOUR_SPACES]
    exts: List[FeatureExtractor] = []
    if spaces:
        exts.append(ColourLBPExtractor(spaces, radii=radii, grid=grid))
    for p in others:
        if p == "fft":
            exts.append(FFTExtractor())
        elif p.startswith("lpq"):
            sp = p.split("-", 1)[1] if "-" in p else "gray"
            exts.append(LPQExtractor((sp,)))
        else:
            raise ValueError(f"unknown feature component {p!r} in {spec!r}")
    if not exts:
        raise ValueError(f"empty feature spec {spec!r}")
    return exts[0] if len(exts) == 1 else ConcatExtractor(exts)
