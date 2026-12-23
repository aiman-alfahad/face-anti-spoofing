"""Datasets: a folder loader for real PAD databases and a SYNTHETIC demo generator.

Real databases (Replay-Attack, CASIA-FASD, NUAA, OULU-NPU, MSU-MFSD) are
distributed under licence agreements and are NOT included or downloaded.
:func:`load_folder_dataset` reads them once you have obtained them and
extracted (ideally face-cropped) frames into::

    <root>/<split>/real/*.png|jpg
    <root>/<split>/attack/*.png|jpg                 (attack type "attack")
    <root>/<split>/attack/<attack_type>/*.png|jpg   (e.g. print/, replay/)

with ``<split>`` in ``train``, ``devel`` and ``test``.

The synthetic generator (:class:`SyntheticFASGenerator`) creates procedurally
rendered, face-like images and simulated "print" and "replay" recaptures.
It exists ONLY so the pipeline can be run and tested end-to-end without a
licensed database. Results on it say nothing about real-world performance.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
SPLITS = ("train", "devel", "test")
BONA_FIDE = "bona_fide"


@dataclass
class Split:
    """One data split. ``labels``: 1 = bona fide, 0 = attack."""

    images: List[np.ndarray]
    labels: np.ndarray
    attack_types: List[str]          # "bona_fide" for real samples
    paths: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.images)

    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for t in self.attack_types:
            out[t] = out.get(t, 0) + 1
        return out


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------

DATASET_INFO = {
    "replay-attack": "Idiap Replay-Attack (Chingovska et al. 2012) - EULA, request via https://zenodo.org/records/4593128",
    "casia-fasd": "CASIA-FASD (Zhang et al. 2012) - request from the authors at CASIA (CBSR); licence agreement",
    "nuaa": "NUAA Photograph Imposter Database (Tan et al. 2010) - distributed by the authors",
    "oulu-npu": "OULU-NPU (Boulkenafet et al. 2017) - licence agreement, see https://sites.google.com/site/oulunpudatabase/",
    "msu-mfsd": "MSU-MFSD (Wen et al. 2015) - signed agreement, see http://biometrics.cse.msu.edu/Publications/Databases/MSUMobileFaceSpoofing/index.htm",
}

LAYOUT_HELP = """Expected layout (frames/images, ideally face crops):
  <root>/train/real/*.png         <root>/train/attack[/<type>]/*.png
  <root>/devel/real/*.png         <root>/devel/attack[/<type>]/*.png
  <root>/test/real/*.png          <root>/test/attack[/<type>]/*.png
Public databases must be requested from their owners (see README, 'Using a real dataset')."""


def load_image(path: str, size: Optional[int] = 64) -> np.ndarray:
    """Read an image as an HxWx3 uint8 RGB array, optionally resized to size x size."""
    from PIL import Image  # Pillow is listed in requirements.txt

    with Image.open(path) as im:
        im = im.convert("RGB")
        if size:
            im = im.resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8).copy()


def _list_images(folder: str) -> List[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(IMAGE_EXTS))


def load_split(root: str, split: str, size: Optional[int] = 64,
               max_per_class: Optional[int] = None, seed: int = 0) -> Split:
    base = os.path.join(root, split)
    real_dir, attack_dir = os.path.join(base, "real"), os.path.join(base, "attack")
    for d in (real_dir, attack_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"missing folder: {d}\n{LAYOUT_HELP}")
    entries = [(p, 1, BONA_FIDE) for p in _list_images(real_dir)]
    attacks = [(p, 0, "attack") for p in _list_images(attack_dir)]
    for sub in sorted(os.listdir(attack_dir)):
        sd = os.path.join(attack_dir, sub)
        if os.path.isdir(sd):
            attacks += [(p, 0, sub) for p in _list_images(sd)]
    if max_per_class:
        rng = np.random.default_rng(seed)
        def sub_sample(lst):
            if len(lst) <= max_per_class:
                return lst
            idx = np.sort(rng.choice(len(lst), max_per_class, replace=False))
            return [lst[i] for i in idx]
        entries, attacks = sub_sample(entries), sub_sample(attacks)
    entries += attacks
    n_real = sum(e[1] for e in entries)
    if n_real == 0 or n_real == len(entries):
        raise FileNotFoundError(
            f"split '{split}' in {root} needs both real and attack images "
            f"(found {n_real} real, {len(entries) - n_real} attack).\n{LAYOUT_HELP}")
    images = [load_image(p, size) for p, _, _ in entries]
    return Split(images, np.array([e[1] for e in entries]), [e[2] for e in entries],
                 [e[0] for e in entries])


def load_folder_dataset(root: str, size: Optional[int] = 64,
                        max_per_class: Optional[int] = None) -> Dict[str, Split]:
    if not os.path.isdir(root):
        raise FileNotFoundError(f"dataset root not found: {root}\n{LAYOUT_HELP}")
    return {s: load_split(root, s, size, max_per_class, seed=i) for i, s in enumerate(SPLITS)}


# ---------------------------------------------------------------------------
# SYNTHETIC demo data
# ---------------------------------------------------------------------------


def _hsv_to_rgb(h: float, s: float, v: float) -> np.ndarray:
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return np.array([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i])


def _norm_noise(rng, shape, sigma):
    n = gaussian_filter(rng.standard_normal(shape), sigma) if sigma > 0 else rng.standard_normal(shape)
    return n / (n.std() + 1e-12)


class SyntheticFASGenerator:
    """Procedural SYNTHETIC bona fide / print / replay images (demo only).

    * bona fide: a shaded ellipsoidal "face" with skin-tone colour, eyes,
      brows and mouth, multi-scale skin texture, on a random background,
      followed by a random camera model (white balance, defocus, sensor
      noise, JPEG compression).
    * print attack: the scene is first "printed" - reduced colour gamut /
      contrast, paper tint, rotated halftone dot screen, ink blur - then
      captured by the same random camera model.
    * replay attack: the scene is shown on a "screen" - gamma and colour
      shift, rotated sub-pixel grid and low-frequency moire bands, specular
      glare - then captured by the same camera model.

    Attack severity is drawn per image as ``severity * U(0.1, 1)`` (default
    ``severity=2.0``), so many attacks carry only mild artefacts, and the
    camera model adds blur/noise/JPEG to every class, so the classes
    overlap; the task is deliberately not trivially separable.
    """

    ATTACK_TYPES = ("print", "replay")

    def __init__(self, size: int = 64, severity: float = 2.0):
        self.size = size
        self.severity = severity

    # -- scene ---------------------------------------------------------------
    def scene(self, rng: np.random.Generator) -> np.ndarray:
        n = self.size
        yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
        # background: colour + linear gradient + blobs
        bg_col = rng.uniform(30, 220, 3)
        ang = rng.uniform(0, 2 * np.pi)
        grad = (np.cos(ang) * xx + np.sin(ang) * yy)[..., None] * rng.uniform(-50, 50, 3)
        bg = bg_col + grad + _norm_noise(rng, (n, n), n / 8)[..., None] * rng.uniform(0, 15)
        # face geometry
        cx, cy = rng.normal(0, 0.07, 2)
        ax = rng.uniform(0.55, 0.75)
        ay = ax * rng.uniform(1.15, 1.4)
        u, v = (xx - cx) / ax, (yy - cy) / ay
        d = u ** 2 + v ** 2
        mask = 1.0 / (1.0 + np.exp(-(1.0 - d) / 0.04))
        nz = np.sqrt(np.clip(1.0 - d, 0, 1))
        light = rng.normal(0, 0.5, 3)
        light[2] = abs(light[2]) + 1.0
        light /= np.linalg.norm(light)
        shade = rng.uniform(0.25, 0.45) + rng.uniform(0.5, 0.8) * np.clip(
            -u * light[0] - v * light[1] + nz * light[2], 0, None)
        skin = _hsv_to_rgb(rng.uniform(0.02, 0.10), rng.uniform(0.25, 0.6),
                           rng.uniform(0.45, 0.95)) * 255.0
        # facial features (multiplicative darkening)
        feat = np.ones((n, n))
        eye_y, eye_dx = -0.2 + rng.normal(0, 0.03), 0.33 + rng.normal(0, 0.03)
        for sx in (-1, 1):
            ex = sx * eye_dx
            e = ((u - ex) / 0.16) ** 2 + ((v - eye_y) / 0.07) ** 2
            feat *= 1 - 0.65 * np.exp(-e * 2)
            b = ((u - ex) / 0.22) ** 2 + ((v - eye_y + 0.15) / 0.035) ** 2
            feat *= 1 - 0.35 * np.exp(-b * 2)
        m = (u / 0.28) ** 2 + ((v - 0.45 - rng.normal(0, 0.03)) / 0.06) ** 2
        feat *= 1 - 0.4 * np.exp(-m * 2)
        nose = (u / 0.06) ** 2 + ((v - 0.12) / 0.18) ** 2
        feat *= 1 - 0.12 * np.exp(-nose * 2)
        # skin texture: fine pores + blotches
        tex = (_norm_noise(rng, (n, n), 0.7) * rng.uniform(1.5, 7)
               + _norm_noise(rng, (n, n), 3.0) * rng.uniform(1.5, 7))
        face = skin * (shade * feat)[..., None] + tex[..., None]
        img = mask[..., None] * face + (1 - mask[..., None]) * bg
        return np.clip(img, 0, 255)

    # -- acquisition (shared by every class) --------------------------------
    def capture(self, rng: np.random.Generator, img: np.ndarray) -> np.ndarray:
        img = img * rng.normal(1.0, 0.05, 3)                          # white balance
        img = img * rng.uniform(0.8, 1.15) + rng.uniform(-15, 15)     # exposure
        sig = rng.uniform(0.0, 1.1)                                   # defocus
        if sig > 0.05:
            img = gaussian_filter(img, (sig, sig, 0))
        img = img + rng.standard_normal(img.shape) * rng.uniform(1.0, 5.0)  # sensor noise
        img = np.clip(img, 0, 255).astype(np.uint8)
        return self._jpeg(img, int(rng.integers(55, 96)))

    @staticmethod
    def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
        try:
            from PIL import Image
        except ImportError:  # pragma: no cover - Pillow is in requirements
            return img
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

    def _severity(self, rng) -> float:
        # uniform in [0.1, 1] * severity: mild artefacts make many attacks hard
        return float(self.severity * (0.1 + 0.9 * rng.uniform(0, 1)))

    # -- attacks -------------------------------------------------------------
    def print_artifacts(self, rng, img: np.ndarray, s: float) -> np.ndarray:
        n = self.size
        gray = img.mean(axis=2, keepdims=True)
        img = gray + (img - gray) * (1 - np.clip(0.5 * s, 0, 0.9))     # gamut / saturation
        mu = img.mean()
        img = mu + (img - mu) * (1 - np.clip(0.3 * s, 0, 0.8))         # contrast
        img = img + s * rng.uniform(0, 12) * np.array([1.0, 0.8, 0.4])  # paper tint
        yy, xx = np.mgrid[0:n, 0:n].astype(float)
        ang = rng.uniform(0, np.pi / 2)
        per = rng.uniform(2.2, 4.0)
        a = np.cos(ang) * xx + np.sin(ang) * yy
        b = -np.sin(ang) * xx + np.cos(ang) * yy
        dots = 0.5 * (np.cos(2 * np.pi * a / per) + np.cos(2 * np.pi * b / per))
        img = img * (1 + 0.25 * s * dots[..., None])                   # halftone screen
        sig = 0.2 + 0.8 * s * rng.uniform(0.3, 1.0)                    # ink spread
        return np.clip(gaussian_filter(img, (sig, sig, 0)), 0, 255)

    def replay_artifacts(self, rng, img: np.ndarray, s: float) -> np.ndarray:
        n = self.size
        x = np.clip(img / 255.0, 0, 1)
        gamma = max(0.4, 1 + rng.choice([-1, 1]) * 0.35 * s)
        x = x ** gamma                                                  # display gamma
        x = x * (1 + s * np.array([-0.06, 0.0, 0.1]) * rng.uniform(0.5, 1.5))  # cool cast
        yy, xx = np.mgrid[0:n, 0:n].astype(float)
        ang = rng.uniform(-0.3, 0.3)
        a = np.cos(ang) * xx + np.sin(ang) * yy
        b = -np.sin(ang) * xx + np.cos(ang) * yy
        pix = rng.uniform(1.9, 2.6)                                     # sub-pixel grid
        grid = 0.5 * (np.cos(2 * np.pi * a / pix) + np.cos(2 * np.pi * b / pix))
        ang2 = rng.uniform(0, np.pi)
        band = np.cos(2 * np.pi * (np.cos(ang2) * xx + np.sin(ang2) * yy) / rng.uniform(6, 20)
                      + rng.uniform(0, 2 * np.pi))                     # moire bands
        x = x * (1 + 0.2 * s * grid[..., None] + 0.1 * s * band[..., None])
        gy, gx = rng.uniform(0, n, 2)
        gs = rng.uniform(0.15, 0.4) * n
        glare = np.exp(-((yy - gy) ** 2 + (xx - gx) ** 2) / (2 * gs ** 2))
        x = x + s * rng.uniform(0.1, 0.35) * glare[..., None]           # specular glare
        return np.clip(x * 255.0, 0, 255)

    # -- sampling ------------------------------------------------------------
    def sample(self, rng: np.random.Generator, kind: str) -> np.ndarray:
        img = self.scene(rng)
        if kind == "print":
            img = self.print_artifacts(rng, img, self._severity(rng))
        elif kind == "replay":
            img = self.replay_artifacts(rng, img, self._severity(rng))
        elif kind != BONA_FIDE:
            raise ValueError(kind)
        return self.capture(rng, img)

    def make_split(self, n_bona_fide: int, n_per_attack: int, seed: int) -> Split:
        rng = np.random.default_rng(seed)
        kinds = [BONA_FIDE] * n_bona_fide
        for t in self.ATTACK_TYPES:
            kinds += [t] * n_per_attack
        images = [self.sample(rng, k) for k in kinds]
        labels = np.array([1 if k == BONA_FIDE else 0 for k in kinds])
        return Split(images, labels, kinds)


def make_synthetic_dataset(n_bona_fide: int = 300, n_per_attack: int = 150, size: int = 64,
                           seed: int = 2020, severity: float = 2.0) -> Dict[str, Split]:
    """SYNTHETIC train/devel/test splits with disjoint, fixed seeds."""
    gen = SyntheticFASGenerator(size=size, severity=severity)
    return {s: gen.make_split(n_bona_fide, n_per_attack, seed * 10 + i)
            for i, s in enumerate(SPLITS)}
