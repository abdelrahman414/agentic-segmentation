"""Classical nucleus segmentation for fluorescence microscopy images.

Pure functions (numpy in, numpy out) so they are easy to test and easy to call
both from the REST API (user-chosen parameters) and from the agent's tools.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator
from scipy import ndimage as ndi
from skimage import feature, filters, measure, morphology, segmentation

Method = Literal["otsu", "local", "watershed"]


class SegmentParams(BaseModel):
    """Parameters of one segmentation run. Shared by the API, the agent tools and the UI."""

    model_config = ConfigDict(extra="forbid")

    method: Method
    sigma: float          # Gaussian smoothing before thresholding (px)
    min_size: int         # objects smaller than this (px) are removed
    block_size: int       # window for the "local" threshold (odd, px)
    min_distance: int     # minimum distance between nucleus centres for "watershed" (px)

    @field_validator("sigma")
    @classmethod
    def _sigma(cls, v: float) -> float:
        if not 0 <= v <= 10:
            raise ValueError("sigma must be between 0 and 10")
        return v

    @field_validator("min_size")
    @classmethod
    def _min_size(cls, v: int) -> int:
        if not 0 <= v <= 5000:
            raise ValueError("min_size must be between 0 and 5000")
        return v

    @field_validator("block_size")
    @classmethod
    def _block(cls, v: int) -> int:
        if not 3 <= v <= 301 or v % 2 == 0:
            raise ValueError("block_size must be odd and between 3 and 301")
        return v

    @field_validator("min_distance")
    @classmethod
    def _dist(cls, v: int) -> int:
        if not 1 <= v <= 100:
            raise ValueError("min_distance must be between 1 and 100")
        return v


DEFAULT_PARAMS = SegmentParams(method="otsu", sigma=1.0, min_size=30, block_size=51, min_distance=7)


def _drop_small(x: np.ndarray, min_size: int) -> np.ndarray:
    """Remove objects with fewer than `min_size` pixels."""
    return morphology.remove_small_objects(x, max_size=max(min_size - 1, 0))


def to_float_gray(img: np.ndarray) -> np.ndarray:
    """Any 2D/3D image -> float32 grayscale in [0, 1]."""
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def image_stats(img: np.ndarray) -> dict:
    """Numbers an agent (or a person) needs before choosing parameters."""
    g = to_float_gray(img)
    smooth = filters.gaussian(g, sigma=1)
    t = filters.threshold_otsu(smooth)
    fg = smooth > t
    lab = measure.label(_drop_small(fg, 10))
    areas = np.array([r.area for r in measure.regionprops(lab)]) if lab.max() else np.array([0])
    # background unevenness: how much the dark pixels vary across the image (shading)
    bg = ndi.median_filter(g, size=31)
    return {
        "height": int(g.shape[0]),
        "width": int(g.shape[1]),
        "mean_intensity": round(float(g.mean()), 3),
        "contrast_std": round(float(g.std()), 3),
        "noise_estimate": round(float(np.std(g - filters.gaussian(g, sigma=1))), 4),
        "background_unevenness": round(float(np.percentile(bg, 95) - np.percentile(bg, 5)), 3),
        "foreground_fraction_otsu": round(float(fg.mean()), 3),
        "rough_object_count": int(lab.max()),
        "rough_median_object_area_px": int(np.median(areas)),
    }


def segment(img: np.ndarray, p: SegmentParams) -> np.ndarray:
    """Return an int32 label image: 0 = background, 1..N = nuclei."""
    g = to_float_gray(img)
    if p.sigma > 0:
        g = filters.gaussian(g, sigma=p.sigma)

    if p.method == "local":
        fg = g > filters.threshold_local(g, block_size=p.block_size, offset=-0.01)
        fg &= g > filters.threshold_otsu(g) * 0.5   # ignore flat background
    else:
        fg = g > filters.threshold_otsu(g)

    fg = _drop_small(fg, p.min_size)
    fg = ndi.binary_fill_holes(fg)

    if p.method == "watershed":
        dist = ndi.distance_transform_edt(fg)
        peaks = feature.peak_local_max(dist, min_distance=p.min_distance, labels=measure.label(fg))
        markers = np.zeros(dist.shape, dtype=np.int32)
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
        labels = segmentation.watershed(-dist, markers, mask=fg)
    else:
        labels = measure.label(fg)

    labels = _drop_small(labels, p.min_size)
    labels, _, _ = segmentation.relabel_sequential(labels)
    return labels.astype(np.int32)


def evaluate(labels: np.ndarray) -> dict:
    """Quality indicators that need no ground truth."""
    props = measure.regionprops(labels)
    if not props:
        return {"object_count": 0, "median_area_px": 0, "area_cv": 0.0,
                "mean_solidity": 0.0, "touching_border": 0, "suspected_merged": 0}
    areas = np.array([r.area for r in props], dtype=float)
    med = float(np.median(areas))
    h, w = labels.shape
    border = sum(1 for r in props if r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] == h or r.bbox[3] == w)
    return {
        "object_count": len(props),
        "median_area_px": int(med),
        "area_cv": round(float(areas.std() / areas.mean()), 3),       # spread of sizes
        "mean_solidity": round(float(np.mean([r.solidity for r in props])), 3),  # <0.9 = odd shapes
        "touching_border": int(border),
        "suspected_merged": int(sum(1 for r in props if r.area > 1.8 * med and r.solidity < 0.9)),
    }


def synthetic_nuclei(n: int = 40, size: int = 256, seed: int = 0) -> np.ndarray:
    """A fake fluorescence image: bright round nuclei, some touching, uneven light, noise.

    Used as a demo/sample image and in tests, so nothing has to be downloaded.
    Returns uint8.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), np.float32)
    for _ in range(n):
        cy, cx = rng.uniform(10, size - 10, 2)
        ry, rx = rng.uniform(5, 9, 2)
        angle = rng.uniform(0, np.pi)
        y, x = yy - cy, xx - cx
        u = (x * np.cos(angle) + y * np.sin(angle)) / rx
        v = (-x * np.sin(angle) + y * np.cos(angle)) / ry
        img = np.maximum(img, rng.uniform(0.5, 1.0) * (u**2 + v**2 <= 1))
    img = filters.gaussian(img, sigma=1.2)
    img += 0.25 * (xx / size)                      # uneven illumination
    img += rng.normal(0, 0.04, img.shape)           # camera noise
    return (to_float_gray(img) * 255).astype(np.uint8)
