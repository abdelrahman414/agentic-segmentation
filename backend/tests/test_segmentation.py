import numpy as np
import pytest
from pydantic import ValidationError

from app import segmentation as seg


@pytest.fixture(scope="module")
def img():
    return seg.synthetic_nuclei(seed=1)


def params(**kw):
    return seg.DEFAULT_PARAMS.model_copy(update=kw)


@pytest.mark.parametrize("method", ["otsu", "local", "watershed"])
def test_every_method_finds_nuclei(img, method):
    labels = seg.segment(img, params(method=method))
    assert labels.shape == img.shape and labels.dtype == np.int32
    assert 15 <= labels.max() <= 60


def test_labels_are_sequential(img):
    labels = seg.segment(img, params(method="watershed"))
    assert set(np.unique(labels)) == set(range(labels.max() + 1))


def test_watershed_splits_touching_nuclei(img):
    otsu = seg.evaluate(seg.segment(img, params(method="otsu")))
    ws = seg.evaluate(seg.segment(img, params(method="watershed")))
    assert ws["object_count"] > otsu["object_count"]
    assert ws["suspected_merged"] <= otsu["suspected_merged"]


def test_min_size_removes_small_objects(img):
    labels = seg.segment(img, params(min_size=150))
    areas = np.bincount(labels.ravel())[1:]
    assert areas.min() >= 150


def test_empty_image_gives_no_objects():
    labels = seg.segment(np.zeros((64, 64), np.uint8), seg.DEFAULT_PARAMS)
    assert labels.max() == 0
    assert seg.evaluate(labels)["object_count"] == 0


def test_stats_keys(img):
    s = seg.image_stats(img)
    assert s["rough_object_count"] > 0 and 0 < s["foreground_fraction_otsu"] < 1


@pytest.mark.parametrize("bad", [{"sigma": -1}, {"block_size": 50}, {"min_distance": 0}, {"method": "magic"}])
def test_invalid_params_are_rejected(bad):
    with pytest.raises(ValidationError):
        seg.SegmentParams(**{**seg.DEFAULT_PARAMS.model_dump(), **bad})
