"""RKNN liveness and model_tag handling, with the NPU runner stubbed out."""
import threading

import numpy as np
import pytest

import config
from backends import rknn
from backends.base import FaceBackendError


class FakeRunner:
    def __init__(self, logits):
        self.logits = logits
        self.fed = None

    def infer(self, x, data_format):
        self.fed = x
        assert data_format == "nhwc"
        return [np.asarray(self.logits, dtype=np.float32)]


def make_backend(runner):
    b = object.__new__(rknn.RKNNBackend)
    b._closed = True
    b._liveness = runner
    b._liv_lock = threading.Lock()
    return b


def test_liveness_returns_softmax_of_real_class_on_bgr_uint8_crop():
    runner = FakeRunner([[0.0, 2.0, 0.0]])
    crop = np.zeros((100, 60, 3), dtype=np.uint8)
    crop[..., 0] = 200  # blue channel must stay first
    score = make_backend(runner).liveness_raw(crop)
    assert score == pytest.approx(np.exp(2) / (np.exp(2) + 2), abs=1e-6)
    assert runner.fed.shape == (1, 80, 80, 3) and runner.fed.dtype == np.uint8
    assert runner.fed[0, 0, 0].tolist() == [200, 0, 0]


def test_liveness_without_model_or_with_bad_output_raises():
    crop = np.zeros((80, 80, 3), dtype=np.uint8)
    assert make_backend(None).liveness_loaded is False
    with pytest.raises(FaceBackendError):
        make_backend(None).liveness_raw(crop)
    with pytest.raises(FaceBackendError):
        make_backend(FakeRunner([[1.0]])).liveness_raw(crop)


def test_model_tag_override(monkeypatch):
    b = make_backend(None)
    monkeypatch.setattr(config, "MODEL_TAG", "custom:tag")
    assert b.model_tag == "custom:tag"
    monkeypatch.setattr(config, "MODEL_TAG", "")
    assert b.model_tag == rknn.RKNNBackend.MODEL_TAG
