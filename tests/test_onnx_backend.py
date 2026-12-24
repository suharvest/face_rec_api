"""ONNX Runtime CPU backend, with the runtime stubbed out."""
from types import SimpleNamespace

import numpy as np
import pytest

from backends import create_backend, onnx
from backends.base import FaceBackendError
from face_pipeline import FacePipeline


class FakeOptions:
    def add_session_config_entry(self, *_):
        pass


class FakeSession:
    """Answers with the output shapes of the real files."""

    def __init__(self, path, options, providers):
        assert providers == ["CPUExecutionProvider"]
        self.role = path.rsplit("/", 1)[-1].split(".")[0]
        self.threads = options.intra_op_num_threads
        self.fed = None

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def get_outputs(self):
        n = 9 if self.role == "det" else 1
        return [SimpleNamespace(name=f"out{i}") for i in range(n)]

    def run(self, _, feeds):
        self.fed = feeds["input"]
        assert self.fed.dtype == np.float32
        if self.role == "emb":
            return [np.full((1, 512), 2.0, dtype=np.float32)]
        if self.role == "liv":
            return [np.array([[0.0, 2.0, 0.0]], dtype=np.float32)]
        rows = [2 * (640 // s) ** 2 for s in (8, 16, 32)]
        outs = [np.zeros((n, c), dtype=np.float32) for c in (1, 4, 10) for n in rows]
        # One face: stride 16, cell (20, 20), 64 px to each side of the anchor.
        outs[1][2 * (20 * 40 + 20)] = 0.9
        outs[4][2 * (20 * 40 + 20)] = 4.0
        return outs


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.setattr(onnx, "ort", SimpleNamespace(
        SessionOptions=FakeOptions, InferenceSession=FakeSession))
    for name in ("det", "emb", "liv"):
        (tmp_path / f"{name}.onnx").touch()
    b = create_backend("onnx")
    b.load(*(str(tmp_path / f"{n}.onnx") for n in ("det", "emb", "liv")))
    return b


def test_detection_embedding_and_liveness(backend):
    assert backend.backend_name == "onnx" and backend.liveness_loaded
    assert backend.detector_input_hw == (640, 640)
    assert backend.health_check()

    faces = FacePipeline(backend=backend).detect(np.zeros((640, 640, 3), np.uint8))
    assert [f["bbox"] for f in faces] == [{"x": 256, "y": 256, "w": 128, "h": 128}]

    assert backend.embed_raw(np.zeros((112, 112, 3), np.uint8)).tolist() == [2.0] * 512
    # Same normalisation as the Jetson backend: RGB order, (x - 127.5) / 127.5.
    chip = np.zeros((112, 112, 3), np.uint8)
    chip[..., 0] = 255                                      # blue
    backend.embed_raw(chip)
    assert backend._embedder._session.fed[0, :, 0, 0].tolist() == [-1.0, -1.0, 1.0]

    crop = np.zeros((80, 80, 3), np.uint8)
    crop[..., 0] = 200                                      # stays BGR, 0-255
    assert backend.liveness_raw(crop) == pytest.approx(np.exp(2) / (np.exp(2) + 2), abs=1e-6)
    assert backend._liveness._session.fed[0, :, 0, 0].tolist() == [200.0, 0.0, 0.0]


def test_threads_missing_file_and_runtime_errors(backend, tmp_path, monkeypatch):
    assert backend._detector._session.threads == 2
    with pytest.raises(FileNotFoundError):
        backend.load(str(tmp_path / "none.onnx"), "", None)

    def boom(*_):
        raise RuntimeError("bad input")
    monkeypatch.setattr(backend._embedder._session, "run", boom)
    with pytest.raises(FaceBackendError):
        backend.embed_raw(np.zeros((112, 112, 3), np.uint8))
    assert backend.health_check() is False
    backend.close()
    assert backend.liveness_loaded is False
