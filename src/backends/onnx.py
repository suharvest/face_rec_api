"""
ONNX Runtime CPU backend for ordinary servers (x86-64 and ARM64).

It runs the same ONNX files the TensorRT engines are built from, with the same
input layout, so preprocessing and output decoding are inherited from
:class:`TensorRTBackend`; only model loading and execution differ.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

import liveness as liveness_util
from .base import FaceBackendError
from .tensorrt import TensorRTBackend

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort

    _ORT_IMPORT_ERROR: Optional[BaseException] = None
except Exception as _e:  # pragma: no cover - import gating only
    ort = None  # type: ignore
    _ORT_IMPORT_ERROR = _e


class _OnnxModel:
    """One ONNX Runtime session, with the interface of ``_TRTEngine``."""

    def __init__(self, name: str, path: str, input_hw: Tuple[int, int]) -> None:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} ONNX model not found: {path}")
        options = ort.SessionOptions()
        # 0 lets ONNX Runtime use every physical core.
        options.intra_op_num_threads = int(os.environ.get("ONNX_THREADS", "2"))
        # Idle threads of one model would spin and take cores from the next one:
        # with spinning, more threads made /infer slower on a 4-core CPU.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            path, options, providers=["CPUExecutionProvider"])
        self.input_name = self._session.get_inputs()[0].name
        self.output_names: List[str] = [
            o.name for o in self._session.get_outputs()]
        # The files declare dynamic sizes, so take shapes from a real run.
        shape = (1, 3, *input_hw)
        outputs = self.infer(np.zeros(shape, dtype=np.float32))
        self.tensors = {self.input_name: {"shape": shape}}
        self.tensors.update(
            {k: {"shape": v.shape} for k, v in outputs.items()})
        logger.info("ONNX %s model loaded: %s", name, path)

    def infer(self, input_data: np.ndarray) -> Dict[str, np.ndarray]:
        try:
            outputs = self._session.run(None, {self.input_name: input_data})
        except Exception as exc:
            raise FaceBackendError(f"ONNX Runtime inference failed: {exc}") from exc
        return dict(zip(self.output_names, outputs))


class OnnxBackend(TensorRTBackend):
    """CPU implementation of :class:`FaceBackend`."""

    BACKEND_NAME = "onnx"
    MODEL_TAG = "onnx:scrfd10g+arcface_mbf_v2"

    def __init__(self) -> None:  # pylint: disable=super-init-not-called
        # The parent constructor requires TensorRT and CUDA.
        if ort is None:
            raise ImportError(
                "onnxruntime is not installed. Install with `uv sync --extra onnx`."
            ) from _ORT_IMPORT_ERROR
        self._detector: Optional[_OnnxModel] = None
        self._embedder: Optional[_OnnxModel] = None
        self._liveness: Optional[_OnnxModel] = None
        self._det_lock = threading.Lock()
        self._emb_lock = threading.Lock()
        self._liv_lock = threading.Lock()
        self._det_output_map: Dict[str, Tuple[int, str]] = {}

    def load(
        self,
        detector_path: str,
        embedder_path: str,
        liveness_path: Optional[str] = None,
    ) -> None:
        self._detector = _OnnxModel("detector", detector_path, (640, 640))
        self._embedder = _OnnxModel("embedder", embedder_path, (112, 112))
        if liveness_path:
            side = liveness_util.LIVENESS_INPUT_SIZE
            self._liveness = _OnnxModel("liveness", liveness_path, (side, side))
        self._det_output_map = self._classify_scrfd_outputs(self._detector)
        logger.info("OnnxBackend ready (model_tag=%s, liveness=%s)",
                    self.model_tag, self.liveness_loaded)

    def close(self) -> None:
        self._detector = self._embedder = self._liveness = None
