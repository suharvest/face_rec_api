"""Jetson door-access image: same models and tag as the RK image and the console."""
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

import config
from backends.tensorrt import TensorRTBackend
from vector_store import VectorStore

ROOT = Path(__file__).resolve().parent.parent
TAG = "insightface:scrfd500m+mbf512@onnx-fp32"

spec = importlib.util.spec_from_file_location(
    "build_engine", ROOT / "scripts" / "build_engine.py")
build_engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_engine)


def image_env(name):
    text = (ROOT / name).read_text().replace("\\\n", " ")
    env = {}
    for line in re.findall(r"^ENV (.*)$", text, re.M):
        env.update(kv.split("=", 1) for kv in line.split())
    return env


def test_all_images_serve_one_tag():
    assert image_env("Dockerfile.jetson-usa")["MODEL_TAG"] == TAG
    assert image_env("Dockerfile.rknn-usa")["MODEL_TAG"] == TAG
    assert image_env("Dockerfile.onnx-usa")["MODEL_TAG"] == TAG
    assert set(build_engine.TAG_ONNX_SHA256[TAG]) == {"detector", "embedder"}


def test_backend_reports_the_configured_tag(monkeypatch):
    monkeypatch.setattr(config, "MODEL_TAG", TAG)
    assert TensorRTBackend.model_tag.fget(object.__new__(TensorRTBackend)) == TAG


@pytest.fixture()
def models(tmp_path, monkeypatch):
    """Mounted /models with fake weights; engines are recorded, not built."""
    for key, value in image_env("Dockerfile.jetson-usa").items():
        if key.startswith("FACE_") or key == "MODEL_TAG":
            monkeypatch.setenv(key, value)
    monkeypatch.setitem(sys.modules, "tensorrt",
                        types.SimpleNamespace(__version__="0"))
    monkeypatch.setattr(build_engine, "device_key", lambda trt: "test")
    built = []
    monkeypatch.setattr(
        build_engine, "build_one",
        lambda trt, role, onnx, engine, *a: (built.append(Path(engine).name),
                                             Path(engine).write_bytes(b"e")))
    (tmp_path / "onnx").mkdir()
    for name in ("scrfd_500m", "arcface_mobilefacenet", "liveness_minifasnet"):
        (tmp_path / "onnx" / f"{name}.onnx").write_bytes(name.encode())
    return tmp_path, built


def run(path):
    return build_engine.main(["--models-dir", str(path)])


def test_other_weights_are_refused_under_the_shared_tag(models, capsys):
    path, built = models
    assert run(path) == 4
    assert built == []
    assert "scrfd_500m.onnx is not the file" in capsys.readouterr().err


def test_check_only_applies_the_same_rules_without_tensorrt(models, monkeypatch, capsys):
    path, built = models
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    argv = ["--models-dir", str(path), "--check-only"]
    assert build_engine.main(argv) == 4
    assert "scrfd_500m.onnx is not the file" in capsys.readouterr().err
    monkeypatch.setitem(build_engine.TAG_ONNX_SHA256, TAG, {})
    assert build_engine.main(argv) == 0
    (path / "onnx" / "scrfd_500m.onnx").unlink()
    assert build_engine.main(argv) == 3
    assert built == []


def test_matching_weights_build_the_configured_engines(models, monkeypatch):
    path, built = models
    monkeypatch.setitem(build_engine.TAG_ONNX_SHA256, TAG, {
        role: build_engine.sha256_file(str(path / "onnx" / name))
        for role, name in (("detector", "scrfd_500m.onnx"),
                           ("embedder", "arcface_mobilefacenet.onnx"))})
    assert run(path) == 0
    assert built == ["scrfd_500m.engine", "arcface_mobilefacenet.engine",
                     "liveness_minifasnet.engine"]


def test_upgrade_without_the_new_detector_does_not_start(models, capsys):
    """Host still has only the files the 0.1.1 image used."""
    path, _ = models
    (path / "onnx" / "scrfd_500m.onnx").rename(path / "onnx" / "scrfd_10g.onnx")
    (path / "onnx" / "arcface_mobilefacenet.onnx").unlink()
    assert run(path) == 3
    assert "scrfd_500m.onnx" in capsys.readouterr().err


def test_v1_templates_do_not_enter_the_new_tag(tmp_path, caplog):
    legacy = tmp_path / "embeddings.json"
    legacy.write_text(json.dumps({"alice": [1.0] + [0.0] * 511}))
    store = VectorStore(str(legacy), gallery_dir=str(tmp_path / "gallery"),
                        default_model_tag=TAG, migrate_legacy_file=False)
    assert store.load_all() == {TAG: 0}
    assert legacy.exists()
    assert "enroll these people again" in caplog.text
