"""
Configuration for Standalone Face Recognition Service
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
PHOTOS_FOLDER = os.getenv("PHOTOS_FOLDER", str(BASE_DIR / "photos"))
EMBEDDINGS_JSON = os.getenv("EMBEDDINGS_JSON", str(BASE_DIR / "data" / "embeddings.json"))

# Backend selection (hailo | jetson | rknn | onnx). Default: hailo (P0).
FACE_BACKEND = os.getenv("FACE_BACKEND", "hailo").lower()

# Models live under models/<backend>/ by default.
MODELS_PATH = os.getenv("MODELS_PATH", str(BASE_DIR / "models" / FACE_BACKEND))

# Per-backend model file conventions
_BACKEND_EXT = {"hailo": "hef", "jetson": "engine", "rknn": "rknn", "onnx": "onnx"}
_EXT = _BACKEND_EXT.get(FACE_BACKEND, "bin")

# Model paths — prefer new env names, fall back to legacy ones for back-compat.
FACE_DETECTION_MODEL = os.getenv(
    "FACE_DETECTION_MODEL",
    os.getenv(
        "FACE_DETECTION_HEF",
        str(Path(MODELS_PATH) / f"scrfd_10g.{_EXT}"),
    ),
)
FACE_RECOGNITION_MODEL = os.getenv(
    "FACE_RECOGNITION_MODEL",
    os.getenv(
        "FACE_RECOGNITION_HEF",
        str(Path(MODELS_PATH) / f"arcface_mobilefacenet.{_EXT}"),
    ),
)

# Model tag (overridable). Backends also expose their own default tag.
_DEFAULT_MODEL_TAGS = {
    "hailo": "hailo:scrfd10g+arcface_mbf_v2",
    "jetson": "jetson:scrfd10g+arcface_mbf_v2",
    "rknn": "rknn:scrfd10g+arcface_mbf_v2",
    "onnx": "onnx:scrfd10g+arcface_mbf_v2",
}
MODEL_TAG = os.getenv("MODEL_TAG", _DEFAULT_MODEL_TAGS.get(FACE_BACKEND, "unknown"))

# --- Face gallery v2 (per-model_tag namespaces) ---
# One JSON file per model_tag under GALLERY_DIR. Embeddings from different
# models are not comparable, so namespaces never mix.
GALLERY_DIR = os.getenv("GALLERY_DIR", str(BASE_DIR / "data" / "gallery"))
# A v1 embeddings.json does not say which model produced it; it is assumed to be
# the running one. Turn this off where the running model differs from the one
# earlier versions used, so old templates are not relabelled with the new tag.
MIGRATE_LEGACY_EMBEDDINGS = os.getenv(
    "MIGRATE_LEGACY_EMBEDDINGS", "true").lower() in ("true", "1", "t")

# Extra namespaces for clients that only produce embeddings (e.g. a Himax WE2
# firmware bridged through an ESP32/SBC). JSON object:
#   GALLERY_NAMESPACES='{"we2:scrfd500m+mbf128@qat-distill-v2":
#                        {"dim":128,"threshold":0.30}}'
# The running backend's own model_tag is always registered on top of this.
def _parse_gallery_namespaces(raw: str) -> dict:
    raw = (raw or "").strip()
    if not raw:
        return {}
    import json as _json
    import logging as _logging
    log = _logging.getLogger(__name__)
    try:
        parsed = _json.loads(raw)
    except ValueError as exc:
        log.warning("Invalid GALLERY_NAMESPACES JSON (%s) — ignoring", exc)
        return {}
    if not isinstance(parsed, dict):
        log.warning("GALLERY_NAMESPACES must be a JSON object — ignoring")
        return {}
    out = {}
    for tag, spec in parsed.items():
        if not isinstance(spec, dict):
            log.warning("GALLERY_NAMESPACES[%r] must be an object — skipping", tag)
            continue
        try:
            out[str(tag)] = {
                "dim": int(spec.get("dim", 512)),
                "threshold": float(spec.get("threshold", 0.4)),
            }
        except (TypeError, ValueError) as exc:
            log.warning("GALLERY_NAMESPACES[%r] invalid (%s) — skipping", tag, exc)
    return out


GALLERY_NAMESPACES = _parse_gallery_namespaces(os.getenv("GALLERY_NAMESPACES", ""))

# --- Liveness (passive anti-spoofing, MiniFASNet) ---
# Model file convention: models/<backend>/liveness_minifasnet.<ext>
FACE_LIVENESS_MODEL = os.getenv(
    "FACE_LIVENESS_MODEL",
    str(Path(MODELS_PATH) / f"liveness_minifasnet.{_EXT}"),
)
# Master switch. Default on; the pipeline auto-degrades to disabled (with a
# warning, without crashing) if the model file is missing or the backend has
# no liveness support.
LIVENESS_ENABLED = os.getenv("LIVENESS_ENABLED", "true").lower() in ("true", "1", "t")
# Real-face probability threshold: score >= threshold -> live.
LIVENESS_THRESHOLD = float(os.getenv("LIVENESS_THRESHOLD", "0.5"))
# What to do with spoof faces: "reject" (skip embed/recognition) or
# "flag" (recognize as usual but report live=false).
LIVENESS_FAIL_ACTION = os.getenv("LIVENESS_FAIL_ACTION", "reject").lower()
if LIVENESS_FAIL_ACTION not in ("reject", "flag"):
    import logging as _logging
    _logging.getLogger(__name__).warning(
        "Invalid LIVENESS_FAIL_ACTION=%r, falling back to 'reject'",
        LIVENESS_FAIL_ACTION,
    )
    LIVENESS_FAIL_ACTION = "reject"
# MiniFASNet bbox expansion factor (2.7 for the 2.7_80x80 variant).
LIVENESS_CROP_SCALE = float(os.getenv("LIVENESS_CROP_SCALE", "2.7"))

# Recognition settings
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.4"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
NMS_THRESHOLD = float(os.getenv("NMS_THRESHOLD", "0.45"))
MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "8"))

# Multiple faces handling strategy
# Options: "largest" (take largest bbox), "first" (take first detected), "error" (reject if multiple)
MULTIPLE_FACES_STRATEGY = os.getenv("MULTIPLE_FACES_STRATEGY", "largest")

# Service settings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8001"))

# Auth: shared Bearer token gating every data/mutating endpoint (/health and /
# stay open for liveness probes). The warehouse backend already sends this token
# as ``Authorization: Bearer`` (see endpoint_client._headers). Leave EMPTY to
# disable auth entirely — lets a new build roll out with no behavior change, then
# enforcement turns on the moment this and the tenant's endpoint auth_token are
# set to the same value.
API_TOKEN = os.getenv("FACE_API_TOKEN", "").strip()

# Debug settings
DEBUG_SAVE_IMAGES = os.getenv("DEBUG_SAVE_IMAGES", "false").lower() in ("true", "1", "t")
DEBUG_SAVE_INTERVAL_S = int(os.getenv("DEBUG_SAVE_INTERVAL_S", "10"))
DEBUG_IMAGE_DIR = os.getenv("DEBUG_IMAGE_DIR", str(BASE_DIR / "debug_images"))
