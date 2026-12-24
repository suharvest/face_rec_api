"""
Standalone Face Recognition API.

Stateless face recognition service. Detects faces, extracts embeddings, and
optionally matches them against a JSON-backed vector store. Backend selection
(Hailo / Jetson / RKNN) is controlled via the ``FACE_BACKEND`` env var.
"""
import base64
import hmac
import logging
import time
from typing import List, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

import config
from face_pipeline import FacePipeline
from photo_processor import PhotoProcessor
from vector_store import (
    DimensionMismatch,
    InvalidEmbedding,
    UnknownNamespace,
    VectorStore,
    validate_embedding,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Standalone Face Recognition API",
    description="Face recognition service with pluggable backends (Hailo / Jetson / RKNN)",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def require_auth(authorization: Optional[str] = Header(None)):
    """Bearer-token gate. No-op when config.API_TOKEN is unset (rollout-safe);
    constant-time comparison when enforced."""
    expected = config.API_TOKEN
    if not expected:
        return
    presented = ""
    if authorization and authorization.startswith("Bearer "):
        presented = authorization[len("Bearer "):]
    if not presented or not hmac.compare_digest(presented, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized")


# Global state
face_pipeline: Optional[FacePipeline] = None
vector_store: Optional[VectorStore] = None
photo_processor: Optional[PhotoProcessor] = None
service_start_time: float = 0


# --- Pydantic Models ---

class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: str = Field(..., description="'healthy' or 'degraded'")
    backend: str = Field(..., description="Active backend name")
    model_tag: str = Field(..., description="Model identifier")
    capabilities: List[str] = Field(..., description="Backend capabilities")
    users_loaded: int = Field(..., description="Number of loaded users in vector store")
    embeddings_file: str = Field(..., description="Path to embeddings JSON file")
    last_reload: Optional[str] = Field(None, description="Last reload timestamp")
    uptime_ms: int = Field(..., description="Service uptime in milliseconds")
    liveness: str = Field(
        "disabled",
        description="Anti-spoofing model status: loaded | disabled | missing",
    )


class RecognizeRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image")


class RecognizeResponse(BaseModel):
    matched: bool
    name: Optional[str] = None
    confidence: float
    processing_time_ms: int
    # Liveness fields — null when liveness is disabled (backward compatible).
    live: Optional[bool] = None
    liveness_score: Optional[float] = None
    # Failure reason, e.g. "spoof" when a presentation attack is rejected.
    reason: Optional[str] = None


class EnrollRequest(BaseModel):
    name: str
    image_base64: str


class EnrollResponse(BaseModel):
    success: bool
    name: str
    embedding_saved: bool
    error: Optional[str] = None


class ReloadRequest(BaseModel):
    force: bool = False


class ReloadResponse(BaseModel):
    success: bool
    loaded: int
    failed: list
    embeddings_saved: bool
    reload_time_ms: int


class RemoveResponse(BaseModel):
    success: bool
    removed: str
    embeddings_saved: bool


class NamespaceInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_tag: str
    dim: int
    threshold: float
    users: int


class ListResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    users: list
    count: int
    model_tag: Optional[str] = Field(
        None, description="model_tag of the namespace these users belong to"
    )
    namespaces: List[NamespaceInfo] = Field(
        default_factory=list, description="All registered gallery namespaces"
    )


class MatchRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_tag: str = Field(..., description="Namespace to search (must be registered)")
    embedding: Optional[List[float]] = Field(
        None, description="Raw embedding as a float list"
    )
    embedding_b64: Optional[str] = Field(
        None,
        description="base64(float32 little-endian bytes) — same encoding /infer emits",
    )
    top_k: int = Field(1, ge=1, le=100, description="Number of candidates to return")


class MatchCandidate(BaseModel):
    name: str
    score: float


class MatchResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    name: Optional[str] = Field(None, description="Matched name, null below threshold")
    score: float = Field(..., description="Best cosine similarity, even below threshold")
    threshold: float
    model_tag: str
    candidates: List[MatchCandidate] = Field(default_factory=list)


class EnrollEmbeddingRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_tag: str = Field(..., description="Namespace to enroll into")
    name: str
    embeddings: List[List[float]] = Field(
        ..., min_length=1, description="One or more samples; averaged into a template"
    )


class EnrollEmbeddingResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    name: str
    model_tag: str
    samples: int
    total_users: int


class DetectAndEmbedRequest(BaseModel):
    image_base64: str


class DetectAndEmbedResponse(BaseModel):
    success: bool
    faces: list
    error: Optional[str] = None
    processing_time_ms: int


class InferRequest(BaseModel):
    image_b64: str = Field(..., description="Base64-encoded image")
    return_aligned: bool = Field(False, description="If True, return aligned 112x112 crops (debug)")


class FaceResult(BaseModel):
    bbox: List[float] = Field(..., description="[x, y, w, h]")
    landmarks: List[List[float]] = Field(..., description="5 x [x, y]")
    embedding: Optional[str] = Field(
        None,
        description="base64(float32[512]); null for spoof faces in reject mode",
    )
    det_score: float
    aligned_b64: Optional[str] = None
    # Liveness fields — null when liveness is disabled (backward compatible).
    live: Optional[bool] = None
    liveness_score: Optional[float] = None


class InferResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    faces: List[FaceResult]
    face_count: int
    model_tag: str
    backend: str
    processing_time_ms: float


# --- Startup/Shutdown Events ---

@app.on_event("startup")
async def startup_event():
    """Initialize service on startup"""
    global face_pipeline, vector_store, photo_processor, service_start_time

    service_start_time = time.time()

    logger.info("=" * 60)
    logger.info("Starting Standalone Face Recognition Service")
    logger.info("Backend: %s", config.FACE_BACKEND)
    if config.API_TOKEN:
        logger.info("Auth: ENFORCED (Bearer token required on data endpoints)")
    else:
        logger.warning("Auth: DISABLED (FACE_API_TOKEN unset) — all endpoints open")
    logger.info("=" * 60)

    try:
        # 1. Initialize Face Pipeline (loads backend + models)
        logger.info("Step 1/3: Initializing Face Pipeline (backend=%s)...", config.FACE_BACKEND)
        face_pipeline = FacePipeline(
            detection_model_path=config.FACE_DETECTION_MODEL,
            recognition_model_path=config.FACE_RECOGNITION_MODEL,
            backend_name=config.FACE_BACKEND,
        )
        logger.info("Face Pipeline initialized (model_tag=%s)", face_pipeline.backend.model_tag)

        # 2. Vector store (multi-namespace gallery v2)
        logger.info("Step 2/3: Loading gallery namespaces from %s...", config.GALLERY_DIR)
        vector_store = VectorStore(
            config.EMBEDDINGS_JSON,
            gallery_dir=config.GALLERY_DIR,
            default_model_tag=face_pipeline.backend.model_tag,
            default_dim=512,
            default_threshold=config.SIMILARITY_THRESHOLD,
            namespaces=config.GALLERY_NAMESPACES,
            migrate_legacy_file=config.MIGRATE_LEGACY_EMBEDDINGS,
        )
        counts = vector_store.load_all()
        for tag, n in sorted(counts.items()):
            logger.info("Namespace %s: %d users (%s)", tag, n,
                        vector_store.get(tag).path)

        # 3. Photo processor
        logger.info("Step 3/3: Initializing Photo Processor...")
        photo_processor = PhotoProcessor(
            photos_folder=config.PHOTOS_FOLDER,
            pipeline=face_pipeline,
            vector_store=vector_store
        )
        stats = photo_processor.get_photo_stats()
        logger.info("Photos in folder: %d", stats['total_photos'])

        logger.info("=" * 60)
        logger.info("Service Ready! users=%d threshold=%s",
                    len(vector_store.vectors), config.SIMILARITY_THRESHOLD)
        logger.info("=" * 60)

    except Exception as e:
        logger.error("Failed to initialize service: %s", e, exc_info=True)
        raise RuntimeError("Service initialization failed") from e


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown — stop inference threads, release VDevice."""
    logger.info("Shutting down Standalone Face Recognition Service...")
    if face_pipeline is not None:
        try:
            face_pipeline.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pipeline shutdown error: %s", exc)
    logger.info("Shutdown complete")


# --- helpers ---

def _decode_b64_image(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Failed to decode image")
    return img


def _encode_image_jpeg_b64(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


# --- API Endpoints ---

@app.get("/", response_model=dict)
async def root():
    return {
        "service": "Standalone Face Recognition API",
        "version": "1.1.0",
        "status": "running",
        "backend": face_pipeline.backend.backend_name if face_pipeline else None,
        "endpoints": {
            "health": "/health",
            "infer": "/infer",
            "recognize": "/recognize",
            "enroll": "/enroll",
            "reload": "/reload",
            "remove": "/remove/{name}",
            "list": "/list",
            "detect_and_embed": "/detect_and_embed",
            "match": "/match",
            "enroll_embedding": "/enroll_embedding"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check with active backend probe."""
    uptime_ms = int((time.time() - service_start_time) * 1000)

    backend_name = face_pipeline.backend.backend_name if face_pipeline else "none"
    model_tag = face_pipeline.backend.model_tag if face_pipeline else "n/a"

    try:
        ok = bool(face_pipeline and face_pipeline.backend.health_check())
    except Exception as exc:  # noqa: BLE001
        logger.warning("health_check threw: %s", exc)
        ok = False

    liveness_status = face_pipeline.liveness_status if face_pipeline else "disabled"
    capabilities = ["detect", "embed"]
    if liveness_status == "loaded":
        capabilities.append("liveness")

    return HealthResponse(
        status="healthy" if ok else "degraded",
        backend=backend_name,
        model_tag=model_tag,
        capabilities=capabilities,
        liveness=liveness_status,
        users_loaded=len(vector_store.vectors) if vector_store else 0,
        embeddings_file=config.EMBEDDINGS_JSON,
        last_reload=vector_store.metadata.get('last_updated') if vector_store else None,
        uptime_ms=uptime_ms,
    )


@app.post("/infer", response_model=InferResponse, dependencies=[Depends(require_auth)])
async def infer(request: InferRequest):
    """
    Stateless face inference: returns all detected faces + embeddings.

    Does NOT query the vector store and does NOT identify by name. Upstream
    services own embedding storage and matching.
    """
    if face_pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    t0 = time.time()
    image = _decode_b64_image(request.image_b64)

    try:
        results = face_pipeline.process_all_faces(image)
    except Exception as exc:
        logger.error("infer failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=503, detail=f"backend error: {exc}")

    faces_out: List[FaceResult] = []
    for r in results:
        bb = r["bbox"]
        emb: Optional[np.ndarray] = r["embedding"]
        emb_b64: Optional[str] = None
        if emb is not None:
            emb_b64 = base64.b64encode(
                emb.astype(np.float32).tobytes()
            ).decode("ascii")
        aligned_b64: Optional[str] = None
        if request.return_aligned and r.get("aligned") is not None:
            aligned_b64 = _encode_image_jpeg_b64(r["aligned"])
        faces_out.append(
            FaceResult(
                bbox=[float(bb["x"]), float(bb["y"]), float(bb["w"]), float(bb["h"])],
                landmarks=[[float(x), float(y)] for (x, y) in r["landmarks"]],
                embedding=emb_b64,
                det_score=float(r["confidence"]),
                aligned_b64=aligned_b64,
                live=r.get("live"),
                liveness_score=r.get("liveness_score"),
            )
        )

    return InferResponse(
        faces=faces_out,
        face_count=len(faces_out),
        model_tag=face_pipeline.backend.model_tag,
        backend=face_pipeline.backend.backend_name,
        processing_time_ms=(time.time() - t0) * 1000.0,
    )


@app.post("/recognize", response_model=RecognizeResponse, dependencies=[Depends(require_auth)])
async def recognize(request: RecognizeRequest):
    """Recognize face against the in-memory vector store."""
    start_time = time.time()
    try:
        result = face_pipeline.process_image_base64(
            request.image_base64,
            strategy=config.MULTIPLE_FACES_STRATEGY
        )
        if not result['success']:
            logger.warning("Recognition failed: %s", result['error'])
            return RecognizeResponse(
                matched=False, name=None, confidence=0.0,
                processing_time_ms=int((time.time() - start_time) * 1000),
                live=result.get('live'),
                liveness_score=result.get('liveness_score'),
                reason=result.get('reason'),
            )
        embedding = result['embedding']
        search_result = vector_store.search(embedding, threshold=config.SIMILARITY_THRESHOLD)
        return RecognizeResponse(
            matched=search_result['matched'],
            name=search_result['name'],
            confidence=search_result['confidence'],
            processing_time_ms=int((time.time() - start_time) * 1000),
            live=result.get('live'),
            liveness_score=result.get('liveness_score'),
        )
    except Exception as e:
        logger.error("Recognition error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/enroll", response_model=EnrollResponse, dependencies=[Depends(require_auth)])
async def enroll(request: EnrollRequest):
    try:
        result = face_pipeline.process_image_base64(
            request.image_base64,
            strategy=config.MULTIPLE_FACES_STRATEGY
        )
        if not result['success']:
            return EnrollResponse(
                success=False, name=request.name,
                embedding_saved=False, error=result['error'],
            )
        embedding = result['embedding']
        vector_store.add(request.name, embedding)
        saved = vector_store.save_to_json()
        logger.info("Enrolled '%s' successfully", request.name)
        return EnrollResponse(
            success=True, name=request.name, embedding_saved=saved, error=None,
        )
    except Exception as e:
        logger.error("Enrollment error: %s", e, exc_info=True)
        return EnrollResponse(
            success=False, name=request.name, embedding_saved=False, error=str(e)
        )


@app.post("/reload", response_model=ReloadResponse, dependencies=[Depends(require_auth)])
async def reload(request: ReloadRequest = ReloadRequest(force=False)):
    start_time = time.time()
    try:
        logger.info("Starting photo folder reload...")
        vector_store.clear()
        result = photo_processor.process_all_photos()
        saved = vector_store.save_to_json()
        reload_time_ms = int((time.time() - start_time) * 1000)
        logger.info("Reload complete: %d success, %d failed, %dms",
                    result['success'], len(result['failed']), reload_time_ms)
        return ReloadResponse(
            success=True, loaded=result['success'], failed=result['failed'],
            embeddings_saved=saved, reload_time_ms=reload_time_ms,
        )
    except Exception as e:
        logger.error("Reload error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/remove/{name}", response_model=RemoveResponse, dependencies=[Depends(require_auth)])
async def remove(name: str):
    try:
        removed = vector_store.remove(name)
        if not removed:
            raise HTTPException(status_code=404, detail=f"User '{name}' not found")
        saved = vector_store.save_to_json()
        logger.info("Removed '%s' from vector store", name)
        return RemoveResponse(success=True, removed=name, embeddings_saved=saved)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Remove error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/list", response_model=ListResponse, dependencies=[Depends(require_auth)])
async def list_users():
    try:
        users = vector_store.list_all()
        return ListResponse(
            users=sorted(users),
            count=len(users),
            model_tag=vector_store.default_model_tag,
            namespaces=[NamespaceInfo(**ns) for ns in vector_store.describe_namespaces()],
        )
    except Exception as e:
        logger.error("List error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect_and_embed", response_model=DetectAndEmbedResponse, dependencies=[Depends(require_auth)])
async def detect_and_embed(request: DetectAndEmbedRequest):
    """Debug endpoint: detect + embed first (largest) face. Kept for compatibility."""
    start_time = time.time()
    try:
        result = face_pipeline.process_image_base64(request.image_base64)
        processing_time_ms = int((time.time() - start_time) * 1000)
        if not result['success']:
            return DetectAndEmbedResponse(
                success=False, faces=[], error=result['error'],
                processing_time_ms=processing_time_ms,
            )
        face_data = {
            'bbox': result['face']['bbox'],
            'landmarks': result['face']['landmarks'],
            'confidence': result['face']['confidence'],
            'embedding': result['embedding'],
            'live': result.get('live'),
            'liveness_score': result.get('liveness_score'),
        }
        return DetectAndEmbedResponse(
            success=True, faces=[face_data], error=None,
            processing_time_ms=processing_time_ms,
        )
    except Exception as e:
        logger.error("Detect and embed error: %s", e, exc_info=True)
        return DetectAndEmbedResponse(
            success=False, faces=[], error=str(e),
            processing_time_ms=int((time.time() - start_time) * 1000),
        )


def _namespace_or_400(model_tag: str):
    """Resolve a registered namespace; unknown tags are a client error.

    Namespaces are never created implicitly — a typo in ``model_tag`` would
    otherwise silently produce an empty gallery that matches nobody.
    """
    if vector_store is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    try:
        return vector_store.get(model_tag)
    except UnknownNamespace:
        raise HTTPException(
            status_code=400,
            detail=(
                f"unknown model_tag '{model_tag}'; registered: "
                f"{sorted(vector_store.namespaces)}"
            ),
        ) from None


def _decode_embedding_b64(b64: str) -> np.ndarray:
    """base64(float32 little-endian bytes) -> 1-D float32 array."""
    try:
        raw = base64.b64decode(b64, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid embedding_b64: {exc}")
    if len(raw) % 4 != 0 or not raw:
        raise HTTPException(
            status_code=400,
            detail="embedding_b64 length is not a whole number of float32 values",
        )
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


@app.post("/match", response_model=MatchResponse, dependencies=[Depends(require_auth)])
async def match(request: MatchRequest):
    """Match a client-supplied embedding against a model_tag's namespace.

    For clients that only produce embeddings (e.g. Himax WE2 firmware bridged
    through an ESP32/SBC) and never send images to this service.
    """
    ns = _namespace_or_400(request.model_tag)

    if (request.embedding is None) == (request.embedding_b64 is None):
        raise HTTPException(
            status_code=400,
            detail="provide exactly one of 'embedding' or 'embedding_b64'",
        )
    vec = (
        _decode_embedding_b64(request.embedding_b64)
        if request.embedding_b64 is not None
        else np.asarray(request.embedding, dtype=np.float32)
    )

    try:
        validate_embedding(vec, ns.dim)
        name, score, candidates = ns.match(vec, top_k=request.top_k)
    except (DimensionMismatch, InvalidEmbedding) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    return MatchResponse(
        name=name,
        score=float(score),
        threshold=ns.threshold,
        model_tag=ns.model_tag,
        candidates=[MatchCandidate(**c) for c in candidates],
    )


@app.post(
    "/enroll_embedding",
    response_model=EnrollEmbeddingResponse,
    dependencies=[Depends(require_auth)],
)
async def enroll_embedding(request: EnrollEmbeddingRequest):
    """Enroll one person from pre-computed embeddings (no image upload).

    Each sample is L2-normalized, averaged, then re-normalized into a single
    template stored under ``name`` in the ``model_tag`` namespace.
    """
    ns = _namespace_or_400(request.model_tag)
    try:
        result = ns.enroll(request.name, request.embeddings)
    except (DimensionMismatch, InvalidEmbedding, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    if not ns.save():
        raise HTTPException(status_code=500, detail="failed to persist gallery")

    logger.info("Enrolled '%s' into %s from %d embedding(s)",
                result["name"], ns.model_tag, result["n"])
    return EnrollEmbeddingResponse(
        name=result["name"],
        model_tag=ns.model_tag,
        samples=int(result["n"]),
        total_users=len(ns),
    )


# --- Main Entry Point ---

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=config.HOST,
        port=config.PORT,
        log_level="info",
        reload=False,
    )
