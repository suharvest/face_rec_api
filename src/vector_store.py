"""
Vector store — multi-namespace face gallery with JSON persistence.

Each ``model_tag`` owns its own namespace (one file under ``data/gallery/``),
because embeddings produced by different models are not comparable: an ArcFace
template enrolled on Hailo scored against a Himax WE2 template gives cosine ~0.
Keeping one flat store would silently recognise nobody rather than fail loudly.

Gallery file format v2 (see also
``recamera_pro/apps/face-recognition/gallery.py``)::

    {"_meta": {"format": 2, "model_tag": str, "dim": int,
               "threshold": float, "updated": iso},
     "users": {"<name>": {"emb": [dim floats], "n": int, "ts": iso}}}

The legacy flat format (``{name: [512 floats], "_metadata": {...}}``) is
migrated on startup into the running backend's namespace.
"""
import json
import logging
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

FORMAT_VERSION = 2
DEFAULT_DIM = 512
DEFAULT_THRESHOLD = 0.4


class UnknownNamespace(KeyError):
    """Requested model_tag is not registered — namespaces are never implicit."""


class DimensionMismatch(ValueError):
    """Embedding dimensionality does not match the namespace."""


class InvalidEmbedding(ValueError):
    """Embedding contains NaN/Inf or is an all-zero vector."""


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sanitize_tag(model_tag: str) -> str:
    """``we2:scrfd500m+mbf128@qat`` -> ``we2_scrfd500m_mbf128_qat``."""
    out = str(model_tag)
    for ch in (":", "+", "@"):
        out = out.replace(ch, "_")
    return out


def l2_normalize(vec) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else v


def validate_embedding(vec, dim: Optional[int] = None) -> np.ndarray:
    """Return a float32 1-D copy, rejecting NaN/Inf, zero vectors and bad dims."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    if v.size == 0:
        raise InvalidEmbedding("empty embedding")
    if not np.all(np.isfinite(v)):
        raise InvalidEmbedding("embedding contains NaN or Inf")
    if float(np.linalg.norm(v)) <= 0.0:
        raise InvalidEmbedding("embedding is an all-zero vector")
    if dim is not None and v.size != int(dim):
        raise DimensionMismatch(
            f"embedding is {v.size}-D, namespace is {int(dim)}-D"
        )
    return v


class Namespace:
    """One model_tag's gallery: name -> averaged L2-normalized template."""

    def __init__(self, model_tag: str, path, dim: int = DEFAULT_DIM,
                 threshold: float = DEFAULT_THRESHOLD) -> None:
        self.model_tag = str(model_tag)
        self.dim = int(dim)
        self.threshold = float(threshold)
        self.path = Path(path)
        self._lock = threading.RLock()
        self.users: Dict[str, dict] = {}
        self.updated: Optional[str] = None

    # -- views ----------------------------------------------------------- #
    @property
    def vectors(self) -> Dict[str, np.ndarray]:
        """``{name: template}`` view (legacy-compatible)."""
        return {name: rec["emb"] for name, rec in self.users.items()}

    def list_all(self) -> List[str]:
        return list(self.users.keys())

    def list(self) -> List[dict]:
        return [{"name": n, "n": int(r["n"]), "ts": r["ts"]}
                for n, r in sorted(self.users.items())]

    def __len__(self) -> int:
        return len(self.users)

    # -- persistence ----------------------------------------------------- #
    def load(self) -> bool:
        """Read the gallery file. Missing file = empty namespace, not an error."""
        with self._lock:
            if not self.path.exists():
                self.users = {}
                return False
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    blob = json.load(f)
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to read gallery %s: %s", self.path, exc)
                return False

            meta = blob.get("_meta") or {}
            file_dim = int(meta.get("dim") or 0)
            if file_dim and file_dim != self.dim:
                logger.error(
                    "Gallery %s declares dim=%d but namespace %s is %d-D — "
                    "refusing to load (embeddings are not comparable)",
                    self.path, file_dim, self.model_tag, self.dim,
                )
                self.users = {}
                return False
            file_tag = meta.get("model_tag")
            if file_tag and file_tag != self.model_tag:
                logger.error(
                    "Gallery %s belongs to model_tag=%r, namespace is %r — "
                    "refusing to load", self.path, file_tag, self.model_tag,
                )
                self.users = {}
                return False
            if meta.get("threshold") is not None:
                self.threshold = float(meta["threshold"])
            self.updated = meta.get("updated")

            users: Dict[str, dict] = {}
            for name, rec in (blob.get("users") or {}).items():
                emb = np.asarray(rec.get("emb") or [], dtype=np.float32)
                if emb.size != self.dim:
                    logger.warning(
                        "Gallery %s: skipping user %r with %d-D embedding "
                        "(expected %d)", self.path, name, emb.size, self.dim,
                    )
                    continue
                users[str(name)] = {
                    "emb": l2_normalize(emb),
                    "n": int(rec.get("n") or 1),
                    "ts": rec.get("ts") or _now(),
                }
            self.users = users
            logger.info("Loaded %d users from %s (model_tag=%s, dim=%d)",
                        len(users), self.path, self.model_tag, self.dim)
            return True

    def save(self) -> bool:
        """Atomic write: temp file in the same directory, then rename."""
        with self._lock:
            self.updated = _now()
            blob = {
                "_meta": {
                    "format": FORMAT_VERSION,
                    "model_tag": self.model_tag,
                    "dim": self.dim,
                    "threshold": self.threshold,
                    "updated": self.updated,
                },
                "users": {
                    name: {
                        "emb": [round(float(v), 6) for v in rec["emb"]],
                        "n": int(rec["n"]),
                        "ts": rec["ts"],
                    }
                    for name, rec in sorted(self.users.items())
                },
            }
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(
                    prefix=".gallery-", suffix=".json", dir=str(self.path.parent)
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump(blob, f, ensure_ascii=False)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp, self.path)
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to save gallery %s: %s", self.path, exc,
                             exc_info=True)
                return False
            logger.info("Saved %d users to %s", len(self.users), self.path)
            return True

    # -- mutation -------------------------------------------------------- #
    def add(self, name: str, vector, n: int = 1) -> bool:
        """Store a single template under ``name`` (replaces any prior entry)."""
        v = validate_embedding(vector, self.dim)
        with self._lock:
            self.users[str(name)] = {
                "emb": l2_normalize(v), "n": int(n), "ts": _now(),
            }
        logger.debug("Added vector for '%s' in %s", name, self.model_tag)
        return True

    def enroll(self, name: str, embeddings: Sequence) -> dict:
        """L2-normalize each sample, average, re-normalize, store."""
        name = str(name).strip()
        if not name:
            raise ValueError("enroll: empty name")
        samples = list(embeddings)
        if not samples:
            raise InvalidEmbedding("enroll: no embeddings supplied")
        mat = np.asarray(
            [l2_normalize(validate_embedding(e, self.dim)) for e in samples],
            dtype=np.float32,
        )
        tpl = l2_normalize(mat.mean(axis=0))
        if float(np.linalg.norm(tpl)) <= 0.0:
            raise InvalidEmbedding("enroll: averaged template is a zero vector")
        with self._lock:
            self.users[name] = {
                "emb": tpl, "n": int(mat.shape[0]), "ts": _now(),
            }
        return {"name": name, "n": int(mat.shape[0])}

    def remove(self, name: str) -> bool:
        with self._lock:
            if str(name) in self.users:
                del self.users[str(name)]
                logger.debug("Removed vector for '%s' in %s", name, self.model_tag)
                return True
        logger.warning("Vector for '%s' not found in %s", name, self.model_tag)
        return False

    def clear(self) -> None:
        with self._lock:
            self.users.clear()
        logger.info("Cleared namespace %s", self.model_tag)

    # -- query ----------------------------------------------------------- #
    def match(self, query_vector, top_k: int = 1
              ) -> Tuple[Optional[str], float, List[dict]]:
        """Cosine linear scan.

        Returns ``(name_or_None, best_score, candidates)``. ``name`` is None
        when the namespace is empty or the best score is below ``threshold``;
        ``best_score`` is the raw best cosine either way.
        """
        q = l2_normalize(validate_embedding(query_vector, self.dim))
        with self._lock:
            names = sorted(self.users)
            if not names:
                return None, 0.0, []
            mat = np.stack([self.users[n]["emb"] for n in names])
        sims = mat @ q
        order = np.argsort(sims)[::-1]
        candidates = [{"name": names[i], "score": float(sims[i])} for i in order]
        if top_k and top_k > 0:
            candidates = candidates[:int(top_k)]
        best = candidates[0]
        if best["score"] >= self.threshold:
            return best["name"], best["score"], candidates
        return None, best["score"], candidates

    def search(self, query_vector, threshold: Optional[float] = None
               ) -> Dict[str, Any]:
        """Legacy-shaped search result: ``{matched, name, confidence}``."""
        thr = self.threshold if threshold is None else float(threshold)
        try:
            q = l2_normalize(validate_embedding(query_vector, self.dim))
        except (DimensionMismatch, InvalidEmbedding) as exc:
            logger.error("Invalid query vector: %s", exc)
            return {"matched": False, "name": None, "confidence": 0.0}

        with self._lock:
            items = list(self.users.items())
        if not items:
            logger.warning("Namespace %s is empty", self.model_tag)
            return {"matched": False, "name": None, "confidence": 0.0}

        best_name, best_similarity = None, -1.0
        for name, rec in items:
            similarity = float(np.dot(rec["emb"], q))
            if similarity > best_similarity:
                best_similarity, best_name = similarity, name

        if best_similarity >= thr:
            logger.info("Match found: '%s' with confidence %.3f",
                        best_name, best_similarity)
            return {"matched": True, "name": best_name,
                    "confidence": best_similarity}
        logger.info("No match found (best: %.3f < threshold: %s)",
                    best_similarity, thr)
        return {"matched": False, "name": None, "confidence": best_similarity}

    def export_to_dict(self) -> Dict[str, List[float]]:
        return {name: rec["emb"].tolist() for name, rec in self.users.items()}


class VectorStore:
    """Registry of per-``model_tag`` namespaces plus legacy single-store API.

    The legacy methods (``add``/``remove``/``search``/``list_all``/``clear``/
    ``save_to_json``/``load_from_json``) operate on the *default* namespace,
    i.e. the currently running backend's model_tag, so ``/recognize``,
    ``/enroll``, ``/reload``, ``/remove`` and ``/list`` keep their old behavior.
    """

    def __init__(
        self,
        json_path: str,
        gallery_dir: Optional[str] = None,
        default_model_tag: str = "default",
        default_dim: int = DEFAULT_DIM,
        default_threshold: float = DEFAULT_THRESHOLD,
        namespaces: Optional[Dict[str, dict]] = None,
        migrate_legacy_file: bool = True,
    ) -> None:
        self.migrate_legacy_file = migrate_legacy_file
        self.json_path = Path(json_path)
        self.gallery_dir = (
            Path(gallery_dir) if gallery_dir
            else self.json_path.parent / "gallery"
        )
        self.gallery_dir.mkdir(parents=True, exist_ok=True)

        self._namespaces: Dict[str, Namespace] = {}
        # Extra namespaces first, so the backend's own registration always wins.
        for tag, spec in (namespaces or {}).items():
            spec = spec or {}
            self.register(
                tag,
                dim=int(spec.get("dim", DEFAULT_DIM)),
                threshold=float(spec.get("threshold", default_threshold)),
            )
        self.default_model_tag = str(default_model_tag)
        self.register(self.default_model_tag, dim=int(default_dim),
                      threshold=float(default_threshold), overwrite=True)

        logger.info(
            "VectorStore initialized (gallery_dir=%s, default_tag=%s, "
            "namespaces=%s)", self.gallery_dir, self.default_model_tag,
            sorted(self._namespaces),
        )

    # -- registry -------------------------------------------------------- #
    def path_for(self, model_tag: str) -> Path:
        return self.gallery_dir / f"{sanitize_tag(model_tag)}.json"

    def register(self, model_tag: str, dim: int = DEFAULT_DIM,
                 threshold: float = DEFAULT_THRESHOLD,
                 overwrite: bool = False) -> Namespace:
        tag = str(model_tag)
        if tag in self._namespaces and not overwrite:
            return self._namespaces[tag]
        ns = Namespace(tag, self.path_for(tag), dim=dim, threshold=threshold)
        self._namespaces[tag] = ns
        return ns

    def get(self, model_tag: str) -> Namespace:
        """Return the namespace for ``model_tag``; never creates one implicitly."""
        try:
            return self._namespaces[str(model_tag)]
        except KeyError:
            raise UnknownNamespace(str(model_tag)) from None

    def has(self, model_tag: str) -> bool:
        return str(model_tag) in self._namespaces

    @property
    def namespaces(self) -> Dict[str, Namespace]:
        return dict(self._namespaces)

    @property
    def default(self) -> Namespace:
        return self._namespaces[self.default_model_tag]

    def describe_namespaces(self) -> List[dict]:
        return [
            {"model_tag": ns.model_tag, "dim": ns.dim,
             "threshold": ns.threshold, "users": len(ns)}
            for ns in sorted(self._namespaces.values(), key=lambda n: n.model_tag)
        ]

    # -- persistence ------------------------------------------------------ #
    def migrate_legacy(self) -> bool:
        """Convert a v1 flat ``embeddings.json`` into the default namespace.

        Runs only when the legacy file exists AND the default namespace has no
        v2 file yet. The legacy file is renamed to ``*.migrated`` afterwards.
        """
        legacy = self.json_path
        ns = self.default
        if not legacy.exists():
            return False
        if not self.migrate_legacy_file:
            logger.warning(
                "%s was written by an earlier version with a different model and is "
                "not loaded; enroll these people again", legacy)
            return False
        if ns.path.exists():
            logger.info(
                "Legacy embeddings file %s present but v2 gallery %s already "
                "exists — leaving the legacy file untouched", legacy, ns.path,
            )
            return False
        try:
            with open(legacy, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:  # noqa: BLE001
            logger.error("Cannot read legacy embeddings %s: %s", legacy, exc)
            return False

        data.pop("_metadata", None)
        migrated, skipped = 0, 0
        for name, vector in data.items():
            try:
                ns.add(name, vector)
                migrated += 1
            except (DimensionMismatch, InvalidEmbedding) as exc:
                skipped += 1
                logger.warning("Migration: skipping %r (%s)", name, exc)
        ns.save()
        backup = legacy.with_suffix(legacy.suffix + ".migrated")
        try:
            os.replace(legacy, backup)
        except OSError as exc:
            logger.warning("Could not rename %s -> %s: %s", legacy, backup, exc)
        logger.info(
            "Migrated legacy gallery %s -> %s (format v2, model_tag=%s, "
            "dim=%d): %d users migrated, %d skipped; old file renamed to %s",
            legacy, ns.path, ns.model_tag, ns.dim, migrated, skipped, backup,
        )
        return True

    def load_all(self) -> Dict[str, int]:
        """Load every registered namespace from disk. Returns ``{tag: users}``."""
        self.migrate_legacy()
        out = {}
        for tag, ns in self._namespaces.items():
            ns.load()
            out[tag] = len(ns)
        return out

    def load_from_json(self) -> bool:
        """Legacy entry point: migrate if needed, load all, report default."""
        counts = self.load_all()
        return counts.get(self.default_model_tag, 0) > 0

    def save_to_json(self) -> bool:
        """Legacy entry point: persist the default namespace."""
        return self.default.save()

    def save_all(self) -> bool:
        return all(ns.save() for ns in self._namespaces.values())

    # -- legacy single-store delegation ----------------------------------- #
    @property
    def vectors(self) -> Dict[str, np.ndarray]:
        return self.default.vectors

    @property
    def metadata(self) -> Dict[str, Any]:
        ns = self.default
        return {
            "version": str(FORMAT_VERSION),
            "model_tag": ns.model_tag,
            "dim": ns.dim,
            "threshold": ns.threshold,
            "last_updated": ns.updated,
            "total_users": len(ns),
        }

    def add(self, name: str, vector) -> bool:
        try:
            return self.default.add(name, vector)
        except (DimensionMismatch, InvalidEmbedding) as exc:
            logger.error("add('%s') rejected: %s", name, exc)
            return False

    def remove(self, name: str) -> bool:
        return self.default.remove(name)

    def search(self, query_vector, threshold: float = DEFAULT_THRESHOLD
               ) -> Dict[str, Any]:
        return self.default.search(query_vector, threshold=threshold)

    def list_all(self) -> List[str]:
        return self.default.list_all()

    def clear(self) -> None:
        self.default.clear()

    def get_stats(self) -> Dict[str, Any]:
        ns = self.default
        return {
            "total_users": len(ns),
            "model_tag": ns.model_tag,
            "dim": ns.dim,
            "json_path": str(ns.path),
            "json_exists": ns.path.exists(),
            "last_updated": ns.updated,
            "version": str(FORMAT_VERSION),
            "namespaces": self.describe_namespaces(),
        }

    def batch_add(self, vectors_dict: Dict[str, np.ndarray]
                  ) -> Tuple[int, List[str]]:
        success_count, failed_names = 0, []
        for name, vector in vectors_dict.items():
            if self.add(name, vector):
                success_count += 1
            else:
                failed_names.append(name)
        logger.info("Batch add: %d success, %d failed",
                    success_count, len(failed_names))
        return success_count, failed_names

    def export_to_dict(self) -> Dict[str, List[float]]:
        return self.default.export_to_dict()
