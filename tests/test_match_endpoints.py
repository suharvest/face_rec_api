"""Gallery v2 (per-model_tag namespaces) + /match + /enroll_embedding.

The FastAPI startup event is never triggered (TestClient is used without its
context manager), so module globals are injected directly — no hardware
backend is loaded. MockBackend supplies the model_tag contract.
"""
import base64
import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
import config
from mock_backend import MockBackend
from vector_store import DimensionMismatch, UnknownNamespace, VectorStore

WE2_TAG = "we2:scrfd500m+mbf128@qat-distill-v2"
MOCK_TAG = "mock:test_v1"


class _FakePipeline:
    """Just enough of FacePipeline for the endpoints under test."""

    liveness_status = "disabled"

    def __init__(self) -> None:
        self.backend = MockBackend()


def _unit(dim: int, idx: int) -> list:
    v = np.zeros(dim, dtype=np.float32)
    v[idx % dim] = 1.0
    return v.tolist()


def _f32_b64(values) -> str:
    return base64.b64encode(
        np.asarray(values, dtype="<f4").tobytes()
    ).decode("ascii")


@pytest.fixture
def store(tmp_path):
    return VectorStore(
        str(tmp_path / "embeddings.json"),
        gallery_dir=str(tmp_path / "gallery"),
        default_model_tag=MOCK_TAG,
        default_dim=512,
        default_threshold=0.4,
        namespaces={WE2_TAG: {"dim": 128, "threshold": 0.30}},
    )


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "")
    app_module.face_pipeline = _FakePipeline()
    app_module.vector_store = store
    app_module.photo_processor = None
    yield TestClient(app_module.app)
    app_module.face_pipeline = None
    app_module.vector_store = None


# --------------------------------------------------------------------------- #
# v2 file format: read/write round trip
# --------------------------------------------------------------------------- #
def test_v2_write_then_read_back(store):
    ns = store.get(WE2_TAG)
    ns.enroll("alice", [_unit(128, 0)])
    assert ns.save() is True

    path = store.path_for(WE2_TAG)
    assert path.name == "we2_scrfd500m_mbf128_qat-distill-v2.json"
    blob = json.loads(path.read_text())
    assert blob["_meta"]["format"] == 2
    assert blob["_meta"]["model_tag"] == WE2_TAG
    assert blob["_meta"]["dim"] == 128
    assert blob["_meta"]["threshold"] == pytest.approx(0.30)
    assert blob["_meta"]["updated"]
    assert set(blob["users"]) == {"alice"}
    assert blob["users"]["alice"]["n"] == 1
    assert len(blob["users"]["alice"]["emb"]) == 128

    ns.clear()
    assert ns.load() is True
    assert ns.list_all() == ["alice"]


def test_save_is_atomic_no_temp_files_left(store):
    ns = store.get(WE2_TAG)
    ns.enroll("bob", [_unit(128, 3)])
    ns.save()
    leftovers = [p.name for p in (store.gallery_dir).iterdir()
                 if p.name.startswith(".gallery-")]
    assert leftovers == []


# --------------------------------------------------------------------------- #
# legacy v1 migration
# --------------------------------------------------------------------------- #
def test_legacy_migration(tmp_path, caplog):
    legacy = tmp_path / "embeddings.json"
    legacy.write_text(json.dumps({
        "alice": _unit(512, 1),
        "bob": _unit(512, 2),
        "_metadata": {"version": "1.0", "total_users": 2},
    }))

    with caplog.at_level(logging.INFO, logger="vector_store"):
        vs = VectorStore(
            str(legacy),
            gallery_dir=str(tmp_path / "gallery"),
            default_model_tag=MOCK_TAG,
            default_threshold=0.4,
        )
        counts = vs.load_all()

    assert counts[MOCK_TAG] == 2
    assert sorted(vs.list_all()) == ["alice", "bob"]
    assert not legacy.exists()
    assert (tmp_path / "embeddings.json.migrated").exists()

    new_path = vs.path_for(MOCK_TAG)
    blob = json.loads(new_path.read_text())
    assert blob["_meta"] == {
        "format": 2, "model_tag": MOCK_TAG, "dim": 512,
        "threshold": 0.4, "updated": blob["_meta"]["updated"],
    }
    assert "_metadata" not in blob["users"]
    assert "Migrated legacy gallery" in caplog.text
    print("\n".join(r.getMessage() for r in caplog.records
                    if "Migrat" in r.getMessage()))


def test_migration_skipped_when_v2_exists(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    legacy = tmp_path / "embeddings.json"
    legacy.write_text(json.dumps({"alice": _unit(512, 1)}))

    vs = VectorStore(str(legacy), gallery_dir=str(gallery),
                     default_model_tag=MOCK_TAG)
    vs.get(MOCK_TAG).enroll("carol", [_unit(512, 9)])
    vs.save_to_json()

    vs2 = VectorStore(str(legacy), gallery_dir=str(gallery),
                      default_model_tag=MOCK_TAG)
    vs2.load_all()
    assert vs2.list_all() == ["carol"]
    assert legacy.exists()  # untouched


# --------------------------------------------------------------------------- #
# namespace isolation & registration
# --------------------------------------------------------------------------- #
def test_same_name_isolated_across_tags(store):
    store.get(MOCK_TAG).enroll("alice", [_unit(512, 0)])
    store.get(WE2_TAG).enroll("alice", [_unit(128, 7)])

    assert store.get(MOCK_TAG).list_all() == ["alice"]
    assert store.get(WE2_TAG).list_all() == ["alice"]
    # Different dims, different files — nothing is shared.
    assert store.path_for(MOCK_TAG) != store.path_for(WE2_TAG)
    assert store.get(MOCK_TAG).dim == 512
    assert store.get(WE2_TAG).dim == 128

    store.get(WE2_TAG).remove("alice")
    assert store.get(MOCK_TAG).list_all() == ["alice"]
    assert store.get(WE2_TAG).list_all() == []


def test_unregistered_tag_is_not_created_implicitly(store):
    with pytest.raises(UnknownNamespace):
        store.get("nope:whatever")
    assert "nope:whatever" not in store.namespaces


def test_namespace_rejects_wrong_dim(store):
    with pytest.raises(DimensionMismatch):
        store.get(WE2_TAG).add("alice", _unit(512, 0))


# --------------------------------------------------------------------------- #
# /match
# --------------------------------------------------------------------------- #
def test_match_hit(client, store):
    store.get(WE2_TAG).enroll("alice", [_unit(128, 0)])
    store.get(WE2_TAG).enroll("bob", [_unit(128, 5)])

    r = client.post("/match", json={
        "model_tag": WE2_TAG, "embedding": _unit(128, 0), "top_k": 2,
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "alice"
    assert body["score"] == pytest.approx(1.0, abs=1e-5)
    assert body["threshold"] == pytest.approx(0.30)
    assert body["model_tag"] == WE2_TAG
    assert [c["name"] for c in body["candidates"]] == ["alice", "bob"]


def test_match_miss_returns_best_score_and_null_name(client, store):
    store.get(WE2_TAG).enroll("alice", [_unit(128, 0)])

    r = client.post("/match", json={
        "model_tag": WE2_TAG, "embedding": _unit(128, 42),
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] is None
    assert body["score"] == pytest.approx(0.0, abs=1e-6)
    assert body["candidates"][0]["name"] == "alice"


def test_match_accepts_embedding_b64(client, store):
    store.get(WE2_TAG).enroll("alice", [_unit(128, 3)])
    r = client.post("/match", json={
        "model_tag": WE2_TAG, "embedding_b64": _f32_b64(_unit(128, 3)),
    })
    assert r.status_code == 200, r.text
    assert r.json()["name"] == "alice"


def test_match_empty_namespace(client, store):
    r = client.post("/match", json={
        "model_tag": WE2_TAG, "embedding": _unit(128, 0),
    })
    assert r.status_code == 200, r.text
    assert r.json() == {
        "name": None, "score": 0.0, "threshold": pytest.approx(0.30),
        "model_tag": WE2_TAG, "candidates": [],
    }


@pytest.mark.parametrize("payload,fragment", [
    ({"model_tag": "ghost:v0", "embedding": [0.0] * 128}, "unknown model_tag"),
    ({"model_tag": WE2_TAG, "embedding": [0.1] * 512}, "128-D"),
    ({"model_tag": WE2_TAG, "embedding": [0.0] * 128}, "zero"),
])
def test_match_client_errors(client, payload, fragment):
    r = client.post("/match", json=payload)
    assert r.status_code == 400, r.text
    assert fragment in r.json()["detail"]


def test_match_rejects_nan(client, store):
    store.get(WE2_TAG).enroll("alice", [_unit(128, 0)])
    emb = _unit(128, 0)
    emb[4] = float("nan")
    r = client.post("/match", json={"model_tag": WE2_TAG, "embedding": emb})
    assert r.status_code == 400
    assert "NaN" in r.json()["detail"]


def test_match_requires_exactly_one_embedding_field(client):
    r = client.post("/match", json={"model_tag": WE2_TAG})
    assert r.status_code == 400
    assert "exactly one" in r.json()["detail"]


# --------------------------------------------------------------------------- #
# /enroll_embedding
# --------------------------------------------------------------------------- #
def test_enroll_embedding_averages_samples(client, store):
    a = np.zeros(128, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(128, dtype=np.float32)
    b[1] = 1.0

    r = client.post("/enroll_embedding", json={
        "model_tag": WE2_TAG, "name": "alice",
        "embeddings": [a.tolist(), (b * 7.0).tolist()],  # scale must not matter
    })
    assert r.status_code == 200, r.text
    assert r.json() == {"name": "alice", "model_tag": WE2_TAG,
                        "samples": 2, "total_users": 1}

    tpl = store.get(WE2_TAG).users["alice"]["emb"]
    expected = (a + b) / np.linalg.norm(a + b)
    assert np.allclose(tpl, expected, atol=1e-5)
    assert float(np.linalg.norm(tpl)) == pytest.approx(1.0, abs=1e-5)

    # persisted to the v2 file
    blob = json.loads(store.path_for(WE2_TAG).read_text())
    assert blob["users"]["alice"]["n"] == 2


def test_enroll_embedding_then_match(client, store):
    client.post("/enroll_embedding", json={
        "model_tag": WE2_TAG, "name": "dave", "embeddings": [_unit(128, 11)],
    })
    r = client.post("/match", json={
        "model_tag": WE2_TAG, "embedding": _unit(128, 11),
    })
    assert r.json()["name"] == "dave"


@pytest.mark.parametrize("payload,fragment", [
    ({"model_tag": "ghost:v0", "name": "x", "embeddings": [[0.1] * 128]},
     "unknown model_tag"),
    ({"model_tag": WE2_TAG, "name": "x", "embeddings": [[0.1] * 512]}, "128-D"),
    ({"model_tag": WE2_TAG, "name": "x", "embeddings": [[0.0] * 128]}, "zero"),
])
def test_enroll_embedding_client_errors(client, payload, fragment):
    r = client.post("/enroll_embedding", json=payload)
    assert r.status_code == 400, r.text
    assert fragment in r.json()["detail"]


def test_enroll_embedding_isolated_from_default_namespace(client, store):
    client.post("/enroll_embedding", json={
        "model_tag": WE2_TAG, "name": "alice", "embeddings": [_unit(128, 0)],
    })
    r = client.get("/list")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["users"] == []           # default (backend) namespace
    assert body["model_tag"] == MOCK_TAG
    by_tag = {ns["model_tag"]: ns for ns in body["namespaces"]}
    assert by_tag[WE2_TAG]["users"] == 1
    assert by_tag[WE2_TAG]["dim"] == 128
    assert by_tag[MOCK_TAG]["users"] == 0
    assert by_tag[MOCK_TAG]["dim"] == 512


# --------------------------------------------------------------------------- #
# root listing + auth
# --------------------------------------------------------------------------- #
def test_root_lists_new_endpoints(client):
    endpoints = client.get("/").json()["endpoints"]
    assert endpoints["match"] == "/match"
    assert endpoints["enroll_embedding"] == "/enroll_embedding"


def test_auth_enforced_when_token_set(client, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "s3cret")

    for path, payload in (
        ("/match", {"model_tag": WE2_TAG, "embedding": _unit(128, 0)}),
        ("/enroll_embedding",
         {"model_tag": WE2_TAG, "name": "x", "embeddings": [_unit(128, 0)]}),
    ):
        assert client.post(path, json=payload).status_code == 401
        assert client.post(
            path, json=payload, headers={"Authorization": "Bearer wrong"}
        ).status_code == 401
        ok = client.post(
            path, json=payload, headers={"Authorization": "Bearer s3cret"}
        )
        assert ok.status_code == 200, ok.text
