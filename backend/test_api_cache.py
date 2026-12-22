from __future__ import annotations

from PIL import Image
import pytest
import torch
import torch.nn.functional as F

import flask_backend as backend
from flask_backend import (
    LRUQueryCache,
    app,
    build_embedding_database,
    clear_memory_cache,
    get_data_dirs,
    list_images,
)


@pytest.fixture
def client():
    app.config["TESTING"] = True
    backend.RATE_LIMITER.reset()
    with app.test_client() as test_client:
        yield test_client


def test_bidirectional_optical_to_sar_retrieval(client):
    _, optical_dir = get_data_dirs()
    optical_files = list_images(optical_dir)
    assert len(optical_files) >= 1
    query = optical_files[0]

    res = client.post(
        "/api/retrieve",
        json={"query_file": query, "k": 3, "limit": 30, "direction": "optical_to_sar"},
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["direction"] == "optical_to_sar"
    assert data["count"] == 3
    assert data["results"][0]["image_url"].startswith("/api/image/sar/")

    batch_res = client.post(
        "/api/retrieve/batch",
        json={"queries": [query], "k": 2, "limit": 30, "direction": "optical_to_sar"},
    )
    assert batch_res.status_code == 200
    bdata = batch_res.get_json()
    assert bdata["direction"] == "optical_to_sar"
    assert bdata["results"][0]["results"][0]["image_url"].startswith("/api/image/sar/")

    bad = client.post(
        "/api/retrieve",
        json={"query_file": query, "direction": "invalid_direction"},
    )
    assert bad.status_code == 400


def test_incremental_cache_sync_reuses_unchanged_embeddings(tmp_path, monkeypatch):
    opt_dir = tmp_path / "optical"
    opt_dir.mkdir()
    for name in ("a.png", "b.png"):
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(opt_dir / name)

    monkeypatch.setattr(backend, "EMBEDDING_CACHE_PATH", tmp_path / "opt_emb.pt")
    monkeypatch.setattr(backend, "EMBEDDING_FILES_LIST", tmp_path / "opt_files.txt")
    monkeypatch.setattr(backend, "CACHE_METADATA_PATH", tmp_path / "opt_meta.json")
    clear_memory_cache()

    encoded_counts: list[int] = []

    class CountingEncoder(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            encoded_counts.append(int(x.size(0)))
            return F.normalize(torch.ones((x.size(0), backend.EMBEDDING_DIM)), dim=1)

    enc = CountingEncoder()

    # Initial build encodes 2 images
    files1, emb1 = build_embedding_database("optical", enc, opt_dir, ["a.png", "b.png"])
    assert files1 == ["a.png", "b.png"]
    assert emb1.shape == (2, backend.EMBEDDING_DIM)
    assert sum(encoded_counts) == 2

    # Add a 3rd image and clear memory cache so disk incremental sync runs
    Image.new("RGB", (32, 32), color=(40, 50, 60)).save(opt_dir / "c.png")
    clear_memory_cache()
    encoded_counts.clear()

    files2, emb2 = build_embedding_database("optical", enc, opt_dir, ["a.png", "b.png", "c.png"])
    assert files2 == ["a.png", "b.png", "c.png"]
    assert emb2.shape == (3, backend.EMBEDDING_DIM)
    assert encoded_counts == [1], "Only the newly added image should be encoded"


def test_lru_query_cache_unit_and_api_hit_flow(client):
    lru = LRUQueryCache(max_entries=2)
    lru.put(("k1",), ("q1", [{"rank": 1}]))
    lru.put(("k2",), ("q2", [{"rank": 1}]))
    assert lru.get(("k1",)) is not None  # refreshes k1
    lru.put(("k3",), ("q3", [{"rank": 1}]))  # evicts k2
    assert lru.get(("k2",)) is None
    assert lru.stats()["hits"] == 1

    sar_dir, _ = get_data_dirs()
    query = list_images(sar_dir)[0]
    clear_memory_cache()

    first = client.post("/api/retrieve", json={"query_file": query, "k": 2, "limit": 30})
    assert first.status_code == 200
    assert first.get_json()["cache_hit"] is False

    second = client.post("/api/retrieve", json={"query_file": query, "k": 2, "limit": 30})
    assert second.status_code == 200
    assert second.get_json()["cache_hit"] is True

    metrics_res = client.get("/api/metrics")
    assert metrics_res.status_code == 200
    qcache = metrics_res.get_json()["query_cache"]
    assert qcache["hits"] >= 1


def test_embeddings_encode_and_rerank_endpoints(client):
    sar_dir, optical_dir = get_data_dirs()
    sar_file = list_images(sar_dir)[0]
    opt_file = list_images(optical_dir)[0]

    enc_sar = client.post("/api/embeddings/encode", json={"kind": "sar", "filename": sar_file})
    assert enc_sar.status_code == 200
    sar_data = enc_sar.get_json()
    assert sar_data["kind"] == "sar"
    assert sar_data["embedding_dimension"] == backend.EMBEDDING_DIM
    assert len(sar_data["embedding"]) == backend.EMBEDDING_DIM
    assert sar_data["l2_norm"] == pytest.approx(1.0, abs=1e-3)

    enc_opt = client.post("/api/embeddings/encode", json={"kind": "optical", "filename": opt_file, "tta": True})
    assert enc_opt.status_code == 200
    assert enc_opt.get_json()["tta"] is True

    bad_kind = client.post("/api/embeddings/encode", json={"kind": "thermal", "filename": sar_file})
    assert bad_kind.status_code == 400

    rerank_res = client.post(
        "/api/retrieve",
        json={"query_file": sar_file, "k": 3, "limit": 30, "rerank": True},
    )
    assert rerank_res.status_code == 200
    rdata = rerank_res.get_json()
    assert rdata["rerank"] is True
    assert rdata["count"] == 3
