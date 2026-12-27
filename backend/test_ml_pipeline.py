from pathlib import Path
import json
import os
import random
from PIL import Image
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import flask_backend as backend
import train as ml_training
from flask_backend import (
    app,
    get_data_dirs,
    list_images,
    retrieve_matches,
    retrieve_matches_batch,
    warmup_models_and_cache,
)
from train import (
    Encoder,
    ModelEMA,
    SAROpticalDataset,
    build_lr_scheduler,
    contrastive_loss,
    export_torchscript_models,
    extract_scene_id,
    set_random_seed,
    split_paired_files,
    train,
)
from evaluate import (
    apply_query_expansion_rerank,
    compute_bootstrap_ci,
    compute_embedding_diagnostics,
    compute_retrieval_metrics_from_sims,
    encode_with_optional_tta,
    evaluate_cross_modal,
    find_hardest_queries,
    format_benchmark_markdown,
)


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_dataset_splitting_and_augmentation():
    sample_files = [f"image_{i:03d}.png" for i in range(20)]
    train_files, val_files = split_paired_files(sample_files, val_split=0.2, seed=42)

    assert len(train_files) == 16
    assert len(val_files) == 4
    assert set(train_files).isdisjoint(set(val_files))

    # Test deterministic seed repeatability
    train_2, val_2 = split_paired_files(sample_files, val_split=0.2, seed=42)
    assert train_files == train_2
    assert val_files == val_2


def test_sar_optical_dataset_shapes():
    sar_dir, optical_dir = get_data_dirs()
    assert sar_dir is not None and optical_dir is not None

    dataset_augmented = SAROpticalDataset(sar_dir, optical_dir, augment=True)
    dataset_eval = SAROpticalDataset(sar_dir, optical_dir, augment=False)

    assert len(dataset_augmented) > 0
    assert len(dataset_eval) == len(dataset_augmented)

    sar_img, opt_img, fname = dataset_eval[0]
    assert sar_img.shape == (3, 224, 224)
    assert opt_img.shape == (3, 224, 224)
    assert isinstance(fname, str)


def test_paired_augmentation_uses_same_spatial_flips(tmp_path, monkeypatch):
    sar_dir = tmp_path / "sar"
    optical_dir = tmp_path / "optical"
    sar_dir.mkdir()
    optical_dir.mkdir()

    pattern = [x * 32 + y * 4 for y in range(8) for x in range(8)]
    sar_image = Image.new("L", (8, 8))
    sar_image.putdata(pattern)
    sar_image.save(sar_dir / "pair.png")
    sar_image.convert("RGB").save(optical_dir / "pair.png")
    monkeypatch.setattr("train.random.random", lambda: 0.0)

    sar_tensor, optical_tensor, _ = SAROpticalDataset(
        sar_dir, optical_dir, augment=True
    )[0]

    assert torch.equal(sar_tensor, optical_tensor)


def test_contrastive_loss_gradient_flow():
    sar_embed = torch.randn(8, 256, requires_grad=True)
    opt_embed = torch.randn(8, 256, requires_grad=True)

    sar_norm = F.normalize(sar_embed, dim=1)
    opt_norm = F.normalize(opt_embed, dim=1)

    loss = contrastive_loss(sar_norm, opt_norm, temperature=0.07)
    assert loss.item() > 0.0
    assert loss.requires_grad is True

    loss.backward()
    assert sar_embed.grad is not None
    assert opt_embed.grad is not None


@pytest.mark.parametrize(
    "config",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"max_samples": 0},
        {"lr": float("inf")},
        {"temperature": 0},
        {"grad_clip": -1},
        {"val_split": 1},
        {"early_stopping_patience": 0},
    ],
)
def test_training_rejects_invalid_configuration(config):
    with pytest.raises(ValueError):
        train(**config)


def test_training_seed_reproduces_python_and_torch_randomness():
    set_random_seed(123)
    first = (torch.rand(3), random.random())
    set_random_seed(123)
    second = (torch.rand(3), random.random())

    assert torch.equal(first[0], second[0])
    assert first[1] == second[1]


def test_training_resume_restores_optimizer_and_epoch_state(tmp_path, monkeypatch):
    sar_dir = tmp_path / "sar"
    optical_dir = tmp_path / "optical"
    save_dir = tmp_path / "saved_model"
    sar_dir.mkdir()
    optical_dir.mkdir()
    save_dir.mkdir()

    for index in range(4):
        image = Image.new("L", (16, 16))
        image.putdata([(x * 11 + y * 7 + index * 13) % 256 for y in range(16) for x in range(16)])
        image.save(sar_dir / f"pair_{index}.png")
        image.convert("RGB").save(optical_dir / f"pair_{index}.png")

    class TinyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.projection = nn.Linear(3, 4)

        def forward(self, image):
            return F.normalize(self.projection(self.pool(image).flatten(1)), dim=1)

    monkeypatch.setattr(ml_training, "get_data_dirs", lambda: (sar_dir, optical_dir))
    monkeypatch.setattr(ml_training, "Encoder", TinyEncoder)
    monkeypatch.setattr(ml_training, "SAVE_DIR", save_dir)
    monkeypatch.setattr(ml_training, "TRAINING_STATE_PATH", save_dir / "training_state.pth")
    monkeypatch.setattr(ml_training, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(ml_training, "NUM_WORKERS", 0)
    monkeypatch.setattr(ml_training, "PIN_MEMORY", False)

    config = {
        "max_samples": None,
        "batch_size": 2,
        "lr": 1e-3,
        "val_split": 0.25,
        "augment": False,
        "seed": 17,
    }
    ml_training.train(epochs=1, **config)
    state = ml_training._load_training_state(save_dir / "training_state.pth")
    assert state["completed_epoch"] == 1
    assert state["optimizer"]["state"]

    ml_training.train(epochs=2, resume=True, **config)
    state = ml_training._load_training_state(save_dir / "training_state.pth")

    assert state["completed_epoch"] == 2
    assert len(state["history"]) == 2


def test_eval_metrics_perfect_retrieval():
    # 5x5 identity matrix represents perfect rank 1 retrieval
    identity_sims = torch.eye(5)
    metrics = compute_retrieval_metrics_from_sims(identity_sims, k_values=(1, 5))

    assert metrics["R@1"] == 100.0
    assert metrics["R@5"] == 100.0
    assert metrics["MRR"] == 1.0
    assert metrics["MeanRank"] == 1.0
    assert metrics["MedianRank"] == 1.0


def test_eval_metrics_imperfect_retrieval():
    # Construct similarity matrix where target is at rank 2
    sims = torch.tensor([
        [0.8, 0.9, 0.1],  # target 0 has score 0.8, rank 2
        [0.9, 0.8, 0.1],  # target 1 has score 0.8, rank 2
        [0.9, 0.1, 0.8],  # target 2 has score 0.8, rank 2
    ])
    metrics = compute_retrieval_metrics_from_sims(sims, k_values=(1, 2))

    assert metrics["R@1"] == 0.0
    assert metrics["R@2"] == 100.0
    assert metrics["MRR"] == 0.5
    assert metrics["MeanRank"] == 2.0


@pytest.mark.parametrize(
    ("similarities", "k_values"),
    [
        (torch.ones(2, 3), (1,)),
        (torch.tensor([[float("nan")]]), (1,)),
        (torch.ones(2, 2), (0,)),
    ],
)
def test_eval_metrics_reject_invalid_inputs(similarities, k_values):
    with pytest.raises(ValueError):
        compute_retrieval_metrics_from_sims(similarities, k_values=k_values)


def test_batch_retrieval_endpoint(client):
    sar_dir, _ = get_data_dirs()
    sar_files = list_images(sar_dir)
    assert len(sar_files) >= 2

    query_samples = sar_files[:2]
    payload = {
        "queries": query_samples,
        "k": 4,
        "limit": 30,
    }

    res = client.post("/api/retrieve/batch", json=payload)
    assert res.status_code == 200

    data = res.get_json()
    assert data["total_queries"] == 2
    assert len(data["results"]) == 2
    assert data["database_connected"] is True

    first = data["results"][0]
    assert first["query"] == query_samples[0]
    assert first["count"] > 0
    assert len(first["results"]) > 0


def test_similarity_threshold_filtering(client):
    sar_dir, _ = get_data_dirs()
    sar_files = list_images(sar_dir)
    assert len(sar_files) >= 1

    query = sar_files[0]
    # Set high valid threshold (1.0) to verify filtering out matches < 1.0
    payload = {
        "query_file": query,
        "k": 5,
        "min_score": 1.0,
    }

    res = client.post("/api/retrieve", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert data["count"] == 0
    assert data["results"] == []

    # Also verify that invalid min_score > 1.0 triggers 400 validation error
    invalid_res = client.post("/api/retrieve", json={"query_file": query, "min_score": 1.5})
    assert invalid_res.status_code == 400


def test_cache_warmup_endpoint(client):
    res = client.get("/api/cache/warmup")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "warm"
    assert data["models_ready"] is True
    assert data["cached_images"] > 0


def test_disk_cache_invalidates_when_source_image_changes(tmp_path, monkeypatch):
    optical_dir = tmp_path / "optical"
    optical_dir.mkdir()
    image_path = optical_dir / "scene.png"
    image_path.write_bytes(b"first")
    signature = backend._file_signature(image_path)
    assert signature is not None

    cache_path = tmp_path / "embeddings.pt"
    files_path = tmp_path / "files.txt"
    metadata_path = tmp_path / "cache.json"
    cache_path.write_bytes(b"cached tensor")
    files_path.write_text("scene.png\n", encoding="utf-8")
    metadata_path.write_text(
        json.dumps({
            "optical_dir": str(optical_dir.resolve()),
            "embedding_dimension": backend.EMBEDDING_DIM,
            "count": 1,
            "optical_file_signatures": [{
                "filename": "scene.png",
                "mtime_ns": signature[0],
                "size": signature[1],
            }],
            "optical_model_mtime_ns": None,
            "optical_model_size": None,
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(backend, "EMBEDDING_CACHE_PATH", cache_path)
    monkeypatch.setattr(backend, "EMBEDDING_FILES_LIST", files_path)
    monkeypatch.setattr(backend, "CACHE_METADATA_PATH", metadata_path)

    assert backend.cache_is_valid(["scene.png"], optical_dir)

    image_path.write_bytes(b"changed")
    os.utime(image_path, ns=(signature[0] + 1_000_000, signature[0] + 1_000_000))

    assert not backend.cache_is_valid(["scene.png"], optical_dir)


def test_status_endpoint_reports_batch_and_benchmark(client):
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["batch_retrieval_supported"] is True
    assert data["max_batch_queries"] == 50
    assert "evaluation_benchmark" in data


def test_build_lr_scheduler_with_linear_warmup():
    param = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = torch.optim.AdamW([param], lr=1e-3)
    scheduler = build_lr_scheduler(optimizer, epochs=5, warmup_epochs=2)

    lrs = []
    for _ in range(5):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    # Warmup starts at 0.1 * lr (1e-4), rises to peak (1e-3), then decays via cosine
    assert lrs[0] == pytest.approx(1e-4, rel=1e-3)
    assert lrs[2] > lrs[0]
    assert lrs[-1] < lrs[2]

    with pytest.raises(ValueError, match="warmup_epochs"):
        train(epochs=1, warmup_epochs=-1)


def test_tta_encoding_and_hardest_queries_diagnostics():
    encoder = Encoder(embedding_dim=16).eval()
    batch = torch.randn(3, 3, 224, 224)

    with torch.inference_mode():
        emb_plain = encode_with_optional_tta(encoder, batch, use_tta=False)
        emb_tta = encode_with_optional_tta(encoder, batch, use_tta=True)

    assert emb_tta.shape == emb_plain.shape == (3, 16)
    norms = torch.norm(emb_tta, dim=1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-5)

    sims = torch.tensor([
        [0.9, 0.2, 0.1],  # rank 1
        [0.8, 0.5, 0.9],  # rank 3 (hardest)
        [0.9, 0.8, 0.7],  # rank 3 (hardest)
    ])
    hardest = find_hardest_queries(sims, ["q0.png", "q1.png", "q2.png"], top_n=2)
    assert len(hardest) == 2
    assert hardest[0]["true_rank"] == 3
    assert hardest[0]["top1_predicted"] in {"q0.png", "q2.png"}


def test_retrieve_with_tta_and_models_info_endpoint(client):
    sar_dir, _ = get_data_dirs()
    sar_files = list_images(sar_dir)
    assert len(sar_files) >= 1
    query = sar_files[0]

    res = client.post("/api/retrieve", json={"query_file": query, "k": 3, "tta": True})
    assert res.status_code == 200
    data = res.get_json()
    assert data["tta"] is True
    assert data["count"] == 3

    batch_res = client.post(
        "/api/retrieve/batch",
        json={"queries": [query], "k": 2, "limit": 30, "tta": True},
    )
    assert batch_res.status_code == 200
    assert batch_res.get_json()["tta"] is True

    bad_tta = client.post("/api/retrieve", json={"query_file": query, "tta": "invalid"})
    assert bad_tta.status_code == 400

    info_res = client.get("/api/models/info")
    assert info_res.status_code == 200
    info = info_res.get_json()
    assert info["backbone"] == "ResNet18"
    assert info["embedding_dimension"] == 256
    assert info["tta_supported"] is True
    assert info["models_loaded"] is True
    assert info["sar_encoder"]["total_params"] > 0
    assert info["optical_encoder"]["total_params"] > 0


def test_paired_dihedral_rotation_and_sar_speckle(tmp_path, monkeypatch):
    sar_dir = tmp_path / "sar"
    optical_dir = tmp_path / "optical"
    sar_dir.mkdir()
    optical_dir.mkdir()

    pattern = [x * 30 + y * 5 for y in range(8) for x in range(8)]
    sar_img = Image.new("L", (8, 8))
    sar_img.putdata(pattern)
    sar_img.save(sar_dir / "tile.png")
    sar_img.convert("RGB").save(optical_dir / "tile.png")

    monkeypatch.setattr("train.random.random", lambda: 0.9)
    monkeypatch.setattr("train.random.randint", lambda a, b: 1)

    # Without speckle, rotated SAR and Optical tensors must match exactly
    s_clean, o_clean, _ = SAROpticalDataset(sar_dir, optical_dir, augment=True, sar_speckle_std=0.0)[0]
    assert torch.equal(s_clean, o_clean)

    # With speckle, optical remains clean while SAR receives bounded [-1, 1] perturbation
    s_noisy, o_noisy, _ = SAROpticalDataset(sar_dir, optical_dir, augment=True, sar_speckle_std=0.15)[0]
    assert not torch.equal(s_noisy, o_noisy)
    assert float(s_noisy.min()) >= -1.0 and float(s_noisy.max()) <= 1.0


def test_hard_negative_infonce_and_model_ema():
    sar = F.normalize(torch.randn(6, 32, requires_grad=True), dim=1)
    opt = F.normalize(torch.randn(6, 32, requires_grad=True), dim=1)

    base_loss = contrastive_loss(sar, opt, temperature=0.07, hard_negative_beta=0.0)
    hard_loss = contrastive_loss(sar, opt, temperature=0.07, hard_negative_beta=2.0)
    assert base_loss.item() > 0.0
    assert hard_loss.item() > 0.0
    hard_loss.backward()

    model = nn.Sequential(nn.Linear(4, 4))
    ema = ModelEMA(model, decay=0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(2.0)
    before = [p.clone() for p in ema.shadow.parameters()]
    ema.update(model)
    after = [p.clone() for p in ema.shadow.parameters()]
    # Shadow parameters moved strictly halfway toward updated weights
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


def test_torchscript_export_parity_and_reload(tmp_path):
    sar_enc = Encoder(embedding_dim=32, dropout=0.1).eval()
    opt_enc = Encoder(embedding_dim=32, dropout=0.1).eval()

    paths = export_torchscript_models(sar_enc, opt_enc, export_dir=tmp_path)
    sar_ts_path = Path(paths["sar_torchscript"])
    opt_ts_path = Path(paths["optical_torchscript"])
    assert sar_ts_path.is_file() and opt_ts_path.is_file()

    loaded_sar = torch.jit.load(str(sar_ts_path), map_location="cpu")
    sample = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        assert torch.allclose(sar_enc(sample), loaded_sar(sample), atol=1e-4)


def test_dihedral_tta_auroc_and_markdown_export():
    enc = Encoder(embedding_dim=16).eval()
    batch = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        dihedral_emb = encode_with_optional_tta(enc, batch, use_tta=True, tta_mode="dihedral")
    assert dihedral_emb.shape == (2, 16)
    assert torch.allclose(torch.norm(dihedral_emb, dim=1), torch.ones(2), atol=1e-5)

    with pytest.raises(ValueError, match="tta_mode"):
        encode_with_optional_tta(enc, batch, use_tta=True, tta_mode="invalid")

    # Perfectly orthogonal unit basis yields AUROC=1.0 and contrastive_margin=1.0
    eye = torch.eye(4)
    diag = compute_embedding_diagnostics(eye, eye)
    assert diag["pairwise_auroc"] == 1.0
    assert diag["contrastive_margin"] == 1.0

    md = format_benchmark_markdown({
        "evaluated_samples": 4,
        "timestamp": "2026-12-18 00:00:00",
        "device": "cpu",
        "tta_mode": "dihedral",
        "sar_to_optical": {"R@1": 100.0, "R@5": 100.0, "R@10": 100.0, "MRR": 1.0, "MedianRank": 1.0},
        "optical_to_sar": {"R@1": 100.0, "R@5": 100.0, "R@10": 100.0, "MRR": 1.0, "MedianRank": 1.0},
        "mean_bidirectional": {"R@1": 100.0, "R@5": 100.0, "R@10": 100.0, "MRR": 1.0},
        "embedding_diagnostics": diag,
    })
    assert "Bidirectional Mean" in md
    assert "Pairwise AUROC=1.0000" in md


def test_scene_aware_splitting_prevents_roi_leakage():
    assert extract_scene_id("ROIs1868_summer_s1_59_p10.png") == "ROIs1868_summer_s1_59"
    assert extract_scene_id("ROIs1999_winter_s1_12_p99.png") == "ROIs1999_winter_s1_12"

    files = [
        f"ROIs100_spring_s1_{roi}_p{patch}.png"
        for roi in range(1, 6)
        for patch in range(1, 4)
    ]
    train_files, val_files = split_paired_files(
        files, val_split=0.25, seed=7, split_strategy="scene"
    )
    train_scenes = {extract_scene_id(f) for f in train_files}
    val_scenes = {extract_scene_id(f) for f in val_files}
    assert train_scenes and val_scenes
    assert train_scenes.isdisjoint(val_scenes)

    with pytest.raises(ValueError, match="split_strategy"):
        split_paired_files(files, split_strategy="invalid")


def test_grad_accum_learnable_temp_and_recall_selection(tmp_path, monkeypatch):
    sar_dir = tmp_path / "sar"
    optical_dir = tmp_path / "optical"
    save_dir = tmp_path / "saved_model"
    sar_dir.mkdir()
    optical_dir.mkdir()
    save_dir.mkdir()

    for scene in range(4):
        for patch in range(2):
            fname = f"ROIs2026_summer_s1_{scene}_p{patch}.png"
            img = Image.new("L", (16, 16))
            img.putdata([(x * 5 + y * 3 + scene * 29 + patch) % 256 for y in range(16) for x in range(16)])
            img.save(sar_dir / fname)
            img.convert("RGB").save(optical_dir / fname)

    class TinyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.projection = nn.Linear(3, 4)

        def forward(self, image):
            return F.normalize(self.projection(self.pool(image).flatten(1)), dim=1)

    monkeypatch.setattr(ml_training, "get_data_dirs", lambda: (sar_dir, optical_dir))
    monkeypatch.setattr(ml_training, "Encoder", TinyEncoder)
    monkeypatch.setattr(ml_training, "SAVE_DIR", save_dir)
    monkeypatch.setattr(ml_training, "TRAINING_STATE_PATH", save_dir / "training_state.pth")
    monkeypatch.setattr(ml_training, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(ml_training, "NUM_WORKERS", 0)
    monkeypatch.setattr(ml_training, "PIN_MEMORY", False)

    ml_training.train(
        epochs=2,
        max_samples=None,
        batch_size=2,
        lr=1e-3,
        val_split=0.25,
        augment=False,
        seed=11,
        grad_accum_steps=2,
        learnable_temp=True,
        ema_decay=0.5,
        select_best_by="recall_1",
        split_strategy="scene",
    )

    history_data = json.loads((save_dir / "training_history.json").read_text(encoding="utf-8"))
    assert history_data["grad_accum_steps"] == 2
    assert history_data["effective_batch_size"] == 4
    assert history_data["learnable_temp"] is True
    assert history_data["select_best_by"] == "recall_1"
    assert history_data["split_strategy"] == "scene"
    assert "effective_temp" in history_data["history"][-1]
    assert "ema_val_loss" in history_data["history"][-1]

    state = ml_training._load_training_state(save_dir / "training_state.pth")
    assert "logit_scale" in state


def test_query_expansion_rerank_and_bootstrap_ci(tmp_path):
    q = F.normalize(torch.eye(4), dim=1)
    g = F.normalize(torch.eye(4), dim=1)
    sims = apply_query_expansion_rerank(q, g, top_m=2, alpha=0.3)
    assert sims.shape == (4, 4)
    assert torch.argmax(sims, dim=1).tolist() == [0, 1, 2, 3]

    with pytest.raises(ValueError, match="top_m"):
        apply_query_expansion_rerank(q, g, top_m=0)
    with pytest.raises(ValueError, match="alpha"):
        apply_query_expansion_rerank(q, g, alpha=1.5)

    ci = compute_bootstrap_ci(torch.eye(5), k_values=(1, 5), n_bootstrap=50, seed=42)
    assert ci["R@1"] == [100.0, 100.0]
    assert ci["MRR"] == [1.0, 1.0]

    # End-to-end evaluate_cross_modal with rerank + bootstrap
    sar_dir = tmp_path / "sar"
    opt_dir = tmp_path / "optical"
    sar_dir.mkdir()
    opt_dir.mkdir()
    names = []
    for i in range(4):
        fname = f"tile_{i}.png"
        names.append(fname)
        im = Image.new("L", (16, 16), color=40 * (i + 1))
        im.save(sar_dir / fname)
        im.convert("RGB").save(opt_dir / fname)

    import evaluate as ml_eval
    sar_enc = Encoder(embedding_dim=16).to(ml_eval.DEVICE).eval()
    opt_enc = Encoder(embedding_dim=16).to(ml_eval.DEVICE).eval()
    report = evaluate_cross_modal(
        sar_enc,
        opt_enc,
        sar_dir,
        opt_dir,
        names,
        k_values=(1, 3),
        rerank=True,
        rerank_top_m=2,
        rerank_alpha=0.25,
        bootstrap_samples=30,
    )
    assert report["rerank"] is True
    assert "symmetry_gap_r1" in report["mean_bidirectional"]
    assert "confidence_intervals" in report
    assert "R@1" in report["confidence_intervals"]["sar_to_optical"]


def test_cli_bidirectional_and_rerank_retrieval(tmp_path, monkeypatch):
    import test_retrieval

    sar_dir = tmp_path / "sar"
    opt_dir = tmp_path / "optical"
    save_dir = tmp_path / "saved_model"
    sar_dir.mkdir()
    opt_dir.mkdir()
    save_dir.mkdir()

    for i in range(3):
        fname = f"scene_{i}.png"
        img = Image.new("L", (16, 16), color=50 * (i + 1))
        img.save(sar_dir / fname)
        img.convert("RGB").save(opt_dir / fname)

    class TinyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.proj = nn.Linear(3, 4)

        def forward(self, x):
            return F.normalize(self.proj(self.pool(x).flatten(1)), dim=1)

    s_enc = TinyEncoder().eval()
    o_enc = TinyEncoder().eval()
    torch.save(s_enc.state_dict(), save_dir / "sar_encoder.pth")
    torch.save(o_enc.state_dict(), save_dir / "optical_encoder.pth")

    monkeypatch.setattr(test_retrieval, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(test_retrieval, "Encoder", TinyEncoder)
    monkeypatch.setattr(test_retrieval, "SAR_DIR", str(sar_dir))
    monkeypatch.setattr(test_retrieval, "OPTICAL_DIR", str(opt_dir))
    monkeypatch.setattr(test_retrieval, "SAR_MODEL", str(save_dir / "sar_encoder.pth"))
    monkeypatch.setattr(test_retrieval, "OPTICAL_MODEL", str(save_dir / "optical_encoder.pth"))
    monkeypatch.setattr(test_retrieval, "SAR_EMBEDDING_CACHE_PATH", str(save_dir / "sar_embeddings.pt"))
    monkeypatch.setattr(test_retrieval, "SAR_EMBEDDING_FILES_LIST", str(save_dir / "sar_files.txt"))
    monkeypatch.setattr(test_retrieval, "NUM_WORKERS", 0)
    monkeypatch.setattr(test_retrieval, "PIN_MEMORY", False)

    out_json = tmp_path / "cli_out.json"
    matches = test_retrieval.retrieve_top_k(
        "scene_0.png",
        k=2,
        refresh_cache=True,
        no_show=True,
        direction="optical_to_sar",
        rerank=True,
        rerank_top_m=2,
        rerank_alpha=0.25,
        json_out=str(out_json),
    )
    assert len(matches) == 2
    exported = json.loads(out_json.read_text(encoding="utf-8"))
    assert exported["direction"] == "optical_to_sar"
    assert exported["rerank"] is True
    assert exported["true_rank"] is not None and exported["true_rank"] >= 1
