import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from train import Encoder, get_data_dirs, get_device

DEVICE = get_device()
PROJECT_DIR = Path(__file__).resolve().parent
SAVE_DIR = PROJECT_DIR / "saved_model"

TRANSFORM_SAR = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

TRANSFORM_OPTICAL = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


def load_model_weights(model: torch.nn.Module, path: Path) -> None:
    try:
        state_dict = torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state_dict)


def compute_retrieval_metrics_from_sims(
    sim_matrix: torch.Tensor,
    k_values: tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    """Compute Recall@K, MRR, Mean Rank, and Median Rank from an (N, N) cosine similarity matrix.

    Row i is the query; ground truth is column index i.
    """
    if sim_matrix.ndim != 2 or sim_matrix.size(0) != sim_matrix.size(1):
        raise ValueError("sim_matrix must be a square 2D tensor.")
    if not torch.isfinite(sim_matrix).all():
        raise ValueError("sim_matrix must contain only finite values.")
    if any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in k_values):
        raise ValueError("k_values must contain positive integers.")

    num_queries = sim_matrix.size(0)
    if num_queries == 0:
        return {}

    # Sort each row in descending similarity
    sorted_indices = torch.argsort(sim_matrix, dim=1, descending=True)
    targets = torch.arange(num_queries, device=sim_matrix.device).unsqueeze(1)

    # Find the 1-based rank of the target in each row
    ranks = (sorted_indices == targets).nonzero(as_tuple=False)[:, 1] + 1
    ranks_float = ranks.float()

    metrics: dict[str, Any] = {}
    for k in k_values:
        recall_k = float((ranks_float <= k).float().mean().item()) * 100.0
        metrics[f"R@{k}"] = round(recall_k, 2)

    mrr = float((1.0 / ranks_float).mean().item())
    mean_rank = float(ranks_float.mean().item())
    median_rank = float(torch.median(ranks_float).item())

    metrics["MRR"] = round(mrr, 4)
    metrics["mAP"] = round(mrr, 4)  # For single ground-truth retrieval, AP equals reciprocal rank
    metrics["MeanRank"] = round(mean_rank, 2)
    metrics["MedianRank"] = round(median_rank, 1)
    metrics["TotalQueries"] = num_queries

    return metrics


def _compute_uniformity(embeddings: torch.Tensor, t: float = 2.0) -> float:
    """Wang & Isola (2020) hyperspherical uniformity: log E[exp(-t ||u - v||^2)] over i != j."""
    n = embeddings.size(0)
    if n < 2:
        return 0.0
    sq_dists = torch.pdist(embeddings, p=2).pow(2)
    return float(torch.log(torch.exp(-t * sq_dists).mean()).item())


def compute_embedding_diagnostics(
    sar_embeddings: torch.Tensor,
    optical_embeddings: torch.Tensor,
) -> dict[str, float]:
    """Compute contrastive representation quality diagnostics (alignment, uniformity, margin)."""
    n = sar_embeddings.size(0)
    if n == 0:
        return {}

    sar_norm = F.normalize(sar_embeddings.float(), dim=1)
    opt_norm = F.normalize(optical_embeddings.float(), dim=1)

    sims = torch.matmul(sar_norm, opt_norm.T)
    pos_sims = torch.diag(sims)
    pos_mean = float(pos_sims.mean().item())

    if n > 1:
        mask = ~torch.eye(n, dtype=torch.bool, device=sims.device)
        neg_sims = sims[mask]
        neg_mean = float(neg_sims.mean().item())
        pos_std = float(pos_sims.std(unbiased=False).item())
        neg_std = float(neg_sims.std(unbiased=False).item())
        # Compute exact or subsampled Mann-Whitney pairwise AUROC cleanly in PyTorch
        neg_sample = neg_sims[:4096] if neg_sims.numel() > 4096 else neg_sims
        diff = pos_sims.unsqueeze(1) - neg_sample.unsqueeze(0)
        auroc = float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item())
    else:
        neg_mean = 0.0
        pos_std = 0.0
        neg_std = 0.0
        auroc = 0.5

    alignment_l2 = float((sar_norm - opt_norm).pow(2).sum(dim=1).mean().item())

    return {
        "positive_mean_cosine": round(pos_mean, 4),
        "positive_std_cosine": round(pos_std, 4),
        "negative_mean_cosine": round(neg_mean, 4),
        "negative_std_cosine": round(neg_std, 4),
        "contrastive_margin": round(pos_mean - neg_mean, 4),
        "pairwise_auroc": round(auroc, 4),
        "alignment_l2": round(alignment_l2, 4),
        "sar_uniformity": round(_compute_uniformity(sar_norm), 4),
        "optical_uniformity": round(_compute_uniformity(opt_norm), 4),
    }


def apply_query_expansion_rerank(
    query_embeddings: torch.Tensor,
    gallery_embeddings: torch.Tensor,
    top_m: int = 3,
    alpha: float = 0.3,
    scale: float = 10.0,
) -> torch.Tensor:
    """Blend each normalized query with softmax-weighted top-m gallery matches and re-score."""
    if top_m < 1:
        raise ValueError("top_m must be at least 1.")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0.0, 1.0].")

    q_norm = F.normalize(query_embeddings.float(), dim=1)
    g_norm = F.normalize(gallery_embeddings.float(), dim=1)
    base_sims = torch.matmul(q_norm, g_norm.T)

    if g_norm.size(0) < 2 or alpha == 0.0:
        return base_sims

    eff_m = min(top_m, g_norm.size(0))
    init_scores, init_indices = torch.topk(base_sims, k=eff_m, dim=1)
    weights = F.softmax(init_scores * scale, dim=1)  # (Q, eff_m)
    neighbors = g_norm[init_indices]  # (Q, eff_m, D)
    neighbor_vec = torch.bmm(weights.unsqueeze(1), neighbors).squeeze(1)  # (Q, D)
    expanded = F.normalize((1.0 - alpha) * q_norm + alpha * neighbor_vec, dim=1)
    return torch.matmul(expanded, g_norm.T)


def compute_bootstrap_ci(
    sim_matrix: torch.Tensor,
    k_values: tuple[int, ...] = (1, 5, 10),
    n_bootstrap: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute vectorized non-parametric bootstrap confidence intervals for Recall@K and MRR."""
    if sim_matrix.ndim != 2 or sim_matrix.size(0) != sim_matrix.size(1):
        raise ValueError("sim_matrix must be a square 2D tensor.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least 1.")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must be strictly between 0.0 and 1.0.")

    n = sim_matrix.size(0)
    if n == 0:
        return {}

    sorted_indices = torch.argsort(sim_matrix.detach().cpu(), dim=1, descending=True)
    targets = torch.arange(n).unsqueeze(1)
    ranks = (sorted_indices == targets).nonzero(as_tuple=False)[:, 1].float() + 1.0

    gen = torch.Generator(device="cpu").manual_seed(seed)
    boot_idx = torch.randint(0, n, (n_bootstrap, n), generator=gen)
    boot_ranks = ranks[boot_idx]

    alpha_half = (1.0 - ci) / 2.0
    low_q = alpha_half
    high_q = 1.0 - alpha_half

    intervals: dict[str, list[float]] = {}
    for k in k_values:
        r_samples = (boot_ranks <= k).float().mean(dim=1) * 100.0
        intervals[f"R@{k}"] = [
            round(float(torch.quantile(r_samples, low_q).item()), 2),
            round(float(torch.quantile(r_samples, high_q).item()), 2),
        ]

    mrr_samples = (1.0 / boot_ranks).mean(dim=1)
    intervals["MRR"] = [
        round(float(torch.quantile(mrr_samples, low_q).item()), 4),
        round(float(torch.quantile(mrr_samples, high_q).item()), 4),
    ]
    return intervals


def encode_with_optional_tta(
    encoder: Encoder,
    batch_tensor: torch.Tensor,
    use_tta: bool = False,
    tta_mode: str = "flip",
) -> torch.Tensor:
    """Encode image batch with optional 2-view flip or 4-view dihedral TTA."""
    emb = encoder(batch_tensor)
    if not use_tta and tta_mode != "dihedral":
        return emb

    mode = tta_mode.strip().lower() if tta_mode else "flip"
    if mode not in {"flip", "dihedral"}:
        raise ValueError("tta_mode must be 'flip' or 'dihedral'.")

    views = [
        emb,
        encoder(torch.flip(batch_tensor, dims=[3])),
    ]
    if mode == "dihedral":
        views.append(encoder(torch.flip(batch_tensor, dims=[2])))
        views.append(encoder(torch.rot90(batch_tensor, k=1, dims=(2, 3))))

    return F.normalize(torch.stack(views, dim=0).mean(dim=0), dim=1)


def find_hardest_queries(
    sim_matrix: torch.Tensor,
    files: list[str],
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Identify queries with the worst ground-truth rank for failure analysis."""
    n = sim_matrix.size(0)
    if n == 0 or not files:
        return []

    sorted_indices = torch.argsort(sim_matrix, dim=1, descending=True)
    targets = torch.arange(n, device=sim_matrix.device).unsqueeze(1)
    ranks = (sorted_indices == targets).nonzero(as_tuple=False)[:, 1] + 1

    count = min(top_n, n)
    worst_ranks, worst_indices = torch.topk(ranks, k=count, largest=True)

    hardest: list[dict[str, Any]] = []
    for rank_val, q_idx in zip(worst_ranks.tolist(), worst_indices.tolist()):
        top1_idx = int(sorted_indices[q_idx, 0].item())
        hardest.append({
            "query": files[q_idx],
            "true_rank": int(rank_val),
            "true_score": round(float(sim_matrix[q_idx, q_idx].item()), 4),
            "top1_predicted": files[top1_idx],
            "top1_score": round(float(sim_matrix[q_idx, top1_idx].item()), 4),
        })
    return hardest


def evaluate_cross_modal(
    sar_encoder: Encoder,
    optical_encoder: Encoder,
    sar_dir: Path,
    optical_dir: Path,
    files: list[str],
    batch_size: int = 32,
    k_values: tuple[int, ...] = (1, 5, 10),
    use_tta: bool = False,
    tta_mode: str = "flip",
    rerank: bool = False,
    rerank_top_m: int = 3,
    rerank_alpha: float = 0.3,
    bootstrap_samples: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Encode all paired images and evaluate both SAR->Optical and Optical->SAR cross-modal performance."""
    sar_encoder.eval()
    optical_encoder.eval()

    all_sar_emb: list[torch.Tensor] = []
    all_opt_emb: list[torch.Tensor] = []

    started_at = time.perf_counter()

    with torch.inference_mode():
        for i in range(0, len(files), batch_size):
            batch_files = files[i : i + batch_size]

            sar_tensors = []
            opt_tensors = []
            for f in batch_files:
                with Image.open(sar_dir / f) as img:
                    sar_tensors.append(TRANSFORM_SAR(img.convert("L")))
                with Image.open(optical_dir / f) as img:
                    opt_tensors.append(TRANSFORM_OPTICAL(img.convert("RGB")))

            sar_batch = torch.stack(sar_tensors).to(DEVICE)
            opt_batch = torch.stack(opt_tensors).to(DEVICE)

            all_sar_emb.append(
                encode_with_optional_tta(sar_encoder, sar_batch, use_tta=use_tta, tta_mode=tta_mode).cpu()
            )
            all_opt_emb.append(
                encode_with_optional_tta(optical_encoder, opt_batch, use_tta=use_tta, tta_mode=tta_mode).cpu()
            )

    sar_embeddings = torch.cat(all_sar_emb, dim=0)  # (N, D)
    opt_embeddings = torch.cat(all_opt_emb, dim=0)  # (N, D)

    if rerank:
        sims_s2o = apply_query_expansion_rerank(
            sar_embeddings, opt_embeddings, top_m=rerank_top_m, alpha=rerank_alpha
        )
        sims_o2s = apply_query_expansion_rerank(
            opt_embeddings, sar_embeddings, top_m=rerank_top_m, alpha=rerank_alpha
        )
    else:
        sims_s2o = torch.matmul(sar_embeddings, opt_embeddings.T)
        sims_o2s = sims_s2o.T

    sar_to_optical = compute_retrieval_metrics_from_sims(sims_s2o, k_values=k_values)
    optical_to_sar = compute_retrieval_metrics_from_sims(sims_o2s, k_values=k_values)
    diagnostics = compute_embedding_diagnostics(sar_embeddings, opt_embeddings)
    hardest_queries = find_hardest_queries(sims_s2o, files, top_n=5)

    # Compute overall mean metrics
    mean_metrics: dict[str, Any] = {}
    for k in k_values:
        mean_metrics[f"R@{k}"] = round((sar_to_optical[f"R@{k}"] + optical_to_sar[f"R@{k}"]) / 2.0, 2)
    mean_metrics["MRR"] = round((sar_to_optical["MRR"] + optical_to_sar["MRR"]) / 2.0, 4)
    mean_metrics["mAP"] = round((sar_to_optical["mAP"] + optical_to_sar["mAP"]) / 2.0, 4)
    mean_metrics["symmetry_gap_r1"] = round(abs(sar_to_optical["R@1"] - optical_to_sar["R@1"]), 2)

    elapsed_sec = round(time.perf_counter() - started_at, 2)

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "evaluated_samples": len(files),
        "device": DEVICE.type,
        "use_tta": use_tta or tta_mode == "dihedral",
        "tta_mode": tta_mode if (use_tta or tta_mode == "dihedral") else "none",
        "rerank": rerank,
        "rerank_top_m": rerank_top_m if rerank else None,
        "rerank_alpha": rerank_alpha if rerank else None,
        "elapsed_sec": elapsed_sec,
        "sar_to_optical": sar_to_optical,
        "optical_to_sar": optical_to_sar,
        "mean_bidirectional": mean_metrics,
        "embedding_diagnostics": diagnostics,
        "hardest_queries": hardest_queries,
    }
    if bootstrap_samples > 0:
        report["confidence_intervals"] = {
            "bootstrap_samples": bootstrap_samples,
            "sar_to_optical": compute_bootstrap_ci(
                sims_s2o, k_values=k_values, n_bootstrap=bootstrap_samples, seed=seed
            ),
            "optical_to_sar": compute_bootstrap_ci(
                sims_o2s, k_values=k_values, n_bootstrap=bootstrap_samples, seed=seed
            ),
        }
    return report


def format_benchmark_markdown(report: dict[str, Any]) -> str:
    """Format an evaluation report dictionary into a GitHub-flavored Markdown summary."""
    s2o = report.get("sar_to_optical", {})
    o2s = report.get("optical_to_sar", {})
    mean = report.get("mean_bidirectional", {})
    diag = report.get("embedding_diagnostics", {})

    lines = [
        f"## GeoSat Cross-Modal Retrieval Benchmark (N={report.get('evaluated_samples', 0)})",
        f"- **Timestamp**: {report.get('timestamp', '—')} | **Device**: `{report.get('device', 'cpu')}` | **TTA**: `{report.get('tta_mode', 'none')}` | **Rerank**: `{report.get('rerank', False)}`",
        "",
        "| Direction | R@1 | R@5 | R@10 | MRR | MedR |",
        "|---|---|---|---|---|---|",
        f"| SAR -> Optical | {s2o.get('R@1', 0):.1f}% | {s2o.get('R@5', 0):.1f}% | {s2o.get('R@10', 0):.1f}% | {s2o.get('MRR', 0):.4f} | {s2o.get('MedianRank', 0):.1f} |",
        f"| Optical -> SAR | {o2s.get('R@1', 0):.1f}% | {o2s.get('R@5', 0):.1f}% | {o2s.get('R@10', 0):.1f}% | {o2s.get('MRR', 0):.4f} | {o2s.get('MedianRank', 0):.1f} |",
        f"| **Bidirectional Mean** | **{mean.get('R@1', 0):.1f}%** | **{mean.get('R@5', 0):.1f}%** | **{mean.get('R@10', 0):.1f}%** | **{mean.get('MRR', 0):.4f}** | — |",
    ]
    ci = report.get("confidence_intervals")
    if ci and "sar_to_optical" in ci:
        s2o_r1 = ci["sar_to_optical"].get("R@1")
        if s2o_r1:
            lines.append(f"- **95% Bootstrap CI (S2O R@1, B={ci.get('bootstrap_samples', 0)})**: `[{s2o_r1[0]:.2f}%, {s2o_r1[1]:.2f}%]`")
    if diag:
        lines.extend([
            "",
            f"- **Diagnostics**: PosCos={diag.get('positive_mean_cosine', 0):.4f} (±{diag.get('positive_std_cosine', 0):.4f}), "
            f"NegCos={diag.get('negative_mean_cosine', 0):.4f}, Margin={diag.get('contrastive_margin', 0):.4f}, "
            f"Pairwise AUROC={diag.get('pairwise_auroc', 0.5):.4f}",
        ])
    return "\n".join(lines) + "\n"


def _select_eval_checkpoints(use_best: bool = False, use_ema: bool = False) -> tuple[Path, Path]:
    if use_ema and (SAVE_DIR / "ema_sar_encoder.pth").exists() and (SAVE_DIR / "ema_optical_encoder.pth").exists():
        return SAVE_DIR / "ema_sar_encoder.pth", SAVE_DIR / "ema_optical_encoder.pth"
    if use_best and (SAVE_DIR / "best_sar_encoder.pth").exists() and (SAVE_DIR / "best_optical_encoder.pth").exists():
        return SAVE_DIR / "best_sar_encoder.pth", SAVE_DIR / "best_optical_encoder.pth"
    return SAVE_DIR / "sar_encoder.pth", SAVE_DIR / "optical_encoder.pth"


def run_evaluation(
    limit: int | None = None,
    use_best: bool = False,
    k_values: tuple[int, ...] = (1, 5, 10),
    save_json: Path | None = None,
    use_tta: bool = False,
    tta_mode: str = "flip",
    use_ema: bool = False,
    export_md: Path | None = None,
    rerank: bool = False,
    rerank_top_m: int = 3,
    rerank_alpha: float = 0.3,
    bootstrap_samples: int = 0,
) -> dict[str, Any]:
    sar_dir, optical_dir = get_data_dirs()

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    sar_files = sorted(
        p.name for p in sar_dir.iterdir()
        if p.is_file() and p.suffix.lower() in valid_extensions
    )
    optical_files = sorted(
        p.name for p in optical_dir.iterdir()
        if p.is_file() and p.suffix.lower() in valid_extensions
    )
    common_files = sorted(list(set(sar_files).intersection(optical_files)))

    if not common_files:
        raise RuntimeError("No paired evaluation images found.")
    if limit is not None:
        common_files = common_files[:limit]

    # Select model checkpoints
    sar_ckpt, opt_ckpt = _select_eval_checkpoints(use_best=use_best, use_ema=use_ema)

    if not sar_ckpt.exists() or not opt_ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoints not found: {sar_ckpt} or {opt_ckpt}. Train model first."
        )

    print(f"Loading SAR model: {sar_ckpt.name}")
    print(f"Loading Optical model: {opt_ckpt.name}")

    sar_encoder = Encoder().to(DEVICE)
    optical_encoder = Encoder().to(DEVICE)
    load_model_weights(sar_encoder, sar_ckpt)
    load_model_weights(optical_encoder, opt_ckpt)

    effective_tta = use_tta or tta_mode == "dihedral"
    print(
        f"Evaluating {len(common_files)} cross-modal pairs on {DEVICE.type} "
        f"(TTA={tta_mode if effective_tta else 'off'}, rerank={'on' if rerank else 'off'})..."
    )
    report = evaluate_cross_modal(
        sar_encoder,
        optical_encoder,
        sar_dir,
        optical_dir,
        common_files,
        k_values=k_values,
        use_tta=effective_tta,
        tta_mode=tta_mode,
        rerank=rerank,
        rerank_top_m=rerank_top_m,
        rerank_alpha=rerank_alpha,
        bootstrap_samples=bootstrap_samples,
    )

    s2o = report["sar_to_optical"]
    o2s = report["optical_to_sar"]
    mean = report["mean_bidirectional"]

    print("\n" + "=" * 50)
    print(f"  GeoSat Cross-Modal Retrieval Benchmark (N={len(common_files)})")
    print("=" * 50)
    print(" Direction       | R@1    | R@5    | R@10   | MRR    | MedR")
    print("-" * 50)
    print(f" SAR -> Optical  | {s2o.get('R@1', 0):>5.1f}% | {s2o.get('R@5', 0):>5.1f}% | {s2o.get('R@10', 0):>5.1f}% | {s2o.get('MRR', 0):>6.4f} | {s2o.get('MedianRank', 0):>4.1f}")
    print(f" Optical -> SAR  | {o2s.get('R@1', 0):>5.1f}% | {o2s.get('R@5', 0):>5.1f}% | {o2s.get('R@10', 0):>5.1f}% | {o2s.get('MRR', 0):>6.4f} | {o2s.get('MedianRank', 0):>4.1f}")
    print("-" * 50)
    print(f" Bidirectional   | {mean.get('R@1', 0):>5.1f}% | {mean.get('R@5', 0):>5.1f}% | {mean.get('R@10', 0):>5.1f}% | {mean.get('MRR', 0):>6.4f} |  —  ")
    print("=" * 50)
    diag = report.get("embedding_diagnostics", {})
    if diag:
        print(
            f" Diagnostics: PosCos={diag.get('positive_mean_cosine', 0):.4f}, "
            f"NegCos={diag.get('negative_mean_cosine', 0):.4f}, "
            f"Margin={diag.get('contrastive_margin', 0):.4f}, "
            f"AUROC={diag.get('pairwise_auroc', 0.5):.4f}, "
            f"Uniformity(SAR/Opt)={diag.get('sar_uniformity', 0):.3f}/{diag.get('optical_uniformity', 0):.3f}"
        )

    target_json = save_json or (SAVE_DIR / "evaluation_report.json")
    target_json.parent.mkdir(parents=True, exist_ok=True)
    with open(target_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Benchmark results saved to: {target_json}")

    if export_md is not None:
        export_md.parent.mkdir(parents=True, exist_ok=True)
        export_md.write_text(format_benchmark_markdown(report), encoding="utf-8")
        print(f"Markdown report exported to: {export_md}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GeoSat Cross-Modal Retrieval.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of evaluation images")
    parser.add_argument("--use-best", action="store_true", help="Use best_*.pth checkpoint if available")
    parser.add_argument("--use-ema", action="store_true", help="Use ema_*.pth shadow checkpoint if available")
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 5, 10], help="Recall@K cutoffs")
    parser.add_argument("--save-json", type=Path, default=None, help="Output JSON benchmark path")
    parser.add_argument("--export-md", type=Path, default=None, help="Export formatted Markdown benchmark summary")
    parser.add_argument("--tta", action="store_true", help="Enable Test-Time Augmentation")
    parser.add_argument("--tta-mode", choices=["flip", "dihedral"], default="flip", help="TTA augmentation strategy")
    parser.add_argument("--rerank", action="store_true", help="Apply softmax neighbor query-expansion re-ranking")
    parser.add_argument("--rerank-top-m", type=int, default=3, help="Top-M neighbors used for query expansion")
    parser.add_argument("--rerank-alpha", type=float, default=0.3, help="Neighbor blend weight in [0, 1]")
    parser.add_argument("--bootstrap", type=int, default=0, help="Bootstrap resamples for 95% confidence intervals (0 disables)")
    args = parser.parse_args()

    run_evaluation(
        limit=args.limit,
        use_best=args.use_best,
        k_values=tuple(args.k_values),
        save_json=args.save_json,
        use_tta=args.tta,
        tta_mode=args.tta_mode,
        use_ema=args.use_ema,
        export_md=args.export_md,
        rerank=args.rerank,
        rerank_top_m=args.rerank_top_m,
        rerank_alpha=args.rerank_alpha,
        bootstrap_samples=args.bootstrap,
    )
