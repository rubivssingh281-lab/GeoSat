import argparse
import copy
import json
import math
import os
import random
import re
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
SAVE_DIR = PROJECT_DIR / "saved_model"
TRAINING_STATE_PATH = SAVE_DIR / "training_state.pth"


def get_device() -> torch.device:
    """Return cuda device if functional for this architecture; fallback to cpu gracefully."""
    if os.environ.get("GEOSAT_FORCE_CPU", "").strip().lower() in {"1", "true", "yes"}:
        return torch.device("cpu")
    if torch.cuda.is_available():
        try:
            probe = torch.zeros(1, device="cuda")
            _ = probe + probe
            return torch.device("cuda")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _atomic_torch_save(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(value, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_training_state(path: Path) -> dict[str, object]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict) or state.get("format_version") != 1:
        raise ValueError(f"Unsupported or invalid training state checkpoint: {path}")
    return state


DEVICE = get_device()

USE_CPU_FALLBACK = DEVICE.type == "cpu"
DEFAULT_EPOCHS = 10 if not USE_CPU_FALLBACK else 3
BATCH_SIZE = 64 if not USE_CPU_FALLBACK else 32
MAX_TRAIN_SAMPLES = None if not USE_CPU_FALLBACK else 2000
NUM_WORKERS = 4 if not USE_CPU_FALLBACK else 0
PIN_MEMORY = not USE_CPU_FALLBACK


def get_data_dirs() -> tuple[Path, Path]:
    sar_dir = DATA_DIR / "SAR"
    optical_dir = DATA_DIR / "Optical"
    paired_dir = DATA_DIR / "Paired_SAR_Optical_images"

    if sar_dir.is_dir() and optical_dir.is_dir():
        return sar_dir, optical_dir
    if paired_dir.is_dir():
        return paired_dir, paired_dir
    raise FileNotFoundError(
        "Dataset not found. Create data/SAR and data/Optical directories, "
        "or use data/Paired_SAR_Optical_images."
    )


class SAROpticalDataset(Dataset):
    """Paired SAR and Optical dataset with optional geometric & SAR speckle augmentation."""

    def __init__(
        self,
        sar_dir: Path | str,
        optical_dir: Path | str,
        files: list[str] | None = None,
        augment: bool = False,
        sar_speckle_std: float = 0.0,
    ):
        self.sar_dir = Path(sar_dir)
        self.optical_dir = Path(optical_dir)
        self.augment = augment
        self.sar_speckle_std = max(0.0, float(sar_speckle_std))

        if files is not None:
            self.files = sorted(files)
        else:
            valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
            sar_files = sorted(
                p.name for p in self.sar_dir.iterdir()
                if p.is_file() and p.suffix.lower() in valid_extensions
            )
            optical_files = sorted(
                p.name for p in self.optical_dir.iterdir()
                if p.is_file() and p.suffix.lower() in valid_extensions
            )
            self.files = sorted(list(set(sar_files).intersection(optical_files)))

        if len(self.files) == 0:
            raise RuntimeError(
                f"No paired image files found in {sar_dir} and {optical_dir}."
            )

        # Baseline transforms
        norm_mean = [0.5, 0.5, 0.5]
        norm_std = [0.5, 0.5, 0.5]

        sar_base_transforms: list[transforms.Transform] = [
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
        ]
        optical_base_transforms: list[transforms.Transform] = [
            transforms.Resize((224, 224)),
        ]

        sar_base_transforms.extend([
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
        ])
        optical_base_transforms.extend([
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
        ])

        self.transform_sar = transforms.Compose(sar_base_transforms)
        self.transform_optical = transforms.Compose(optical_base_transforms)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        filename = self.files[idx]
        sar_path = self.sar_dir / filename
        optical_path = self.optical_dir / filename

        with Image.open(sar_path) as img:
            sar_source = img.convert("L")
        with Image.open(optical_path) as img:
            optical_source = img.convert("RGB")

        if self.augment:
            if random.random() < 0.5:
                sar_source = sar_source.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                optical_source = optical_source.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                sar_source = sar_source.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                optical_source = optical_source.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            rot_step = random.randint(0, 3)
            if rot_step == 1:
                sar_source = sar_source.transpose(Image.Transpose.ROTATE_90)
                optical_source = optical_source.transpose(Image.Transpose.ROTATE_90)
            elif rot_step == 2:
                sar_source = sar_source.transpose(Image.Transpose.ROTATE_180)
                optical_source = optical_source.transpose(Image.Transpose.ROTATE_180)
            elif rot_step == 3:
                sar_source = sar_source.transpose(Image.Transpose.ROTATE_270)
                optical_source = optical_source.transpose(Image.Transpose.ROTATE_270)

        sar_img = self.transform_sar(sar_source)
        optical_img = self.transform_optical(optical_source)

        if self.augment and self.sar_speckle_std > 0.0:
            # Multiplicative speckle perturbation simulating radar coherence noise
            noise = 1.0 + torch.randn_like(sar_img) * self.sar_speckle_std
            sar_img = torch.clamp(sar_img * noise, -1.0, 1.0)

        return sar_img, optical_img, filename


def _build_resnet18_backbone(pretrained: bool = False) -> nn.Module:
    if pretrained:
        try:
            weights = models.ResNet18_Weights.DEFAULT
            return models.resnet18(weights=weights)
        except AttributeError:
            return models.resnet18(pretrained=True)
    try:
        return models.resnet18(weights=None)
    except TypeError:
        return models.resnet18(pretrained=False)


class Encoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 256,
        pretrained: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        base = _build_resnet18_backbone(pretrained=pretrained)
        in_features = base.fc.in_features
        base.fc = nn.Identity()

        self.backbone = base
        layers: list[nn.Module] = [
            nn.Linear(in_features, 512),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        layers.append(nn.Linear(512, embedding_dim))
        self.projector = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.projector(x)
        x = F.normalize(x, dim=1)
        return x


def _weighted_infonce_direction(
    sim_matrix: torch.Tensor,
    temperature: float,
    hard_negative_beta: float,
) -> torch.Tensor:
    n = sim_matrix.size(0)
    logits = sim_matrix / temperature
    if hard_negative_beta <= 0.0 or n <= 1:
        labels = torch.arange(n, device=logits.device)
        return F.cross_entropy(logits, labels)

    # Hard-negative reweighting (Robinson et al., 2021) in log-space for AMP stability
    neg_mask = ~torch.eye(n, dtype=torch.bool, device=logits.device)
    neg_inf = torch.finfo(logits.dtype).min

    log_weights = torch.full_like(logits, neg_inf)
    log_weights[neg_mask] = (hard_negative_beta * sim_matrix.detach())[neg_mask]

    weighted_neg_logits = torch.full_like(logits, neg_inf)
    weighted_neg_logits[neg_mask] = (logits + log_weights)[neg_mask]

    log_sum_weights = torch.logsumexp(log_weights, dim=1)
    log_weighted_neg = torch.logsumexp(weighted_neg_logits, dim=1)
    log_neg_term = math.log(n - 1) + log_weighted_neg - log_sum_weights

    pos_logits = torch.diag(logits)
    denom = torch.logaddexp(pos_logits, log_neg_term)
    return (denom - pos_logits).mean()


def contrastive_loss(
    sar_embed: torch.Tensor,
    optical_embed: torch.Tensor,
    temperature: float = 0.07,
    hard_negative_beta: float = 0.0,
) -> torch.Tensor:
    sims = torch.matmul(sar_embed, optical_embed.T)
    loss_sar_to_optical = _weighted_infonce_direction(sims, temperature, hard_negative_beta)
    loss_optical_to_sar = _weighted_infonce_direction(sims.T, temperature, hard_negative_beta)
    return (loss_sar_to_optical + loss_optical_to_sar) / 2


class ModelEMA:
    """Exponential Moving Average (EMA) shadow weights for smoother validation & inference."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        if not (0.0 < decay < 1.0):
            raise ValueError("EMA decay must be strictly between 0.0 and 1.0.")
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for param in self.shadow.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for key, ema_val in self.shadow.state_dict().items():
            model_val = msd[key].detach()
            if ema_val.dtype.is_floating_point:
                ema_val.mul_(self.decay).add_(model_val, alpha=1.0 - self.decay)
            else:
                ema_val.copy_(model_val)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow.state_dict()


def evaluate_validation(
    sar_encoder: Encoder,
    optical_encoder: Encoder,
    val_loader: DataLoader,
    temperature: float = 0.07,
) -> dict[str, float]:
    """Evaluate cross-modal loss and Recall@1 / Recall@5 on validation data."""
    sar_encoder.eval()
    optical_encoder.eval()

    all_sar: list[torch.Tensor] = []
    all_optical: list[torch.Tensor] = []

    with torch.inference_mode():
        for sar_imgs, optical_imgs, _ in val_loader:
            sar_imgs = sar_imgs.to(DEVICE, non_blocking=PIN_MEMORY)
            optical_imgs = optical_imgs.to(DEVICE, non_blocking=PIN_MEMORY)

            sar_emb = sar_encoder(sar_imgs)
            opt_emb = optical_encoder(optical_imgs)

            all_sar.append(sar_emb)
            all_optical.append(opt_emb)

    if not all_sar:
        return {"val_loss": 0.0, "val_recall_1": 0.0, "val_recall_5": 0.0}

    sar_all = torch.cat(all_sar, dim=0)
    opt_all = torch.cat(all_optical, dim=0)

    val_loss = contrastive_loss(sar_all, opt_all, temperature=temperature).item()

    # Similarity matrix: (N, N)
    sims = torch.matmul(sar_all, opt_all.T)
    num_samples = sims.size(0)
    targets = torch.arange(num_samples, device=sims.device)

    # Top-1 Recall
    _, top1_preds = torch.topk(sims, k=1, dim=1)
    recall_1 = float((top1_preds.squeeze(1) == targets).float().mean().item()) * 100.0

    # Top-5 Recall
    top_k_5 = min(5, num_samples)
    _, top5_preds = torch.topk(sims, k=top_k_5, dim=1)
    recall_5 = float((top5_preds == targets.unsqueeze(1)).any(dim=1).float().mean().item()) * 100.0

    return {
        "val_loss": round(val_loss, 4),
        "val_recall_1": round(recall_1, 2),
        "val_recall_5": round(recall_5, 2),
    }


def extract_scene_id(filename: str) -> str:
    """Extract ROI/scene group key from SEN12MS-style filenames to prevent spatial leakage."""
    stem = Path(filename).stem
    stripped = re.sub(r"_p\d+$", "", stem)
    if stripped != stem:
        return stripped
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem


def split_paired_files(
    files: list[str],
    val_split: float = 0.2,
    seed: int = 42,
    split_strategy: str = "random",
) -> tuple[list[str], list[str]]:
    """Deterministically split files into train and validation sets."""
    strategy = split_strategy.strip().lower() if split_strategy else "random"
    if strategy not in {"random", "scene"}:
        raise ValueError("split_strategy must be 'random' or 'scene'.")

    if val_split <= 0.0 or len(files) < 4:
        return list(files), []

    rng = random.Random(seed)

    if strategy == "scene":
        groups: dict[str, list[str]] = {}
        for fname in sorted(files):
            groups.setdefault(extract_scene_id(fname), []).append(fname)
        scene_ids = list(groups.keys())
        if len(scene_ids) >= 2:
            rng.shuffle(scene_ids)
            target_val = max(1, int(len(files) * val_split))
            val_files_list: list[str] = []
            train_files_list: list[str] = []
            for idx, sid in enumerate(scene_ids):
                # Keep at least 1 scene in train and 1 scene in val
                if idx < len(scene_ids) - 1 and (
                    len(val_files_list) == 0 or len(val_files_list) + len(groups[sid]) <= target_val
                ):
                    val_files_list.extend(groups[sid])
                else:
                    train_files_list.extend(groups[sid])
            if val_files_list and train_files_list:
                return sorted(train_files_list), sorted(val_files_list)

    shuffled = list(files)
    rng.shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * val_split))
    val_files = sorted(shuffled[:val_count])
    train_files = sorted(shuffled[val_count:])
    return train_files, val_files


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int = 0,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create CosineAnnealingLR with optional linear warmup phase."""
    if warmup_epochs > 0 and epochs > 1:
        effective_warmup = min(warmup_epochs, epochs - 1)
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=effective_warmup,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs - effective_warmup),
            eta_min=1e-6,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[effective_warmup],
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)


def export_torchscript_models(
    sar_encoder: nn.Module,
    optical_encoder: nn.Module,
    export_dir: Path | None = None,
) -> dict[str, str]:
    """Trace and save SAR & Optical encoders to TorchScript (.ts) with parity verification."""
    target_dir = Path(export_dir) if export_dir is not None else SAVE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    sar_eval = copy.deepcopy(sar_encoder).to("cpu").eval()
    opt_eval = copy.deepcopy(optical_encoder).to("cpu").eval()
    example = torch.zeros((1, 3, 224, 224), dtype=torch.float32)

    with torch.inference_mode():
        sar_traced = torch.jit.trace(sar_eval, example)
        opt_traced = torch.jit.trace(opt_eval, example)
        sar_diff = float((sar_eval(example) - sar_traced(example)).abs().max().item())
        opt_diff = float((opt_eval(example) - opt_traced(example)).abs().max().item())
        if sar_diff > 1e-4 or opt_diff > 1e-4:
            raise RuntimeError(
                f"TorchScript parity check failed (sar_diff={sar_diff:.6f}, opt_diff={opt_diff:.6f})."
            )

    sar_ts_path = target_dir / "sar_encoder.ts"
    opt_ts_path = target_dir / "optical_encoder.ts"
    sar_traced.save(str(sar_ts_path))
    opt_traced.save(str(opt_ts_path))
    print(f"Exported TorchScript models to {sar_ts_path.name} & {opt_ts_path.name}")
    return {
        "sar_torchscript": str(sar_ts_path),
        "optical_torchscript": str(opt_ts_path),
    }


def train(
    epochs: int = DEFAULT_EPOCHS,
    max_samples: int | None = MAX_TRAIN_SAMPLES,
    batch_size: int = BATCH_SIZE,
    lr: float = 1e-4,
    val_split: float = 0.2,
    augment: bool = True,
    seed: int = 42,
    temperature: float = 0.07,
    grad_clip: float = 1.0,
    early_stopping_patience: int | None = None,
    resume: bool = False,
    warmup_epochs: int = 0,
    sar_speckle_std: float = 0.0,
    pretrained: bool = False,
    dropout: float = 0.0,
    hard_negative_beta: float = 0.0,
    ema_decay: float = 0.0,
    export_torchscript: bool = False,
    grad_accum_steps: int = 1,
    learnable_temp: bool = False,
    weight_decay: float = 1e-4,
    select_best_by: str = "loss",
    split_strategy: str = "random",
) -> dict[str, float]:
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be at least 1 when provided.")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be a finite positive number.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite positive number.")
    if not math.isfinite(grad_clip) or grad_clip < 0:
        raise ValueError("grad_clip must be a finite non-negative number.")
    if not math.isfinite(val_split) or not 0 <= val_split < 1:
        raise ValueError("val_split must be between 0 (inclusive) and 1 (exclusive).")
    if early_stopping_patience is not None and early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be at least 1 when provided.")
    if warmup_epochs < 0:
        raise ValueError("warmup_epochs must be non-negative.")
    if not math.isfinite(sar_speckle_std) or sar_speckle_std < 0:
        raise ValueError("sar_speckle_std must be a finite non-negative number.")
    if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in [0.0, 1.0).")
    if not math.isfinite(hard_negative_beta) or hard_negative_beta < 0.0:
        raise ValueError("hard_negative_beta must be a finite non-negative number.")
    if not math.isfinite(ema_decay) or not 0.0 <= ema_decay < 1.0:
        raise ValueError("ema_decay must be in [0.0, 1.0).")
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be at least 1.")
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight_decay must be a finite non-negative number.")
    select_mode = select_best_by.strip().lower() if select_best_by else "loss"
    if select_mode not in {"loss", "recall_1"}:
        raise ValueError("select_best_by must be 'loss' or 'recall_1'.")

    set_random_seed(seed)
    sar_dir, optical_dir = get_data_dirs()
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # Get master file list
    master_dataset = SAROpticalDataset(sar_dir, optical_dir, augment=False)
    available_files = master_dataset.files

    if max_samples is not None and len(available_files) > max_samples:
        available_files = available_files[:max_samples]
        print(f"Subsetting to first {max_samples} paired images")

    train_files, val_files = split_paired_files(
        available_files,
        val_split=val_split,
        seed=seed,
        split_strategy=split_strategy,
    )

    print(f"Using device: {DEVICE}")
    print(f"Dataset: {len(available_files)} total ({len(train_files)} train, {len(val_files)} val, split={split_strategy})")
    print(
        f"Epochs: {epochs}, Batch size: {batch_size} (accum={grad_accum_steps}), LR: {lr}, "
        f"Temp: {temperature} ({'learnable' if learnable_temp else 'fixed'}), GradClip: {grad_clip}, Augment: {augment}"
    )

    train_dataset = SAROpticalDataset(
        sar_dir,
        optical_dir,
        files=train_files,
        augment=augment,
        sar_speckle_std=sar_speckle_std,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(batch_size, len(train_dataset)),
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        drop_last=len(train_dataset) > batch_size,
    )

    val_loader: DataLoader | None = None
    if val_files:
        val_dataset = SAROpticalDataset(sar_dir, optical_dir, files=val_files, augment=False)
        val_loader = DataLoader(
            val_dataset,
            batch_size=min(batch_size, len(val_dataset)),
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
        )

    sar_encoder = (
        Encoder() if (not pretrained and dropout == 0.0)
        else Encoder(pretrained=pretrained, dropout=dropout)
    ).to(DEVICE)
    optical_encoder = (
        Encoder() if (not pretrained and dropout == 0.0)
        else Encoder(pretrained=pretrained, dropout=dropout)
    ).to(DEVICE)

    params: list[nn.Parameter] = list(sar_encoder.parameters()) + list(optical_encoder.parameters())
    logit_scale: nn.Parameter | None = None
    if learnable_temp:
        init_scale = math.log(1.0 / temperature)
        logit_scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32, device=DEVICE))
        params.append(logit_scale)

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = build_lr_scheduler(optimizer, epochs=epochs, warmup_epochs=warmup_epochs)

    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    sar_ema = ModelEMA(sar_encoder, decay=ema_decay) if ema_decay > 0.0 else None
    opt_ema = ModelEMA(optical_encoder, decay=ema_decay) if ema_decay > 0.0 else None

    best_score = float("inf") if select_mode == "loss" else -float("inf")
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []
    epochs_without_improvement = 0
    start_epoch = 0

    if resume:
        if TRAINING_STATE_PATH.exists():
            state = _load_training_state(TRAINING_STATE_PATH)
            sar_encoder.load_state_dict(state["sar_encoder"])
            optical_encoder.load_state_dict(state["optical_encoder"])
            if logit_scale is not None and "logit_scale" in state:
                logit_scale.data.copy_(state["logit_scale"].to(DEVICE))
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scheduler.T_max = epochs
            scaler.load_state_dict(state["scaler"])
            start_epoch = int(state["completed_epoch"])
            best_score = float(state.get("best_score", state["best_val_loss"]))
            best_metrics = state["best_metrics"]
            history = state["history"]
            epochs_without_improvement = int(state["epochs_without_improvement"])
            random.setstate(state["python_rng_state"])
            torch.set_rng_state(state["torch_rng_state"])
            if DEVICE.type == "cuda" and state["cuda_rng_states"]:
                torch.cuda.set_rng_state_all(state["cuda_rng_states"])
            print(f"Resumed full training state at epoch {start_epoch}.")
        else:
            sar_ckpt = SAVE_DIR / "sar_encoder.pth"
            opt_ckpt = SAVE_DIR / "optical_encoder.pth"
            if sar_ckpt.exists() and opt_ckpt.exists():
                try:
                    sar_encoder.load_state_dict(torch.load(sar_ckpt, map_location=DEVICE, weights_only=True))
                    optical_encoder.load_state_dict(torch.load(opt_ckpt, map_location=DEVICE, weights_only=True))
                except TypeError:
                    sar_encoder.load_state_dict(torch.load(sar_ckpt, map_location=DEVICE))
                    optical_encoder.load_state_dict(torch.load(opt_ckpt, map_location=DEVICE))
                print("Resumed encoder weights from saved_model/ checkpoints.")
            else:
                print("Resume requested, but checkpoints not found. Starting from scratch.")

    max_logit_scale = math.log(100.0)
    min_logit_scale = math.log(1.0)
    num_batches = max(1, len(train_loader))

    for epoch in range(start_epoch, epochs):
        epoch_started_at = time.perf_counter()
        sar_encoder.train()
        optical_encoder.train()
        total_loss = 0.0
        samples_processed = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for step_idx, (sar_imgs, optical_imgs, _) in enumerate(pbar, start=1):
            sar_imgs = sar_imgs.to(DEVICE, non_blocking=PIN_MEMORY)
            optical_imgs = optical_imgs.to(DEVICE, non_blocking=PIN_MEMORY)
            samples_processed += sar_imgs.size(0)

            eff_scale = (
                torch.clamp(logit_scale, min_logit_scale, max_logit_scale).exp()
                if logit_scale is not None
                else None
            )
            current_temp = float(1.0 / eff_scale.detach().item()) if eff_scale is not None else temperature
            active_temp: float | torch.Tensor = (1.0 / eff_scale) if eff_scale is not None else temperature

            with torch.amp.autocast(device_type=DEVICE.type, enabled=use_amp):
                sar_embed = sar_encoder(sar_imgs)
                optical_embed = optical_encoder(optical_imgs)
                raw_loss = contrastive_loss(
                    sar_embed,
                    optical_embed,
                    temperature=active_temp,
                    hard_negative_beta=hard_negative_beta,
                )

            # Scale loss for gradient accumulation so effective step magnitude stays invariant
            is_accum_boundary = (step_idx % grad_accum_steps == 0) or (step_idx == num_batches)
            accum_divisor = (
                grad_accum_steps
                if (step_idx <= num_batches - (num_batches % grad_accum_steps) or num_batches % grad_accum_steps == 0)
                else (num_batches % grad_accum_steps)
            )
            scaled_loss = raw_loss / max(1, accum_divisor)
            scaler.scale(scaled_loss).backward()

            if is_accum_boundary:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                if logit_scale is not None:
                    with torch.no_grad():
                        logit_scale.clamp_(min_logit_scale, max_logit_scale)

                if sar_ema is not None and opt_ema is not None:
                    sar_ema.update(sar_encoder)
                    opt_ema.update(optical_encoder)

            total_loss += raw_loss.item()
            pbar.set_postfix({"train_loss": f"{raw_loss.item():.4f}", "temp": f"{current_temp:.4f}"})

        scheduler.step()
        avg_train_loss = total_loss / num_batches
        epoch_duration_sec = max(1e-6, time.perf_counter() - epoch_started_at)
        samples_per_sec = samples_processed / epoch_duration_sec
        final_temp = (
            float(1.0 / torch.clamp(logit_scale.detach(), min_logit_scale, max_logit_scale).exp().item())
            if logit_scale is not None
            else temperature
        )

        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": round(avg_train_loss, 4),
            "effective_temp": round(final_temp, 5),
            "lr": round(scheduler.get_last_lr()[0], 7),
            "epoch_duration_sec": round(epoch_duration_sec, 2),
            "samples_per_sec": round(samples_per_sec, 2),
        }

        # Validation evaluation
        if val_loader is not None:
            val_metrics = evaluate_validation(
                sar_encoder, optical_encoder, val_loader, temperature=final_temp
            )
            epoch_record.update(val_metrics)
            if sar_ema is not None and opt_ema is not None:
                ema_val = evaluate_validation(
                    sar_ema.shadow, opt_ema.shadow, val_loader, temperature=final_temp
                )
                epoch_record["ema_val_loss"] = ema_val["val_loss"]
                epoch_record["ema_val_recall_1"] = ema_val["val_recall_1"]
                epoch_record["ema_val_recall_5"] = ema_val["val_recall_5"]
            print(
                f"Epoch [{epoch+1}/{epochs}] Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"Val Recall@1: {val_metrics['val_recall_1']}% | "
                f"Val Recall@5: {val_metrics['val_recall_5']}%"
            )

            # Best model tracking & early stopping
            candidate_metric = val_metrics["val_loss"] if select_mode == "loss" else val_metrics["val_recall_1"]
            improved = (
                candidate_metric < best_score
                if select_mode == "loss"
                else candidate_metric > best_score
            )
            if improved:
                best_score = candidate_metric
                best_metrics = dict(val_metrics)
                epochs_without_improvement = 0
                torch.save(sar_encoder.state_dict(), SAVE_DIR / "best_sar_encoder.pth")
                torch.save(optical_encoder.state_dict(), SAVE_DIR / "best_optical_encoder.pth")
            else:
                epochs_without_improvement += 1
        else:
            print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {avg_train_loss:.4f}")

        history.append(epoch_record)

        # Standard checkpoints (backward-compatible)
        torch.save(sar_encoder.state_dict(), SAVE_DIR / "sar_encoder.pth")
        torch.save(optical_encoder.state_dict(), SAVE_DIR / "optical_encoder.pth")
        if sar_ema is not None and opt_ema is not None:
            torch.save(sar_ema.state_dict(), SAVE_DIR / "ema_sar_encoder.pth")
            torch.save(opt_ema.state_dict(), SAVE_DIR / "ema_optical_encoder.pth")
        state_payload: dict[str, object] = {
            "format_version": 1,
            "completed_epoch": epoch + 1,
            "sar_encoder": sar_encoder.state_dict(),
            "optical_encoder": optical_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_loss": best_metrics.get("val_loss", float("inf")),
            "best_score": best_score,
            "best_metrics": best_metrics,
            "history": history,
            "epochs_without_improvement": epochs_without_improvement,
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if DEVICE.type == "cuda" else [],
        }
        if logit_scale is not None:
            state_payload["logit_scale"] = logit_scale.detach().cpu()
        _atomic_torch_save(state_payload, TRAINING_STATE_PATH)

        if (
            early_stopping_patience is not None
            and val_loader is not None
            and epochs_without_improvement >= early_stopping_patience
        ):
            print(f"Early stopping triggered after {epoch + 1} epochs (patience={early_stopping_patience}).")
            break

    # Save training metadata report
    meta_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "epochs_completed": len(history),
        "epochs_configured": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": batch_size * grad_accum_steps,
        "lr": lr,
        "weight_decay": weight_decay,
        "temperature": temperature,
        "learnable_temp": learnable_temp,
        "grad_clip": grad_clip,
        "hard_negative_beta": hard_negative_beta,
        "ema_decay": ema_decay,
        "select_best_by": select_mode,
        "split_strategy": split_strategy,
        "val_split": val_split,
        "device": DEVICE.type,
        "best_metrics": best_metrics,
        "history": history,
    }
    with open(SAVE_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(meta_report, f, indent=2)

    if export_torchscript:
        export_sar = sar_ema.shadow if sar_ema is not None else sar_encoder
        export_opt = opt_ema.shadow if opt_ema is not None else optical_encoder
        export_torchscript_models(export_sar, export_opt, export_dir=SAVE_DIR)

    print("Training completed. Checkpoints and training history saved to saved_model/")
    final_train_loss = history[-1]["train_loss"] if history else 0.0
    return best_metrics or {"train_loss": round(final_train_loss, 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the GeoSat dual encoder.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--max-samples", type=int, default=MAX_TRAIN_SAMPLES)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.2, help="Fraction for validation split")
    parser.add_argument("--no-augment", action="store_true", help="Disable training data augmentation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split")
    parser.add_argument("--temperature", type=float, default=0.07, help="InfoNCE contrastive temperature")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient L2 norm (0 to disable)")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Stop early if validation loss does not improve for N epochs",
    )
    parser.add_argument("--warmup-epochs", type=int, default=0, help="Linear LR warmup epochs")
    parser.add_argument("--sar-speckle", type=float, default=0.0, help="Multiplicative SAR speckle noise std during training")
    parser.add_argument("--pretrained", action="store_true", help="Initialize ResNet18 backbones with ImageNet weights")
    parser.add_argument("--dropout", type=float, default=0.0, help="Projection head dropout probability")
    parser.add_argument("--hard-negative-beta", type=float, default=0.0, help="Hard-negative InfoNCE weighting factor (0 disables)")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Model EMA decay factor in (0, 1) (0 disables)")
    parser.add_argument("--export-torchscript", action="store_true", help="Trace and save TorchScript (.ts) artifacts after training")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps for larger effective batch size")
    parser.add_argument("--learnable-temp", action="store_true", help="Optimize clamped CLIP-style logit_scale temperature parameter")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--select-best-by", choices=["loss", "recall_1"], default="loss", help="Validation metric used to select best_*.pth")
    parser.add_argument("--split-strategy", choices=["random", "scene"], default="random", help="Train/val split strategy ('scene' groups patches by ROI)")
    parser.add_argument("--resume", action="store_true", help="Resume training from saved_model checkpoints")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if not (0.0 <= args.val_split < 1.0):
        parser.error("--val-split must be in [0.0, 1.0)")
    if args.temperature <= 0:
        parser.error("--temperature must be positive")
    if args.grad_clip < 0:
        parser.error("--grad-clip must be non-negative")
    if args.early_stopping_patience is not None and args.early_stopping_patience < 1:
        parser.error("--early-stopping-patience must be at least 1")
    if args.warmup_epochs < 0:
        parser.error("--warmup-epochs must be non-negative")
    if args.sar_speckle < 0:
        parser.error("--sar-speckle must be non-negative")
    if not (0.0 <= args.dropout < 1.0):
        parser.error("--dropout must be in [0.0, 1.0)")
    if args.hard_negative_beta < 0:
        parser.error("--hard-negative-beta must be non-negative")
    if not (0.0 <= args.ema_decay < 1.0):
        parser.error("--ema-decay must be in [0.0, 1.0)")
    if args.grad_accum_steps < 1:
        parser.error("--grad-accum-steps must be at least 1")
    if args.weight_decay < 0:
        parser.error("--weight-decay must be non-negative")

    train(
        epochs=args.epochs,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=args.val_split,
        augment=not args.no_augment,
        seed=args.seed,
        temperature=args.temperature,
        grad_clip=args.grad_clip,
        early_stopping_patience=args.early_stopping_patience,
        resume=args.resume,
        warmup_epochs=args.warmup_epochs,
        sar_speckle_std=args.sar_speckle,
        pretrained=args.pretrained,
        dropout=args.dropout,
        hard_negative_beta=args.hard_negative_beta,
        ema_decay=args.ema_decay,
        export_torchscript=args.export_torchscript,
        grad_accum_steps=args.grad_accum_steps,
        learnable_temp=args.learnable_temp,
        weight_decay=args.weight_decay,
        select_best_by=args.select_best_by,
        split_strategy=args.split_strategy,
    )
