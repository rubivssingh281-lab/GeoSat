# GeoSat — SAR-to-Optical Satellite Image Retrieval

A deep learning system that matches **Synthetic Aperture Radar (SAR)** images with their corresponding **optical satellite** counterparts using learned cross-modal embeddings. Includes a Flask REST API and a browser-based frontend for querying the image archive.

---

## Overview

GeoSat trains two ResNet18-based encoder networks — one for SAR imagery and one for optical imagery — using contrastive learning. At inference time, a SAR query image is encoded into an embedding vector and matched against a pre-computed optical image database via cosine similarity, returning the top-*k* most similar optical scenes.

**Key features**

- Dual-encoder architecture with a shared contrastive loss (InfoNCE)
- Embedding cache for fast repeated retrieval without re-encoding
- Flask API with endpoints for retrieval, image serving, and system status
- Web UI (GeoSat) with search, results grid, image viewer, and query dashboard
- Automatic CPU fallback with reduced batch size and epoch count
- Supports both paired and separate SAR/Optical dataset layouts

---

## Project Structure

```
.
├── backend/
│   ├── data/                         # SAR & Optical satellite images
│   │   ├── SAR/
│   │   ├── Optical/
│   │   └── Paired_SAR_Optical_images/
│   ├── saved_model/                  # Encoders & 2000-image embedding cache
│   │   ├── sar_encoder.pth
│   │   ├── optical_encoder.pth
│   │   ├── optical_embeddings.pt
│   │   ├── optical_files.txt
│   │   └── optical_cache.json
│   ├── flask_backend.py              # REST API server (port 5000)
│   ├── auth.py                       # Scrypt auth store, HMAC tokens & lockout guard
│   ├── train.py                      # Dual-encoder contrastive training
│   ├── evaluate.py                   # Formal cross-modal retrieval evaluation (Recall@K, MRR)
│   ├── test_retrieval.py             # CLI retrieval evaluation script
│   ├── test_security.py              # Automated cybersecurity test suite
│   ├── test_ml_pipeline.py           # Automated ML pipeline & batch retrieval test suite
│   ├── test_api_cache.py             # Bidirectional API, incremental & LRU cache tests
│   ├── test_frontend_contract.py     # Frontend DOM ID and API route contract tests
│   └── requirements.txt              # Backend dependencies
├── frontend/
│   ├── index.html                    # Decoupled web interface
│   ├── css/
│   │   └── styles.css                # Full UI stylesheet
│   ├── js/
│   │   └── script.js                 # Frontend API client & dashboard
│   └── images/                       # UI assets and brand icons
├── run.bat                           # 1-click launcher for Windows
├── run.ps1                           # PowerShell launcher
└── requirements.txt                  # Project dependencies
```

---

## Requirements

**Python 3.10 or newer** is recommended.

Install dependencies in a virtual environment:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

> **GPU:** CUDA is used automatically when available. CPU execution is supported but significantly slower.

---

## Dataset Layout

The project supports two dataset directory structures. Place your data under `data/` using either layout:

**Layout A — Separate directories**
```
data/
├── SAR/
│   ├── image_001.png
│   └── ...
└── Optical/
    ├── image_001.png
    └── ...
```

**Layout B — Single paired directory**
```
data/
└── Paired_SAR_Optical_images/
    ├── image_001.png
    └── ...
```

When Layout A directories are not found, the scripts automatically fall back to Layout B, using the same directory for both SAR and optical inputs.

> Paired images must share the same filename across SAR and Optical directories.

---

## Training

```bash
# Standard training with validation split and data augmentation
python backend/train.py

# Custom training with linear LR warmup, learnable temperature, gradient accumulation, scene-grouped split, EMA & TorchScript export
python backend/train.py --epochs 15 --batch-size 64 --grad-accum-steps 4 --learnable-temp --split-strategy scene --select-best-by recall_1 --warmup-epochs 2 --hard-negative-beta 1.5 --ema-decay 0.995 --sar-speckle 0.05 --export-torchscript

# Resume an interrupted run, training until a total of 15 epochs is reached
python backend/train.py --epochs 15 --resume
```

The script trains both encoders end-to-end using symmetric InfoNCE contrastive loss with modern ML pipeline optimizations:
- **Satellite & SAR Augmentations**: Synchronized horizontal/vertical flips + 90° dihedral rotations plus optional multiplicative SAR speckle noise (`--sar-speckle`).
- **Pretrained Initialization & Regularization**: Optional `--pretrained` ImageNet ResNet18 backbones and projection head `--dropout`.
- **Hard-Negative Weighted InfoNCE & Learnable Temperature**: Optional `--hard-negative-beta` importance-weights hard negatives (Robinson et al., 2021), and `--learnable-temp` optimizes a clamped CLIP-style `logit_scale` alongside encoder weights.
- **Gradient Accumulation & Recall-Driven Checkpointing**: `--grad-accum-steps` scales effective batch size cleanly within 8 GB VRAM budgets, while `--select-best-by recall_1` can checkpoint `best_*.pth` by top-1 retrieval accuracy instead of validation loss.
- **Scene-Aware Leakage-Free Splitting**: `--split-strategy scene` groups SEN12MS-style ROI patches so geographically adjacent tiles never leak across train and validation splits.
- **Model EMA & TorchScript Export**: `--ema-decay` maintains shadow weights (`ema_*.pth`) with EMA validation telemetry (`ema_val_loss` / `ema_val_recall_1`), and `--export-torchscript` exports parity-verified `*.ts` inference graphs.
- **Cosine Annealing with Linear Warmup**: Optional `--warmup-epochs` linearly ramps up LR (`LinearLR`) before decaying smoothly via `CosineAnnealingLR` down to `1e-6`.
- **Throughput Telemetry**: Logs `epoch_duration_sec` and `samples_per_sec` per epoch in `saved_model/training_history.json`.
- **Validation Split & Best Checkpointing**: Evaluates validation loss and Recall@1/Recall@5 after each epoch, saving `best_sar_encoder.pth` and `best_optical_encoder.pth` whenever validation improves.
- **Automatic Mixed Precision (AMP)**: Accelerates GPU training via `torch.amp.autocast` and `GradScaler`.
- **Resumable training state**: Saves model, optimizer, scheduler, scaler, epoch, and random-number-generator state after each epoch to `saved_model/training_state.pth`. `--resume` restores this state, and `--epochs` is the target total epoch count.

**Default training configuration**

| Setting | GPU | CPU fallback |
|---|---|---|
| Epochs | 10 | 3 |
| Batch size | 64 | 32 |
| Max training samples | All | 2,000 |
| Image size | 224 × 224 | 224 × 224 |
| Embedding dimension | 256 | 256 |
| Validation split | 20% | 20% |
| LR Scheduler | CosineAnnealingLR | CosineAnnealingLR |
| Workers | 4 | 0 |

---

## Cross-Modal Evaluation (Recall@K, MRR, mAP)

Evaluate model retrieval accuracy across bidirectional matching (SAR $\to$ Optical and Optical $\to$ SAR):

```bash
# Run formal cross-modal evaluation on the dataset
python backend/evaluate.py

# Evaluate using EMA checkpoint with dihedral TTA, query-expansion rerank, 95% bootstrap CIs, and Markdown export
python backend/evaluate.py --use-ema --tta-mode dihedral --rerank --bootstrap 500 --k-values 1 5 10 --export-md saved_model/evaluation_report.md
```

**Evaluated Metrics & Diagnostics:**
- **Recall@K (R@1, R@5, R@10)**: Percentage of queries whose ground-truth counterpart appears within the top-$K$ matches.
- **Mean Reciprocal Rank (MRR)**: Average reciprocal rank of the ground-truth target across all queries: $\frac{1}{N}\sum_{i=1}^N \frac{1}{\text{rank}_i}$.
- **Mean Average Precision (mAP)**: Average precision score for cross-modal rankings.
- **Median Rank (MedR)**: The median position of the target image across the entire archive.
- **Test-Time Augmentation (`--tta`, `--tta-mode flip|dihedral`)**: Averages L2-normalized embeddings across 2-view flip or 4-view dihedral transformations.
- **Query-Expansion Reranking & Bootstrap CIs (`--rerank`, `--bootstrap`)**: Evaluates top-$M$ softmax neighbor query expansion (`--rerank-top-m`, `--rerank-alpha`), reports bidirectional `symmetry_gap_r1`, and computes vectorized 95% bootstrap confidence intervals (`confidence_intervals`).
- **Pairwise AUROC & Separability Diagnostics**: Computes `positive_mean_cosine`, `negative_mean_cosine`, `contrastive_margin`, `pairwise_auroc`, and Wang-Isola uniformity.
- **Hardest-Query Diagnostics**: Exports the top-5 lowest-ranked queries (`hardest_queries`) to `evaluation_report.json` for failure analysis.

---

## Retrieval (CLI)

After training, run retrieval from the command line:

```bash
# Use the first available SAR image as the query
python backend/test_retrieval.py

# Specify a query image
python backend/test_retrieval.py --query ROIs1868_summer_s1_59_p10.png

# Return top-10 matches, limit the optical index to 1,000 images
python backend/test_retrieval.py --query <filename> --k 10 --limit 1000

# Recompute optical embeddings (e.g. after dataset changes)
python backend/test_retrieval.py --refresh-cache
```

**Options**

| Flag | Default | Description |
|---|---|---|
| `--query` | First archive file | Query image filename (`sar` or `optical` depending on `--direction`) |
| `--direction` | `sar_to_optical` | Cross-modal search direction (`sar_to_optical` or `optical_to_sar`) |
| `--k` | `5` | Number of top gallery matches to return |
| `--limit` | `2000` (CPU) / all (GPU) | Maximum number of gallery images to index |
| `--refresh-cache` | `false` | Force recomputation of gallery embeddings |
| `--tta` / `--tta-mode` | `false` / `flip` | Enable `flip` or `dihedral` TTA query encoding |
| `--rerank` | `false` | Apply softmax neighbor query-expansion re-ranking (`--rerank-top-m`, `--rerank-alpha`) |
| `--use-best` / `--use-ema` / `--use-torchscript` | `false` | Load validation best, EMA shadow, or traced `.ts` checkpoints |
| `--min-score` / `--json-out` | `None` | Filter by cosine threshold or export JSON timings & `true_rank` |

Results are displayed with match scores and visualised using `matplotlib`.

---

## REST API

Start the Flask development server:

```bash
python backend/flask_backend.py
```

The API runs at `http://127.0.0.1:5000` by default.

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check and device info |
| `GET` | `/api/ready` | Readiness probe (`?strict=true` verifies warm models and memory cache, else `503`) |
| `GET` | `/api/status` | Dataset, model, cache status, and benchmark report |
| `GET` | `/api/metrics` | In-process query counts, LRU cache hit-rate, and latency percentiles |
| `GET` | `/api/metrics/prometheus` | Prometheus/OpenMetrics exposition (`text/plain; version=0.0.4`) |
| `GET` | `/api/models/info` | Model backbone, parameter counts, and checkpoint metadata |
| `GET` | `/api/images/<kind>` | List images (`sar` or `optical`) with pagination and `?q=` substring search |
| `GET` | `/api/image/<kind>/<filename>` | Serve an individual image |
| `POST` | `/api/retrieve` | Bidirectional retrieval (`sar_to_optical` / `optical_to_sar`) with `min_score`, `tta`, `rerank`, and LRU caching |
| `POST` | `/api/retrieve/batch` | Parallel vectorized batch retrieval with `direction`, `min_score`, `tta`, and `rerank` |
| `POST` | `/api/embeddings/encode` | Return 256-D L2-normalized embedding vector for a SAR or optical image |
| `POST` | `/api/embeddings/similarity` | Direct pairwise cosine similarity & L2 distance between two images |
| `GET` | `/api/cache/status` | In-memory & on-disk embedding index status plus LRU query cache stats |
| `GET/POST`| `/api/cache/warmup` | Pre-load models and optical/SAR caches (`direction=optical|sar|both`, `limit`) |
| `POST` | `/api/cache/invalidate` | Clear targeted (`kind=optical|sar|all`) memory/disk and LRU caches (Auth required) |
| `POST` | `/api/auth/register` | Create user account and issue access + refresh token pair |
| `POST` | `/api/auth/login` | Authenticate user credentials with brute-force lockout and issue token pair |
| `POST` | `/api/auth/refresh` | Single-use refresh token rotation (revokes old `jti`, verifies `token_version`) |
| `POST` | `/api/auth/logout` | Revoke active bearer access token server-side (`jti` persistence) |
| `GET` | `/api/auth/me` | Inspect authenticated identity via Bearer token or `X-API-Key` |
| `POST` | `/api/auth/password` | Rotate account password and bump `token_version` to invalidate prior tokens |
| `GET/POST`| `/api/auth/keys` | List or mint scoped service API keys (`gsat_*` via `X-API-Key`) |
| `DELETE` | `/api/auth/keys/<id>` | Revoke an owned API key |
| `GET` | `/api/auth/users` | Admin: list registered accounts without password hashes |
| `PATCH` | `/api/auth/users/<username>` | Admin: update user role or active status (invalidates active tokens) |
| `GET` | `/api/auth/audit` | Admin: query security audit log with `limit`, `event`, and `username` filters |

### Retrieval request

**JSON body (filename query)**
```json
{
  "query_file": "ROIs1868_summer_s1_59_p10.png",
  "k": 6,
  "limit": 2000,
  "refresh_cache": false
}
```

**Multipart form (file upload)**
```
POST /api/retrieve
Content-Type: multipart/form-data

file=<sar_image_file>
k=6
```

**Response**
```json
{
  "query": "ROIs1868_summer_s1_59_p10.png",
  "count": 6,
  "results": [
    {
      "rank": 1,
      "filename": "ROIs1868_summer_s2_59_p10.png",
      "score": 0.941872,
      "match_percent": 94,
      "image_url": "/api/image/optical/ROIs1868_summer_s2_59_p10.png"
    }
  ],
  "database_connected": true,
  "latency_ms": 184.52
}
```

The backend resolves data and model paths relative to `flask_backend.py`, so it
can be started from any working directory. Invalid `k`, `limit`, missing query
files, and unsafe image paths return an appropriate `4xx` response.

`/api/metrics` reports successful and failed retrieval counts plus the average
latency for the most recent 50 successful queries. Metrics are intentionally
in-memory and reset when the development server restarts.

---

## Web Frontend

Start the API, then serve the frontend over HTTP (opening the file directly can
block browser requests):

```bash
.venv/bin/python flask_backend.py
# In a second terminal (serve frontend directory):
python -m http.server 8080 -d frontend
```

Or simply launch everything with one click on Windows:
```cmd
run.bat
```

Open `http://127.0.0.1:8080` to use the GeoSat interface, which provides:

- **Bidirectional Search & Batch Workbench** — drag-and-drop image upload, dynamic **SAR / Optical Archive Browser**, **Batch Workbench** (`/api/retrieve/batch` multi-tile parallel queries), direction selector (`SAR → Optical` / `Optical → SAR`), Top-K selector (`3–24`), minimum similarity threshold slider, horizontal-flip **TTA**, and **query-expansion rerank**
- **Results & Export** — sortable & filterable match grid/list view, grouped batch results view, and formula-safe **CSV / JSON export**
- **Image Viewer & 256-D Embedding Inspector** — side-by-side **Query vs. Match** comparison toggle, Prev/Next navigation (`ArrowLeft`/`ArrowRight`), reverse-modality `"Query with match"`, live `/api/embeddings/encode` 32-bucket vector sparkline & top activation dimensions, and image download
- **Dashboard** — live P50/P95/P99 latency percentiles, model parameter telemetry (`/api/models/info`), evaluation benchmarks, and interactive Warmup / Clear Cache controls
- **Security & Access Console** — persistent dark/light mode toggle, non-blocking toast notifications, Sign In / Create Account modal with automatic `/api/auth/refresh` rotation, password rotation, `X-API-Key` manager, and admin RBAC user & filtered audit console

---

## Embedding Cache

On first retrieval, optical embeddings are computed and saved to:

```
saved_model/optical_embeddings.pt   # Embedding tensor
saved_model/optical_files.txt       # Corresponding filename index
```

Subsequent runs load from cache automatically and **incrementally sync** only newly added or modified files (reusing unchanged embedding rows). Use `--refresh-cache` (CLI) or `"refresh_cache": true` (API) to force a full rebuild. Repeat identical `/api/retrieve` queries are served directly from an in-memory **LRU query cache** (`GEOSAT_QUERY_CACHE_SIZE`, default 128).

---

## Architecture

```
SAR image  ──►  SAR Encoder  (ResNet18 + projection head)  ──►  256-d L2-normalised embedding
                                                                         │
                                                                  cosine similarity
                                                                         │
Optical DB ──►  Optical Encoder (ResNet18 + projection head) ──►  256-d L2-normalised embeddings
```

Both encoders share the same architecture: a ResNet18 backbone with the classification head replaced by a two-layer MLP projection head (`512 → ReLU → 256`), followed by L2 normalisation. The contrastive loss is computed symmetrically across SAR-to-optical and optical-to-SAR directions.

---

## Cybersecurity & Hardening Architecture

GeoSat implements enterprise-grade application security defenses to protect against OWASP Top 10 risks, model poisoning, and Denial of Service (DoS):

### 1. Insecure Deserialization Defense
- PyTorch checkpoint loading via `safe_torch_load` strictly enforces `weights_only=True` to prevent arbitrary Python bytecode execution (RCE) via malicious pickle payloads in model weights or embedding caches.

### 2. File Upload Hardening & Pixel Flood Protection
- **Magic-Byte Signature Verification**: Uploaded images are inspected for binary magic bytes (`PNG`, `JPEG`, `BMP`, `TIFF`, `WebP`) prior to PIL processing, preventing polyglot file uploads and script execution.
- **Decompression Bomb Defense**: PIL `Image.MAX_IMAGE_PIXELS` is capped at 25,000,000 pixels with maximum payload upload body bounded to 25 MB (`GEOSAT_MAX_UPLOAD_MB`).

### 3. Path Traversal & Null-Byte Neutralization
- `resolve_safe_image_path` sanitizes image requests, rejects null bytes (`\x00`), and verifies real paths with `os.path.commonpath` to eliminate directory traversal (`../../`), junction escapes, and LFI vulnerabilities.

### 4. Sliding Window Rate Limiting & Resource Exhaustion Defense
- In-memory thread-safe `SlidingWindowRateLimiter` enforces rate limiting on `/api/retrieve` (configurable via `GEOSAT_RATE_LIMIT_PER_MINUTE`, default 60 req/min). Exceeded rates respond with HTTP `429 Too Many Requests` and standard `Retry-After` headers.

### 5. Strict HTTP Security Headers & Origin Validation
Every response includes hardened HTTP defense headers:
- `X-Content-Type-Options: nosniff` (MIME confusion mitigation)
- `X-Frame-Options: DENY` (Clickjacking defense)
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Content-Security-Policy` (Restricting scripts, styles, fonts, and connect origins)
- `Permissions-Policy` (Disabling camera, microphone, geolocation, and USB APIs)
- `X-Request-ID` (UUID correlation tracing across queries)
- Configurable CORS origin validation (`GEOSAT_CORS_ORIGINS`).

### 6. RFC 9457 Problem Details Contract
- All HTTP errors conform to RFC 9457 (`application/problem+json`) with standard `type`, `title`, `status`, `detail`, `instance`, and `request_id` keys, retaining backward compatibility for client consumers.

### 7. Frontend DOM XSS Protection
- The frontend strictly sanitizes all search result image URLs, allowing only internal relative paths and explicit `http:`/`https:` web protocols, neutralizing `javascript:` or `data:` protocol injection.

### 8. Authentication, Session Management & RBAC (`auth.py`)
- **Memory-Hard Password Hashing & Password Rotation**: Passwords are hashed using `hashlib.scrypt` (`N=16384, r=8, p=1`) with unique 16-byte CSPRNG salts and constant-time `hmac.compare_digest` verification. `POST /api/auth/password` rotates credentials and increments `token_version`, immediately invalidating all previously issued tokens.
- **Access/Refresh Token Rotation & Persistent Revocation**: `POST /api/auth/register` and `POST /api/auth/login` issue HMAC-SHA256 signed `access` and `refresh` token pairs (`token_use` isolation via `ver`/`use` claims, `GEOSAT_AUTH_SECRET` or ephemeral CSPRNG secret). `POST /api/auth/refresh` performs single-use refresh rotation, and `POST /api/auth/logout` persists `jti` revocations to SQLite (`revoked_tokens`) across server restarts.
- **Scoped Service API Keys (`X-API-Key`)**: Authenticated users can mint, list, and revoke `gsat_*` API keys (`/api/auth/keys`, `/api/auth/keys/<int:key_id>`). Raw secrets are returned once and stored exclusively as SHA-256 hashes with scope metadata.
- **Brute-Force Login Lockout**: `LoginAttemptTracker` locks `(username, ip)` for 5 minutes after 5 consecutive failed logins, returning HTTP `429` with `Retry-After`.
- **RBAC, User Management & Filtered Audit Logs**: `POST /api/cache/invalidate` requires Bearer or `X-API-Key` authentication; `GET /api/auth/users`, `PATCH /api/auth/users/<username>`, and `GET /api/auth/audit` (with optional `event` and `username` query filters) enforce `admin` role permissions (`403 Forbidden` otherwise). All `/api/auth/*` responses include `Cache-Control: no-store`.
- **Frontend Session UI**: Built-in Sign In / Create Account modal storing tokens in `sessionStorage` and sending `Authorization: Bearer <token>` on API calls.

---

## Known Limitations

- Text and map-region search tabs are UI placeholders; image upload is the supported query mode.
- Query metrics are process-local and are not intended to replace production monitoring.
- The Flask server is intended for development use; deploy behind a production WSGI server (e.g. Gunicorn) for production workloads.

---

## License

This project is released under the [MIT License](LICENSE).
