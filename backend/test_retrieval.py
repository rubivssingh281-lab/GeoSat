import argparse
import json
import os
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from evaluate import apply_query_expansion_rerank, encode_with_optional_tta
from train import Encoder, get_device

DEVICE = get_device()
PROJECT_DIR = Path(__file__).resolve().parent
BASE_DIR = str(PROJECT_DIR / 'data')
SAR_DIR = os.path.join(BASE_DIR, 'SAR')
OPTICAL_DIR = os.path.join(BASE_DIR, 'Optical')
PAIRED_DIR = os.path.join(BASE_DIR, 'Paired_SAR_Optical_images')

if os.path.isdir(SAR_DIR) and os.path.isdir(OPTICAL_DIR):
    pass
elif os.path.isdir(PAIRED_DIR):
    SAR_DIR = PAIRED_DIR
    OPTICAL_DIR = PAIRED_DIR
else:
    raise FileNotFoundError(
        'Dataset not found. Create data/SAR and data/Optical directories, or use data/Paired_SAR_Optical_images.'
    )

SAR_MODEL = str(PROJECT_DIR / 'saved_model' / 'sar_encoder.pth')
OPTICAL_MODEL = str(PROJECT_DIR / 'saved_model' / 'optical_encoder.pth')
EMBEDDING_CACHE_PATH = str(PROJECT_DIR / 'saved_model' / 'optical_embeddings.pt')
EMBEDDING_FILES_LIST = str(PROJECT_DIR / 'saved_model' / 'optical_files.txt')
SAR_EMBEDDING_CACHE_PATH = str(PROJECT_DIR / 'saved_model' / 'sar_embeddings.pt')
SAR_EMBEDDING_FILES_LIST = str(PROJECT_DIR / 'saved_model' / 'sar_files.txt')

USE_CPU_FALLBACK = DEVICE.type == 'cpu'
DEFAULT_LIMIT = 2000 if USE_CPU_FALLBACK else None
BATCH_SIZE = 64 if not USE_CPU_FALLBACK else 32
NUM_WORKERS = 4 if not USE_CPU_FALLBACK else 0
PIN_MEMORY = not USE_CPU_FALLBACK

transform_sar = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

transform_optical = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])


def load_image(path, transform, mode):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Image not found: {path}')
    img = Image.open(path).convert(mode)
    return transform(img).unsqueeze(0).to(DEVICE)


class ImagePathsDataset(torch.utils.data.Dataset):
    def __init__(self, file_paths, root_dir, transform, mode):
        self.file_paths = file_paths
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        filename = self.file_paths[idx]
        path = os.path.join(self.root_dir, filename)
        img = Image.open(path).convert(self.mode)
        return self.transform(img), filename


def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def cache_is_valid(files, cache_path=EMBEDDING_CACHE_PATH, files_list_path=EMBEDDING_FILES_LIST):
    if not os.path.exists(cache_path) or not os.path.exists(files_list_path):
        return False
    with open(files_list_path, 'r', encoding='utf-8') as f:
        cached_files = [line.strip() for line in f.readlines() if line.strip()]
    return len(cached_files) >= len(files) and cached_files[:len(files)] == files


def build_gallery_database(
    encoder,
    gallery_dir,
    transform,
    pil_mode,
    cache_path,
    files_list_path,
    limit=None,
    refresh_cache=False,
):
    encoder.eval()

    files = sorted(
        [f for f in os.listdir(gallery_dir) if os.path.isfile(os.path.join(gallery_dir, f))]
    )
    if len(files) == 0:
        raise RuntimeError(f'No gallery files found in {gallery_dir}')
    if limit is not None:
        files = files[:limit]

    if not refresh_cache and cache_is_valid(files, cache_path=cache_path, files_list_path=files_list_path):
        print(f'Loading cached embeddings from {Path(cache_path).name}...')
        embeddings = safe_torch_load(cache_path, map_location='cpu')
        return files, embeddings[:len(files)]

    print(f'Computing {pil_mode} gallery embeddings for {len(files)} images...')
    dataset = ImagePathsDataset(files, gallery_dir, transform, pil_mode)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    embeddings = []
    with torch.inference_mode():
        for batch_images, _ in loader:
            batch_images = batch_images.to(DEVICE)
            batch_embeddings = encoder(batch_images).cpu()
            embeddings.append(batch_embeddings)

    embeddings = torch.cat(embeddings, dim=0)
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, cache_path)
    with open(files_list_path, 'w', encoding='utf-8') as f:
        for filename in files:
            f.write(filename + '\n')
    return files, embeddings


def build_optical_database(optical_encoder, limit=None, refresh_cache=False):
    return build_gallery_database(
        optical_encoder,
        OPTICAL_DIR,
        transform_optical,
        'RGB',
        EMBEDDING_CACHE_PATH,
        EMBEDDING_FILES_LIST,
        limit=limit,
        refresh_cache=refresh_cache,
    )


def _load_cli_encoders(use_best=False, use_ema=False, use_torchscript=False):
    if use_torchscript:
        sar_ts = PROJECT_DIR / 'saved_model' / 'sar_encoder.ts'
        opt_ts = PROJECT_DIR / 'saved_model' / 'optical_encoder.ts'
        if sar_ts.is_file() and opt_ts.is_file():
            sar_encoder = torch.jit.load(str(sar_ts), map_location=DEVICE).eval()
            optical_encoder = torch.jit.load(str(opt_ts), map_location=DEVICE).eval()
            return sar_encoder, optical_encoder

    ema_sar = str(PROJECT_DIR / 'saved_model' / 'ema_sar_encoder.pth')
    ema_opt = str(PROJECT_DIR / 'saved_model' / 'ema_optical_encoder.pth')
    best_sar = str(PROJECT_DIR / 'saved_model' / 'best_sar_encoder.pth')
    best_opt = str(PROJECT_DIR / 'saved_model' / 'best_optical_encoder.pth')
    if use_ema and os.path.exists(ema_sar) and os.path.exists(ema_opt):
        sar_ckpt, opt_ckpt = ema_sar, ema_opt
    elif use_best and os.path.exists(best_sar) and os.path.exists(best_opt):
        sar_ckpt, opt_ckpt = best_sar, best_opt
    else:
        sar_ckpt, opt_ckpt = SAR_MODEL, OPTICAL_MODEL

    if not os.path.exists(sar_ckpt) or not os.path.exists(opt_ckpt):
        raise FileNotFoundError(
            'Model checkpoint not found. Run train.py first and confirm saved_model/*.pth exists.'
        )

    sar_encoder = Encoder().to(DEVICE).eval()
    optical_encoder = Encoder().to(DEVICE).eval()
    sar_encoder.load_state_dict(safe_torch_load(sar_ckpt, map_location=DEVICE))
    optical_encoder.load_state_dict(safe_torch_load(opt_ckpt, map_location=DEVICE))
    return sar_encoder, optical_encoder


def retrieve_top_k(
    query_file,
    k=5,
    limit=None,
    refresh_cache=False,
    no_show=False,
    save_plot=None,
    min_score=None,
    use_best=False,
    use_ema=False,
    tta=False,
    tta_mode='flip',
    json_out=None,
    direction='sar_to_optical',
    rerank=False,
    rerank_top_m=3,
    rerank_alpha=0.3,
    use_torchscript=False,
):
    dir_norm = (direction or 'sar_to_optical').strip().lower()
    if dir_norm not in {'sar_to_optical', 'optical_to_sar'}:
        raise ValueError("direction must be 'sar_to_optical' or 'optical_to_sar'.")

    sar_encoder, optical_encoder = _load_cli_encoders(
        use_best=use_best,
        use_ema=use_ema,
        use_torchscript=use_torchscript,
    )

    if dir_norm == 'sar_to_optical':
        q_encoder, g_encoder = sar_encoder, optical_encoder
        q_dir, g_dir = SAR_DIR, OPTICAL_DIR
        q_transform, g_transform = transform_sar, transform_optical
        q_mode, g_mode = 'L', 'RGB'
        cache_path, files_path = EMBEDDING_CACHE_PATH, EMBEDDING_FILES_LIST
    else:
        q_encoder, g_encoder = optical_encoder, sar_encoder
        q_dir, g_dir = OPTICAL_DIR, SAR_DIR
        q_transform, g_transform = transform_optical, transform_sar
        q_mode, g_mode = 'RGB', 'L'
        cache_path, files_path = SAR_EMBEDDING_CACHE_PATH, SAR_EMBEDDING_FILES_LIST

    if cache_path == EMBEDDING_CACHE_PATH and g_dir == OPTICAL_DIR and g_encoder is optical_encoder:
        gallery_files, gallery_embeddings = build_optical_database(
            g_encoder, limit=limit, refresh_cache=refresh_cache
        )
    else:
        gallery_files, gallery_embeddings = build_gallery_database(
            g_encoder,
            g_dir,
            g_transform,
            g_mode,
            cache_path,
            files_path,
            limit=limit,
            refresh_cache=refresh_cache,
        )
    gallery_embeddings = gallery_embeddings.to(DEVICE)

    query_path = os.path.join(q_dir, query_file)
    query_img = load_image(query_path, q_transform, q_mode)

    t_enc_start = time.perf_counter()
    with torch.inference_mode():
        query_embedding = encode_with_optional_tta(
            q_encoder, query_img, use_tta=tta, tta_mode=tta_mode
        )
        encode_ms = round((time.perf_counter() - t_enc_start) * 1000, 2)

        t_search_start = time.perf_counter()
        if rerank and len(gallery_files) >= 2:
            similarities = apply_query_expansion_rerank(
                query_embedding,
                gallery_embeddings,
                top_m=rerank_top_m,
                alpha=rerank_alpha,
            ).squeeze(0)
        else:
            similarities = torch.matmul(query_embedding, gallery_embeddings.T).squeeze(0)

        sorted_all = torch.argsort(similarities, descending=True)
        true_rank = None
        if query_file in gallery_files:
            gt_idx = gallery_files.index(query_file)
            true_rank = int((sorted_all == gt_idx).nonzero(as_tuple=False)[0].item()) + 1

        top_k = min(max(1, k), len(gallery_files))
        top_scores, top_indices = torch.topk(similarities, top_k)
        search_ms = round((time.perf_counter() - t_search_start) * 1000, 2)

    matches = []
    filtered_indices = []
    for score, idx in zip(top_scores.tolist(), top_indices.tolist()):
        if min_score is not None and score < min_score:
            continue
        matches.append({
            'rank': len(matches) + 1,
            'filename': gallery_files[idx],
            'score': round(float(score), 6),
        })
        filtered_indices.append(idx)

    print(f'Using device: {DEVICE} (direction={dir_norm}, encode={encode_ms}ms, search={search_ms}ms)')
    gt_info = f' | Ground-truth rank: #{true_rank}' if true_rank is not None else ''
    print(f'Query ({q_mode}): {query_file}{gt_info}')
    print('Top matches:')
    for item in matches:
        print(f"{item['rank']}. {item['filename']} | Score: {item['score']:.4f}")

    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({
                'query': query_file,
                'direction': dir_norm,
                'count': len(matches),
                'true_rank': true_rank,
                'encode_ms': encode_ms,
                'search_ms': search_ms,
                'tta': tta or tta_mode == 'dihedral',
                'tta_mode': tta_mode if (tta or tta_mode == 'dihedral') else 'none',
                'rerank': rerank,
                'results': matches,
            }, indent=2),
            encoding='utf-8',
        )
        print(f'Retrieval JSON exported to {json_out}')

    if filtered_indices:
        show_results(
            query_file,
            gallery_files,
            filtered_indices,
            no_show=no_show,
            save_plot=save_plot,
            query_dir=q_dir,
            gallery_dir=g_dir,
            query_mode=q_mode,
            gallery_mode=g_mode,
        )
    return matches


def show_results(
    query_file,
    gallery_files,
    top_indices,
    no_show=False,
    save_plot=None,
    query_dir=SAR_DIR,
    gallery_dir=OPTICAL_DIR,
    query_mode='L',
    gallery_mode='RGB',
):
    query_path = os.path.join(query_dir, query_file)
    query_img = Image.open(query_path).convert(query_mode)

    plt.figure(figsize=(15, 5))
    plt.subplot(1, len(top_indices) + 1, 1)
    plt.imshow(query_img, cmap='gray' if query_mode == 'L' else None)
    plt.title('Query Optical' if query_mode == 'RGB' else 'Query SAR')
    plt.axis('off')

    for i, idx in enumerate(top_indices):
        match_path = os.path.join(gallery_dir, gallery_files[idx])
        match_img = Image.open(match_path).convert(gallery_mode)

        plt.subplot(1, len(top_indices) + 1, i + 2)
        plt.imshow(match_img, cmap='gray' if gallery_mode == 'L' else None)
        plt.title(f'Top {i + 1}')
        plt.axis('off')

    plt.tight_layout()
    if save_plot:
        plt.savefig(save_plot)
        print(f'Results visualization saved to {save_plot}')
    if not no_show and not save_plot:
        plt.show()
    plt.close()


def get_default_query(direction='sar_to_optical'):
    source_dir = OPTICAL_DIR if direction == 'optical_to_sar' else SAR_DIR
    files = sorted(
        [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]
    )
    if len(files) == 0:
        raise RuntimeError(f'No query files found in {source_dir}')
    return files[0]


def validate_query_file(query_file, direction='sar_to_optical'):
    source_dir = OPTICAL_DIR if direction == 'optical_to_sar' else SAR_DIR
    if query_file is None:
        return get_default_query(direction=direction)

    query_path = os.path.join(source_dir, query_file)
    if os.path.isfile(query_path):
        return query_file

    files = sorted(
        [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]
    )
    if len(files) == 0:
        raise RuntimeError(f'No query files found in {source_dir}')

    sample_files = ', '.join(files[:5])
    print(f"Warning: query file '{query_file}' not found in {source_dir}.")
    print(f"Using default query '{files[0]}' instead. Sample available files: {sample_files}")
    return files[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test bidirectional retrieval with trained encoders.')
    parser.add_argument('--query', type=str, default=None, help='Query filename')
    parser.add_argument('--direction', choices=['sar_to_optical', 'optical_to_sar'], default='sar_to_optical', help='Retrieval direction')
    parser.add_argument('--k', type=int, default=5, help='Number of gallery matches to show')
    parser.add_argument('--limit', type=int, default=DEFAULT_LIMIT, help='Limit gallery images to encode')
    parser.add_argument('--refresh-cache', action='store_true', help='Force recomputing gallery embeddings')
    parser.add_argument('--no-show', action='store_true', help='Do not display GUI plot window')
    parser.add_argument('--save-plot', type=str, default=None, help='Save retrieval figure to file path')
    parser.add_argument('--min-score', type=float, default=None, help='Minimum cosine similarity threshold')
    parser.add_argument('--use-best', action='store_true', help='Use best_*.pth validation checkpoint if available')
    parser.add_argument('--use-ema', action='store_true', help='Use ema_*.pth shadow checkpoint if available')
    parser.add_argument('--use-torchscript', action='store_true', help='Load traced TorchScript (*.ts) artifacts if available')
    parser.add_argument('--tta', action='store_true', help='Enable Test-Time Augmentation for query encoding')
    parser.add_argument('--tta-mode', choices=['flip', 'dihedral'], default='flip', help='TTA mode')
    parser.add_argument('--rerank', action='store_true', help='Apply softmax neighbor query-expansion re-ranking')
    parser.add_argument('--rerank-top-m', type=int, default=3, help='Top-M neighbors for query expansion')
    parser.add_argument('--rerank-alpha', type=float, default=0.3, help='Neighbor blend weight in [0, 1]')
    parser.add_argument('--json-out', type=str, default=None, help='Export retrieval results to JSON file')
    args = parser.parse_args()

    query_file = validate_query_file(args.query, direction=args.direction)
    print(f'Query file: {query_file}')
    retrieve_top_k(
        query_file,
        k=args.k,
        limit=args.limit,
        refresh_cache=args.refresh_cache,
        no_show=args.no_show,
        save_plot=args.save_plot,
        min_score=args.min_score,
        use_best=args.use_best,
        use_ema=args.use_ema,
        tta=args.tta,
        tta_mode=args.tta_mode,
        json_out=args.json_out,
        direction=args.direction,
        rerank=args.rerank,
        rerank_top_m=args.rerank_top_m,
        rerank_alpha=args.rerank_alpha,
        use_torchscript=args.use_torchscript,
    )
