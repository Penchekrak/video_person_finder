from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .detector import FaceDetector


def _refs_hash(ref_paths: list[Path]) -> str:
    content = "|".join(sorted(str(p.resolve()) for p in ref_paths))
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def build_target_embedding(
    ref_paths: list[str] | list[Path],
    detector: FaceDetector,
    cache_dir: Path | None = None,
) -> np.ndarray:
    paths = [Path(p) for p in ref_paths]
    if not paths:
        raise ValueError("No reference paths provided")

    h = _refs_hash(paths)
    if cache_dir is not None:
        cache = cache_dir / f".target_embedding_{h}.npy"
    else:
        cache = paths[0].resolve().parent / f".target_embedding_{h}.npy"

    if cache.exists():
        return np.load(cache)

    embeddings: list[np.ndarray] = []
    for p in paths:
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        faces = detector.detect_faces(img)
        if not faces:
            continue
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embeddings.append(largest.embedding)

    if not embeddings:
        raise ValueError("No faces found in any reference image")

    mean_emb = np.mean(embeddings, axis=0).astype(np.float32)
    norm = np.linalg.norm(mean_emb)
    if norm > 0:
        mean_emb = mean_emb / norm

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, mean_emb)
    return mean_emb
