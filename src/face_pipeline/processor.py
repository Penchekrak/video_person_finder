from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .detector import FaceDetector
from .matcher import match
from .models import Segment, TrackResult, VideoResult
from .tracker import FaceTracker, TrackState
from .clips import extract_video_clip, create_animated_thumbnail


def _rolling_median(sims: np.ndarray, window: int) -> np.ndarray:
    n = len(sims)
    if n == 0:
        return np.array([])
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        start = max(0, i - window + 1)
        out[i] = np.median(sims[start : i + 1])
    return out


def _run_length_segments(
    frame_indices: list[int],
    smoothed_sim: np.ndarray,
    threshold: float,
    fps: float,
    min_segment_frames: int,
) -> list[Segment]:
    mask = smoothed_sim > threshold
    segments: list[Segment] = []
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        if (j - i) >= min_segment_frames:
            start_idx = frame_indices[i]
            end_idx = frame_indices[j - 1]
            segments.append(
                Segment(
                    start_frame=start_idx,
                    end_frame=end_idx,
                    start_time_sec=round(start_idx / fps, 3) if fps > 0 else 0.0,
                    end_time_sec=round(end_idx / fps, 3) if fps > 0 else 0.0,
                )
            )
        i = j
    return segments


def process_video(
    video_path: str | Path,
    target_embedding: np.ndarray,
    detector: FaceDetector,
    similarity_threshold: float = 0.55,
    frame_skip: int = 1,
    min_segment_frames: int = 3,
    thumbnail_dir: Path | None = None,
    similarity_window: int = 5,
    progress_callback: Callable[[int, int], None] | None = None,
    extract_clips: bool = False,
    clips_dir: Path | None = None,
) -> VideoResult:
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened() and path.name.startswith("._"):
        fallback = path.parent / path.name[2:]
        if fallback.exists():
            path = fallback
            cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = frame_count / fps if fps > 0 else 0.0

    tracker = FaceTracker(fps=fps)
    thumb_dir = Path(thumbnail_dir) if thumbnail_dir else path.parent / "thumbnails"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    video_stem = path.stem

    frame_idx = -1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_skip > 1 and frame_idx % frame_skip != 0:
            continue

        if progress_callback and frame_idx % 100 == 0:
            progress_callback(frame_idx, frame_count)

        detections = detector.detect_faces(frame)
        tracked = tracker.update(detections, frame_idx)

        for tid, face in tracked:
            sim = match(face.embedding, target_embedding)
            quality = face.quality_scores.get("composite", 0.0) if face.quality_scores else 0.0
            tracker.record_similarity(tid, sim, face.bbox, quality, face.embedding)

    cap.release()

    target_tids: set[int] = set()
    for tid in tracker.all_track_ids():
        state = tracker.get_track_state(tid)
        if not state or not state.similarities:
            continue
        sims = np.array(state.similarities, dtype=np.float32)
        smoothed = _rolling_median(sims, similarity_window)
        if np.any(smoothed > similarity_threshold):
            target_tids.add(tid)

    def _top_k_thumb_specs(
        state: TrackState,
        smoothed: np.ndarray,
        is_target: bool,
        k: int,
    ) -> list[tuple[int, tuple[float, float, float, float]]]:
        indices = state.frame_indices
        bboxes = state.bboxes
        qualities = state.quality_scores
        if not indices or not bboxes or len(qualities) != len(indices):
            return []
        if is_target:
            high_mask = smoothed > similarity_threshold
            cand = [(indices[i], bboxes[i], qualities[i]) for i in range(len(indices)) if i < len(smoothed) and high_mask[i]]
        else:
            cand = [(indices[i], bboxes[i], qualities[i]) for i in range(len(indices)) if i < len(qualities)]
        cand.sort(key=lambda x: x[2], reverse=True)
        return [(c[0], c[1]) for c in cand[:k]]

    track_thumb_specs: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
    for tid in tracker.all_track_ids():
        state = tracker.get_track_state(tid)
        if not state or not state.similarities:
            continue
        sims = np.array(state.similarities, dtype=np.float32)
        smoothed = _rolling_median(sims, similarity_window)
        is_tgt = tid in target_tids
        k = 3 if is_tgt else 1
        specs = _top_k_thumb_specs(state, smoothed, is_tgt, k)
        if specs:
            track_thumb_specs[tid] = specs

    frames_to_extract: dict[int, list[tuple[int, tuple[float, float, float, float], Path]]] = {}
    for tid, specs in track_thumb_specs.items():
        for idx, (fidx, bbox) in enumerate(specs):
            out_path = thumb_dir / f"{video_stem}_track{tid}_{idx}.png"
            if fidx not in frames_to_extract:
                frames_to_extract[fidx] = []
            frames_to_extract[fidx].append((tid, bbox, out_path))

    if frames_to_extract:
        cap2 = cv2.VideoCapture(str(path))
        if cap2.isOpened():
            for frame_idx in sorted(frames_to_extract.keys()):
                cap2.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap2.read()
                if not ret:
                    continue
                h, w = frame.shape[:2]
                for tid, bbox, out_path in frames_to_extract[frame_idx]:
                    x1, y1, x2, y2 = (int(round(x)) for x in bbox)
                    x1, x2 = max(0, x1), min(w, x2)
                    y1, y2 = max(0, y1), min(h, y2)
                    if x2 > x1 and y2 > y1:
                        crop = frame[y1:y2, x1:x2]
                        cv2.imwrite(str(out_path), crop)
            cap2.release()

    track_thumbnails: dict[int, list[str]] = {}
    for tid, specs in track_thumb_specs.items():
        paths = [str(thumb_dir / f"{video_stem}_track{tid}_{idx}.png") for idx in range(len(specs))]
        track_thumbnails[tid] = paths

    tracks_out: list[TrackResult] = []
    for tid in tracker.all_track_ids():
        state = tracker.get_track_state(tid)
        if not state or not state.similarities:
            continue
        sims = np.array(state.similarities, dtype=np.float32)
        smoothed = _rolling_median(sims, similarity_window)
        segments = _run_length_segments(
            state.frame_indices,
            smoothed,
            similarity_threshold,
            fps,
            min_segment_frames,
        )
        is_tgt = len(segments) > 0
        
        if extract_clips and is_tgt and clips_dir:
            clips_dir.mkdir(parents=True, exist_ok=True)
            for seg_idx, segment in enumerate(segments):
                clip_path = extract_video_clip(
                    str(path),
                    segment,
                    clips_dir,
                    video_stem,
                    tid,
                    seg_idx,
                )
                if clip_path:
                    segment.clip_path = clip_path
                
                best_frame_idx = state.best_frame if hasattr(state, 'best_frame') else segment.start_frame
                anim_path = create_animated_thumbnail(
                    str(path),
                    segment,
                    best_frame_idx,
                    thumb_dir,
                    video_stem,
                    tid,
                )
                if anim_path:
                    segment.animated_thumbnail_path = anim_path
        
        qualities = np.array(state.quality_scores, dtype=np.float32) if state.quality_scores else np.array([0.0])
        max_quality = float(qualities.max()) if len(qualities) > 0 else 0.0
        mean_quality = float(qualities.mean()) if len(qualities) > 0 else 0.0
        
        representative_emb = None
        if state.embeddings and state.quality_scores:
            n = min(len(state.embeddings), len(state.quality_scores))
            if n > 0:
                embeddings = np.array(state.embeddings[:n], dtype=np.float32)
                quality_weights = np.array(state.quality_scores[:n], dtype=np.float32)
                quality_weights = quality_weights / (quality_weights.sum() + 1e-8)
                weighted_emb = np.sum(embeddings * quality_weights[:, np.newaxis], axis=0)
                norm = np.linalg.norm(weighted_emb)
                if norm > 0:
                    representative_emb = weighted_emb / norm
        
        thumbs = track_thumbnails.get(tid, [])
        thumb_path_str = thumbs[0] if thumbs else None
        
        tracks_out.append(
            TrackResult(
                track_id=tid,
                is_target=is_tgt,
                max_similarity=round(float(sims.max()), 4),
                mean_similarity=round(float(sims.mean()), 4),
                segments=segments,
                thumbnail_path=thumb_path_str,
                quality_score=max_quality,
                representative_embedding=representative_emb,
                top_thumbnails=thumbs,
                max_quality=max_quality,
                mean_quality=mean_quality,
            )
        )

    if progress_callback:
        progress_callback(frame_count, frame_count)

    return VideoResult(
        video_path=str(path.resolve()),
        fps=round(fps, 2),
        frame_count=frame_count,
        duration_sec=round(duration_sec, 2),
        tracks=tracks_out,
    )
