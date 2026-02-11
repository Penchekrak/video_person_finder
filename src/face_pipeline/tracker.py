from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import supervision as sv

from .models import FaceDetection


MAX_EMBEDDINGS_PER_TRACK = 2000


@dataclass
class TrackState:
    similarities: list[float] = field(default_factory=list)
    frame_indices: list[int] = field(default_factory=list)
    quality_scores: list[float] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)
    bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    best_frame: int = 0
    best_similarity: float = 0.0
    best_bbox: tuple[float, float, float, float] | None = None


class FaceTracker:
    def __init__(
        self,
        fps: float,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
    ) -> None:
        self._tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            frame_rate=fps,
        )
        self._tracks: dict[int, TrackState] = {}

    def update(
        self,
        detections: list[FaceDetection],
        frame_idx: int,
    ) -> list[tuple[int, FaceDetection]]:
        if not detections:
            det = sv.Detections.empty()
        else:
            xyxy = np.array([d.bbox for d in detections], dtype=np.float32)
            conf = np.array([d.detector_confidence for d in detections], dtype=np.float32)
            det = sv.Detections(xyxy=xyxy, confidence=conf)

        tracked = self._tracker.update_with_detections(det)

        if tracked.tracker_id is None or len(tracked.tracker_id) == 0:
            return []

        result: list[tuple[int, FaceDetection]] = []
        for i, tid in enumerate(tracked.tracker_id):
            if tid is None:
                continue
            tid = int(tid)
            if i < len(detections):
                result.append((tid, detections[i]))
                if tid not in self._tracks:
                    self._tracks[tid] = TrackState()
                self._tracks[tid].frame_indices.append(frame_idx)
        return result

    def record_similarity(
        self,
        track_id: int,
        similarity: float,
        bbox: tuple[float, float, float, float],
        quality_score: float = 0.0,
        embedding: np.ndarray | None = None,
    ) -> None:
        state = self._tracks.get(track_id)
        if state is None:
            return
        state.similarities.append(similarity)
        state.quality_scores.append(quality_score)
        state.bboxes.append(bbox)
        if embedding is not None:
            if len(state.embeddings) < MAX_EMBEDDINGS_PER_TRACK:
                state.embeddings.append(embedding.copy())
        if similarity > state.best_similarity:
            state.best_similarity = similarity
            state.best_frame = state.frame_indices[-1] if state.frame_indices else 0
            state.best_bbox = bbox

    def get_track_state(self, track_id: int) -> TrackState | None:
        return self._tracks.get(track_id)

    def all_track_ids(self) -> set[int]:
        return set(self._tracks.keys())
