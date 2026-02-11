from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, PlainSerializer


NumpyArray = Annotated[
    np.ndarray,
    PlainSerializer(lambda x: x.tolist(), return_type=list),
]


class FaceDetection(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    bbox: tuple[float, float, float, float]
    embedding: NumpyArray
    detector_confidence: float
    landmarks: NumpyArray | None = None
    pose: NumpyArray | None = None
    quality_scores: dict[str, float] | None = None


class Segment(BaseModel):
    start_frame: int
    end_frame: int
    start_time_sec: float
    end_time_sec: float
    clip_path: str | None = None
    animated_thumbnail_path: str | None = None


class TrackResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    track_id: int
    is_target: bool
    max_similarity: float
    mean_similarity: float
    segments: list[Segment]
    thumbnail_path: str | None = None
    quality_score: float = 0.0
    representative_embedding: NumpyArray | None = None
    top_thumbnails: list[str] = []
    cluster_id: int | None = None
    max_quality: float = 0.0
    mean_quality: float = 0.0


class VideoResult(BaseModel):
    video_path: str
    fps: float
    frame_count: int
    duration_sec: float
    tracks: list[TrackResult]


class PersonCluster(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    cluster_id: int
    track_ids: list[tuple[str, int]]
    representative_embedding: NumpyArray | None = None
    best_thumbnail_path: str | None = None
    is_target: bool = False
    mean_similarity_to_target: float = 0.0
    total_appearances: int = 0
    video_count: int = 0
    max_quality: float = 0.0


class PipelineResult(BaseModel):
    target_name: str
    similarity_threshold: float
    videos: list[VideoResult]
    clusters: list[PersonCluster] = []
