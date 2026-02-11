from __future__ import annotations

import cv2
import numpy as np


class QualityScores:
    def __init__(
        self,
        sharpness: float,
        frontality: float,
        resolution: float,
        composite: float,
    ):
        self.sharpness = sharpness
        self.frontality = frontality
        self.resolution = resolution
        self.composite = composite

    def to_dict(self) -> dict[str, float]:
        return {
            "sharpness": round(self.sharpness, 4),
            "frontality": round(self.frontality, 4),
            "resolution": round(self.resolution, 4),
            "composite": round(self.composite, 4),
        }


def compute_sharpness(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
) -> float:
    x1, y1, x2, y2 = (int(round(x)) for x in bbox)
    h, w = frame.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    crop_area = (x2 - x1) * (y2 - y1)
    normalized_sharpness = laplacian_var / (crop_area ** 0.5)
    
    return float(normalized_sharpness)


def compute_frontality_from_pose(pose: np.ndarray | None) -> float:
    if pose is None or len(pose) < 3:
        return 0.5
    
    yaw = abs(float(pose[1]))
    pitch = abs(float(pose[0]))
    
    yaw_norm = min(yaw / 90.0, 1.0)
    pitch_norm = min(pitch / 90.0, 1.0)
    
    frontality = 1.0 - (yaw_norm + pitch_norm) / 2.0
    return max(0.0, min(1.0, frontality))


def compute_frontality_from_landmarks(landmarks: np.ndarray | None) -> float:
    if landmarks is None or len(landmarks) < 5:
        return 0.5
    
    try:
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        nose = landmarks[2]
        
        left_dist = np.linalg.norm(left_eye - nose)
        right_dist = np.linalg.norm(right_eye - nose)
        
        if left_dist < 1e-6 or right_dist < 1e-6:
            return 0.5
        
        ratio = min(left_dist, right_dist) / max(left_dist, right_dist)
        
        eye_center = (left_eye + right_eye) / 2
        vertical_alignment = abs(left_eye[1] - right_eye[1]) / (np.linalg.norm(left_eye - right_eye) + 1e-6)
        
        frontality = ratio * (1.0 - min(vertical_alignment, 1.0))
        return max(0.0, min(1.0, frontality))
    except Exception:
        return 0.5


def compute_resolution(
    bbox: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
) -> float:
    x1, y1, x2, y2 = bbox
    face_width = x2 - x1
    face_height = y2 - y1
    
    if face_width <= 0 or face_height <= 0:
        return 0.0
    
    face_area = face_width * face_height
    frame_area = frame_width * frame_height
    
    if frame_area <= 0:
        return 0.0
    
    relative_area = face_area / frame_area
    
    min_dimension = min(face_width, face_height)
    
    resolution_score = min_dimension / 200.0
    resolution_score = min(resolution_score, 1.0)
    
    combined_score = (relative_area * 100.0 + resolution_score) / 2.0
    
    return float(min(combined_score, 1.0))


def compute_composite_quality(
    sharpness: float,
    frontality: float,
    resolution: float,
    detector_confidence: float,
    weights: tuple[float, float, float, float] = (0.3, 0.3, 0.2, 0.2),
) -> float:
    w_sharp, w_front, w_res, w_conf = weights
    
    sharpness_norm = min(sharpness / 10.0, 1.0)
    
    composite = (
        w_sharp * sharpness_norm +
        w_front * frontality +
        w_res * resolution +
        w_conf * detector_confidence
    )
    
    return max(0.0, min(1.0, composite))


def assess_face_quality(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    landmarks: np.ndarray | None,
    pose: np.ndarray | None,
    detector_confidence: float,
    quality_weights: tuple[float, float, float, float] = (0.3, 0.3, 0.2, 0.2),
) -> QualityScores:
    h, w = frame.shape[:2]
    
    sharpness = compute_sharpness(frame, bbox)
    
    frontality_pose = compute_frontality_from_pose(pose)
    frontality_landmarks = compute_frontality_from_landmarks(landmarks)
    frontality = (frontality_pose + frontality_landmarks) / 2.0
    
    resolution = compute_resolution(bbox, w, h)
    
    composite = compute_composite_quality(
        sharpness,
        frontality,
        resolution,
        detector_confidence,
        quality_weights,
    )
    
    return QualityScores(
        sharpness=sharpness,
        frontality=frontality,
        resolution=resolution,
        composite=composite,
    )
