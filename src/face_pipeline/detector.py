from __future__ import annotations

import numpy as np

from .models import FaceDetection
from .quality import assess_face_quality


class FaceDetector:
    def __init__(
        self,
        name: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
        providers: list[str] | None = None,
        min_quality: float = 0.0,
        min_face_size: int = 40,
        quality_weights: tuple[float, float, float, float] = (0.3, 0.3, 0.2, 0.2),
    ) -> None:
        if providers is None:
            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        from insightface.app import FaceAnalysis

        self._app = FaceAnalysis(name=name, providers=providers)
        self._app.prepare(ctx_id=0, det_size=det_size)
        self._det_size = det_size
        self._min_quality = min_quality
        self._min_face_size = min_face_size
        self._quality_weights = quality_weights

    def detect_faces(self, frame: np.ndarray) -> list[FaceDetection]:
        h, w = frame.shape[:2]
        scale_x, scale_y = 1.0, 1.0
        if (w, h) != self._det_size:
            import cv2

            scaled = cv2.resize(frame, self._det_size)
            faces = self._app.get(scaled)
            scale_x, scale_y = w / self._det_size[0], h / self._det_size[1]
        else:
            faces = self._app.get(frame)

        result: list[FaceDetection] = []
        for f in faces:
            bbox = f.bbox
            if bbox is None or len(bbox) != 4:
                continue
            emb = f.embedding
            if emb is None:
                continue
            conf = float(getattr(f, "det_score", 1.0) or 1.0)
            
            if scale_x != 1.0 or scale_y != 1.0:
                bbox = (
                    float(bbox[0] * scale_x),
                    float(bbox[1] * scale_y),
                    float(bbox[2] * scale_x),
                    float(bbox[3] * scale_y),
                )
            else:
                bbox = tuple(float(x) for x in bbox)
            
            face_width = bbox[2] - bbox[0]
            face_height = bbox[3] - bbox[1]
            min_dim = min(face_width, face_height)
            if min_dim < self._min_face_size:
                continue
            
            landmarks = None
            if hasattr(f, "kps") and f.kps is not None:
                kps = f.kps
                if scale_x != 1.0 or scale_y != 1.0:
                    landmarks = np.array([
                        [kp[0] * scale_x, kp[1] * scale_y]
                        for kp in kps
                    ], dtype=np.float32)
                else:
                    landmarks = np.asarray(kps, dtype=np.float32)
            
            pose = None
            if hasattr(f, "pose") and f.pose is not None:
                pose = np.asarray(f.pose, dtype=np.float32)
            
            quality = assess_face_quality(
                frame,
                bbox,
                landmarks,
                pose,
                conf,
                self._quality_weights,
            )
            
            if quality.composite < self._min_quality:
                continue
            
            result.append(
                FaceDetection(
                    bbox=bbox,
                    embedding=np.asarray(emb, dtype=np.float32),
                    detector_confidence=conf,
                    landmarks=landmarks,
                    pose=pose,
                    quality_scores=quality.to_dict(),
                )
            )
        return result
