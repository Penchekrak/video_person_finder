from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .models import Segment


def extract_video_clip(
    video_path: str,
    segment: Segment,
    output_dir: Path,
    video_stem: str,
    track_id: int,
    segment_idx: int,
    max_duration: float = 10.0,
) -> str | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    
    start_time = segment.start_time_sec
    duration = segment.end_time_sec - segment.start_time_sec
    
    if duration > max_duration:
        duration = max_duration
    
    output_path = output_dir / f"{video_stem}_track{track_id}_seg{segment_idx}.mp4"
    
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-ss", str(start_time),
            "-t", str(duration),
            "-i", video_path,
            "-c", "copy",
            "-avoid_negative_ts", "1",
            str(output_path),
        ]
        
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
        
        if result.returncode == 0 and output_path.exists():
            return str(output_path)
        
        cmd_recode = [
            "ffmpeg",
            "-y",
            "-ss", str(start_time),
            "-t", str(duration),
            "-i", video_path,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-c:a", "aac",
            str(output_path),
        ]
        
        result = subprocess.run(
            cmd_recode,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
        )
        
        if result.returncode == 0 and output_path.exists():
            return str(output_path)
        
        return None
        
    except (subprocess.TimeoutExpired, FileNotFoundError, Exception):
        return None


def create_animated_thumbnail(
    video_path: str,
    segment: Segment,
    best_frame_idx: int,
    output_dir: Path,
    video_stem: str,
    track_id: int,
    duration: float = 2.0,
    fps: int = 5,
) -> str | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    
    start_frame = max(0, best_frame_idx - int(duration * video_fps / 2))
    end_frame = best_frame_idx + int(duration * video_fps / 2)
    
    frames: list[Image.Image] = []
    frame_idx = 0
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    frame_interval = max(1, int(video_fps / fps))
    
    while frame_idx < (end_frame - start_frame) and len(frames) < fps * duration:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % frame_interval == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            max_size = 200
            h, w = rgb_frame.shape[:2]
            scale = min(max_size / w, max_size / h)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(rgb_frame, (new_w, new_h))
            pil_img = Image.fromarray(resized)
            frames.append(pil_img)
        
        frame_idx += 1
    
    cap.release()
    
    if not frames:
        return None
    
    output_path = output_dir / f"{video_stem}_track{track_id}_anim.webp"
    
    try:
        frames[0].save(
            output_path,
            format="WebP",
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            quality=80,
        )
        return str(output_path)
    except Exception:
        return None
