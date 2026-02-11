from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from .models import VideoResult, PipelineResult


def _compute_video_hash(video_path: Path) -> str:
    stat = video_path.stat()
    content = f"{video_path.name}:{stat.st_size}:{stat.st_mtime}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _sanitize_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)


class CacheManager:
    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.cache_dir / "cache_metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> dict[str, Any]:
        if self.metadata_file.exists():
            try:
                return json.loads(self.metadata_file.read_text())
            except Exception:
                return {}
        return {}
    
    def _save_metadata(self) -> None:
        self.metadata_file.write_text(json.dumps(self.metadata, indent=2))
    
    def get_video_cache_path(self, video_path: Path) -> Path:
        video_hash = _compute_video_hash(video_path)
        safe_name = _sanitize_filename(video_path.stem)
        return self.cache_dir / f"video_{safe_name}_{video_hash}.pkl"
    
    def is_video_cached(self, video_path: Path) -> bool:
        cache_path = self.get_video_cache_path(video_path)
        if not cache_path.exists():
            return False
        
        video_hash = _compute_video_hash(video_path)
        cached_hash = self.metadata.get(str(video_path), {}).get("hash")
        return video_hash == cached_hash
    
    def save_video_result(
        self,
        video_path: Path,
        result: VideoResult,
        processing_params: dict[str, Any] | None = None,
    ) -> None:
        cache_path = self.get_video_cache_path(video_path)
        video_hash = _compute_video_hash(video_path)
        
        cache_data = {
            "result": result,
            "params": processing_params or {},
        }
        
        with open(cache_path, "wb") as f:
            pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        self.metadata[str(video_path)] = {
            "hash": video_hash,
            "cache_path": str(cache_path),
            "params": processing_params or {},
        }
        self._save_metadata()
    
    def load_video_result(
        self,
        video_path: Path,
    ) -> tuple[VideoResult | None, dict[str, Any]]:
        if not self.is_video_cached(video_path):
            return None, {}
        
        cache_path = self.get_video_cache_path(video_path)
        try:
            with open(cache_path, "rb") as f:
                cache_data = pickle.load(f)
            return cache_data["result"], cache_data.get("params", {})
        except Exception:
            return None, {}
    
    def invalidate_video(self, video_path: Path) -> None:
        cache_path = self.get_video_cache_path(video_path)
        if cache_path.exists():
            cache_path.unlink()
        if str(video_path) in self.metadata:
            del self.metadata[str(video_path)]
            self._save_metadata()
    
    def clear_all(self) -> None:
        for cache_file in self.cache_dir.glob("video_*.pkl"):
            cache_file.unlink()
        self.metadata = {}
        self._save_metadata()
    
    def save_pipeline_result(
        self,
        result: PipelineResult,
        name: str = "latest",
    ) -> Path:
        cache_path = self.cache_dir / f"pipeline_{name}.pkl"
        with open(cache_path, "wb") as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
        return cache_path
    
    def load_pipeline_result(self, name: str = "latest") -> PipelineResult | None:
        cache_path = self.cache_dir / f"pipeline_{name}.pkl"
        if not cache_path.exists():
            return None
        try:
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    
    def list_cached_videos(self) -> list[tuple[str, dict[str, Any]]]:
        return [
            (video_path, info)
            for video_path, info in self.metadata.items()
        ]
    
    def get_cache_stats(self) -> dict[str, Any]:
        cache_files = list(self.cache_dir.glob("video_*.pkl"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            "cached_videos": len(self.metadata),
            "cache_files": len(cache_files),
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "cache_dir": str(self.cache_dir),
        }
