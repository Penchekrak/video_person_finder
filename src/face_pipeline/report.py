from __future__ import annotations

import base64
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .models import PipelineResult, VideoResult, PersonCluster


def _resolve_asset_path(path: str | None, report_dir: Path | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute() and report_dir is not None:
        p = report_dir / p
    if not p.exists():
        return None
    return p


def _thumbnail_data_url(
    path: str | None,
    self_contained: bool = True,
    report_dir: Path | None = None,
) -> str:
    resolved = _resolve_asset_path(path, report_dir)
    if resolved is None:
        return ""
    if self_contained:
        return f"data:image/png;base64,{base64.b64encode(resolved.read_bytes()).decode()}"
    try:
        return str(resolved.relative_to(report_dir)) if report_dir else str(resolved.name)
    except ValueError:
        return str(resolved.name)


def _clip_path_or_url(
    path: str | None,
    self_contained: bool = False,
    report_dir: Path | None = None,
) -> str:
    if not path:
        return ""
    resolved = _resolve_asset_path(path, report_dir)
    if resolved is None:
        return ""
    if self_contained:
        return ""
    try:
        return str(resolved.relative_to(report_dir)) if report_dir else str(resolved.name)
    except ValueError:
        return str(resolved.name)


def _video_summary(
    v: VideoResult,
    self_contained: bool = True,
    report_dir: Path | None = None,
) -> dict:
    target_sec = sum(
        seg.end_time_sec - seg.start_time_sec
        for t in v.tracks if t.is_target
        for seg in t.segments
    )
    return {
        "video_path": v.video_path,
        "path_short": Path(v.video_path).name,
        "duration_sec": v.duration_sec,
        "target_presence_sec": round(target_sec, 2),
        "fps": v.fps,
        "frame_count": v.frame_count,
        "tracks": [
            {
                "track_id": t.track_id,
                "is_target": t.is_target,
                "max_similarity": t.max_similarity,
                "mean_similarity": t.mean_similarity,
                "max_quality": t.max_quality,
                "mean_quality": t.mean_quality,
                "cluster_id": t.cluster_id,
                "segments": [
                    {
                        "start_time_sec": s.start_time_sec,
                        "end_time_sec": s.end_time_sec,
                        "start_frame": s.start_frame,
                        "end_frame": s.end_frame,
                        "clip_path": _clip_path_or_url(s.clip_path, self_contained, report_dir),
                        "animated_thumbnail": _thumbnail_data_url(s.animated_thumbnail_path, self_contained, report_dir),
                    }
                    for s in t.segments
                ],
                "thumbnail_data_url": _thumbnail_data_url(t.thumbnail_path, self_contained, report_dir),
                "top_thumbnails": [_thumbnail_data_url(p, self_contained, report_dir) for p in t.top_thumbnails],
            }
            for t in v.tracks
        ],
    }


def _cluster_summary(
    c: PersonCluster,
    self_contained: bool = True,
    report_dir: Path | None = None,
) -> dict:
    return {
        "cluster_id": c.cluster_id,
        "is_target": c.is_target,
        "mean_similarity": round(c.mean_similarity_to_target, 4),
        "total_appearances": c.total_appearances,
        "video_count": c.video_count,
        "max_quality": round(c.max_quality, 4),
        "thumbnail_data_url": _thumbnail_data_url(c.best_thumbnail_path, self_contained, report_dir),
        "track_ids": [(Path(vp).name, tid) for vp, tid in c.track_ids],
    }


def _find_template_dir() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "templates",
        pkg_dir.parent / "templates",
        pkg_dir.parent.parent / "templates",
    ]
    for c in candidates:
        if (c / "report.html").exists():
            return c
    raise FileNotFoundError("Cannot find templates/report.html")


def render_html(
    result: PipelineResult,
    output_path: str | Path,
    template_path: str | Path | None = None,
    self_contained: bool = True,
) -> None:
    if template_path is None:
        template_path = _find_template_dir()
    env = Environment(
        loader=FileSystemLoader(str(template_path)),
        autoescape=select_autoescape(),
    )
    template = env.get_template("report.html")

    report_dir = Path(output_path).resolve().parent

    videos_data = [_video_summary(v, self_contained, report_dir) for v in result.videos]
    total_target_sec = sum(v["target_presence_sec"] for v in videos_data)
    
    clusters_data = [_cluster_summary(c, self_contained, report_dir) for c in result.clusters]
    
    total_people = len(result.clusters)
    total_tracks = sum(len(v.tracks) for v in result.videos)
    total_duration = sum(v.duration_sec for v in result.videos)

    html = template.render(
        target_name=result.target_name,
        similarity_threshold=result.similarity_threshold,
        total_videos=len(result.videos),
        total_target_presence_sec=round(total_target_sec, 2),
        total_people=total_people,
        total_tracks=total_tracks,
        total_duration=round(total_duration, 2),
        videos=videos_data,
        clusters=clusters_data,
        self_contained=self_contained,
    )
    Path(output_path).write_text(html, encoding="utf-8")


def write_json(result: PipelineResult, output_path: str | Path) -> None:
    Path(output_path).write_text(result.model_dump_json(indent=2), encoding="utf-8")
