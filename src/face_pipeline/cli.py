from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _discover_files(path: Path, extensions: set[str]) -> list[Path]:
    def ok(p: Path) -> bool:
        return p.suffix.lower() in extensions and not p.name.startswith("._")
    if path.is_file():
        return [path] if ok(path) else []
    return sorted(p for p in path.iterdir() if ok(p))


def _process_one(
    video_path: str,
    target_embedding_path: str,
    threshold: float,
    frame_skip: int,
    det_size: int,
    min_segment_frames: int,
    thumbnail_dir: str,
    show_progress: bool,
    min_face_size: int,
    min_quality: float,
    extract_clips: bool,
    clips_dir: str,
    cache_manager: "CacheManager | None" = None,
    force_reprocess: bool = False,
) -> "VideoResult":
    import numpy as np

    from .detector import FaceDetector
    from .models import VideoResult
    from .processor import process_video
    from .cache import CacheManager

    video_path_obj = Path(video_path)
    
    processing_params = {
        "threshold": threshold,
        "frame_skip": frame_skip,
        "det_size": det_size,
        "min_segment_frames": min_segment_frames,
        "min_face_size": min_face_size,
        "min_quality": min_quality,
    }
    
    if cache_manager and not force_reprocess:
        cached_result, cached_params = cache_manager.load_video_result(video_path_obj)
        if cached_result is not None:
            params_match = all(
                cached_params.get(k) == v for k, v in processing_params.items()
            )
            if params_match:
                if show_progress:
                    print(f"\r  {video_path_obj.name}: loaded from cache")
                return cached_result
            elif show_progress:
                print(f"\r  {video_path_obj.name}: cache invalid (params changed), reprocessing")

    target_embedding = np.load(target_embedding_path)
    detector = FaceDetector(
        det_size=(det_size, det_size),
        min_face_size=min_face_size,
        min_quality=min_quality,
    )

    def progress(current: int, total: int) -> None:
        if show_progress and total > 0:
            pct = current * 100 // total
            print(f"\r  {Path(video_path).name}: {pct}%", end="", flush=True)

    result = process_video(
        video_path,
        target_embedding,
        detector,
        similarity_threshold=threshold,
        frame_skip=frame_skip,
        min_segment_frames=min_segment_frames,
        thumbnail_dir=Path(thumbnail_dir),
        progress_callback=progress if show_progress else None,
        extract_clips=extract_clips,
        clips_dir=Path(clips_dir) if extract_clips else None,
    )
    
    if cache_manager:
        cache_manager.save_video_result(video_path_obj, result, processing_params)
    
    if show_progress:
        print()
    return result


@app.callback(invoke_without_command=True)
def main(
    videos: Path = typer.Option(
        ..., "--videos", "-v", exists=True, path_type=Path,
        help="Directory or single video file",
    ),
    refs: Path = typer.Option(
        ..., "--refs", "-r", exists=True, path_type=Path,
        help="Directory or single reference image",
    ),
    output: Path = typer.Option(
        Path("report.html"), "--output", "-o", path_type=Path,
        help="Output HTML report path",
    ),
    json_output: Path | None = typer.Option(
        None, "--json", "-j", path_type=Path,
        help="Optional JSON output path",
    ),
    threshold: float = typer.Option(
        0.55, "--threshold", "-t", min=0.0, max=1.0,
        help="Similarity threshold (0-1)",
    ),
    det_size: int = typer.Option(
        640, "--det-size", min=320, max=1280,
        help="Detection input size (pixels)",
    ),
    frame_skip: int = typer.Option(
        1, "--frame-skip", "-s", min=1,
        help="Process every Nth frame",
    ),
    min_segment: int = typer.Option(
        3, "--min-segment", min=1,
        help="Minimum frames for a valid segment",
    ),
    workers: int = typer.Option(
        1, "--workers", "-w", min=1,
        help="Parallel video workers",
    ),
    name: str = typer.Option(
        "Target", "--name", "-n",
        help="Target person name for report",
    ),
    quiet: bool = typer.Option(
        False, "--quiet", "-q",
        help="Suppress progress output",
    ),
    min_face_size: int = typer.Option(
        40, "--min-face-size", min=20,
        help="Minimum face size in pixels",
    ),
    min_quality: float = typer.Option(
        0.0, "--min-quality", min=0.0, max=1.0,
        help="Minimum composite quality score (0-1)",
    ),
    no_clips: bool = typer.Option(
        False, "--no-clips",
        help="Skip video clip extraction",
    ),
    self_contained: bool = typer.Option(
        False, "--self-contained",
        help="Embed all assets as base64 in HTML",
    ),
    cluster_threshold: float = typer.Option(
        0.6, "--cluster-threshold", min=0.0, max=2.0,
        help="Distance threshold for person clustering",
    ),
    use_cache: bool = typer.Option(
        True, "--cache/--no-cache",
        help="Enable/disable result caching",
    ),
    force_reprocess: bool = typer.Option(
        False, "--force-reprocess",
        help="Reprocess videos even if cached",
    ),
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir",
        help="Cache directory (default: output_dir/.cache)",
    ),
    report_only: bool = typer.Option(
        False, "--report-only",
        help="Generate report from cached data without processing",
    ),
    cache_stats: bool = typer.Option(
        False, "--cache-stats",
        help="Show cache statistics and exit",
    ),
    clear_cache: bool = typer.Option(
        False, "--clear-cache",
        help="Clear all cached data and exit",
    ),
) -> None:
    from .report import render_html, write_json
    from .cache import CacheManager

    output_dir = Path(output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_manager = None
    if use_cache:
        actual_cache_dir = cache_dir if cache_dir else output_dir / ".cache"
        cache_manager = CacheManager(actual_cache_dir)
        if cache_stats:
            stats = cache_manager.get_cache_stats()
            typer.echo("Cache Statistics:")
            typer.echo(f"  Cached videos: {stats['cached_videos']}")
            typer.echo(f"  Cache files: {stats['cache_files']}")
            typer.echo(f"  Total size: {stats['total_size_mb']} MB")
            typer.echo(f"  Cache directory: {stats['cache_dir']}")
            return
        if clear_cache:
            cache_manager.clear_all()
            typer.echo("Cache cleared")
            return

    if report_only and cache_manager:
        cached_pipeline = cache_manager.load_pipeline_result()
        if cached_pipeline:
            if not quiet:
                typer.echo("Regenerating report from cached pipeline result...")
            render_html(cached_pipeline, output, self_contained=self_contained)
            if not quiet:
                typer.echo(f"HTML report: {output}")
            if json_output:
                write_json(cached_pipeline, json_output)
                if not quiet:
                    typer.echo(f"JSON output: {json_output}")
            return
        typer.echo("No cached pipeline result found. Run without --report-only first.", err=True)
        raise typer.Exit(1)

    ref_paths = _discover_files(refs, IMAGE_EXTENSIONS)
    if not ref_paths:
        raise typer.BadParameter(f"No images found in {refs}")

    video_list = _discover_files(videos, VIDEO_EXTENSIONS)
    if not video_list:
        raise typer.BadParameter(f"No videos found in {videos}")

    if not quiet:
        typer.echo(f"Found {len(ref_paths)} reference image(s), {len(video_list)} video(s)")

    from .detector import FaceDetector
    from .embedding import build_target_embedding
    from .models import PipelineResult
    from .cluster import cluster_tracks, assign_cluster_ids_to_tracks

    if not quiet:
        typer.echo("Building target embedding...")

    detector = FaceDetector(
        det_size=(det_size, det_size),
        min_face_size=min_face_size,
        min_quality=min_quality,
    )
    target_embedding = build_target_embedding(ref_paths, detector, cache_dir=output_dir)

    import numpy as np

    emb_path = output_dir / ".target_embedding_cli.npy"
    np.save(emb_path, target_embedding)
    thumbnail_dir = str(output_dir / "thumbnails")
    clips_dir = str(output_dir / "clips")
    extract_clips = not no_clips

    show_progress = not quiet and workers == 1

    if workers == 1:
        results = []
        for vp in video_list:
            if not quiet:
                typer.echo(f"Processing {vp.name}...")
            vr = _process_one(
                str(vp),
                str(emb_path),
                threshold,
                frame_skip,
                det_size,
                min_segment,
                thumbnail_dir,
                show_progress,
                min_face_size,
                min_quality,
                extract_clips,
                clips_dir,
                cache_manager,
                force_reprocess,
            )
            results.append(vr)
    else:
        if not quiet:
            typer.echo(f"Processing {len(video_list)} videos with {workers} workers...")
        results = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _process_one,
                    str(vp),
                    str(emb_path),
                    threshold,
                    frame_skip,
                    det_size,
                    min_segment,
                    thumbnail_dir,
                    False,
                    min_face_size,
                    min_quality,
                    extract_clips,
                    clips_dir,
                    cache_manager,
                    force_reprocess,
                ): vp
                for vp in video_list
            }
            for fut in as_completed(futures):
                vp = futures[fut]
                try:
                    results.append(fut.result())
                    if not quiet:
                        typer.echo(f"  Completed: {vp.name}")
                except Exception as e:
                    typer.echo(f"  Failed: {vp.name} - {e}", err=True)

    results.sort(key=lambda r: r.video_path)

    if not quiet:
        typer.echo("Clustering faces across videos...")
    
    clusters = cluster_tracks(results, target_embedding, distance_threshold=cluster_threshold)
    assign_cluster_ids_to_tracks(results, clusters)
    
    if not quiet:
        typer.echo(f"Found {len(clusters)} unique people")

    pipeline_result = PipelineResult(
        target_name=name,
        similarity_threshold=threshold,
        videos=results,
        clusters=clusters,
    )
    
    if cache_manager:
        cache_manager.save_pipeline_result(pipeline_result)
        if not quiet:
            typer.echo("Pipeline result saved to cache")

    render_html(pipeline_result, output, self_contained=self_contained)
    if not quiet:
        typer.echo(f"HTML report: {output}")

    if json_output:
        write_json(pipeline_result, json_output)
        if not quiet:
            typer.echo(f"JSON output: {json_output}")

    target_videos = [v for v in results if any(t.is_target for t in v.tracks)]
    if not quiet:
        typer.echo(f"Target found in {len(target_videos)}/{len(results)} video(s)")


@app.command("cache-info")
def cache_info_command(
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir",
        help="Cache directory (default: .cache in current dir)",
    ),
) -> None:
    from .cache import CacheManager
    
    actual_cache_dir = cache_dir if cache_dir else Path.cwd() / ".cache"
    cache_manager = CacheManager(actual_cache_dir)
    
    stats = cache_manager.get_cache_stats()
    typer.echo("Cache Statistics:")
    typer.echo(f"  Cached videos: {stats['cached_videos']}")
    typer.echo(f"  Cache files: {stats['cache_files']}")
    typer.echo(f"  Total size: {stats['total_size_mb']} MB")
    typer.echo(f"  Cache directory: {stats['cache_dir']}")
    
    typer.echo("\nCached videos:")
    for video_path, info in cache_manager.list_cached_videos():
        typer.echo(f"  - {Path(video_path).name}")
        typer.echo(f"    Hash: {info.get('hash', 'unknown')}")
        if info.get('params'):
            typer.echo(f"    Params: {info['params']}")


@app.command("cache-clear")
def cache_clear_command(
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir",
        help="Cache directory (default: .cache in current dir)",
    ),
    confirm: bool = typer.Option(
        False, "--yes", "-y",
        help="Skip confirmation prompt",
    ),
) -> None:
    from .cache import CacheManager
    
    actual_cache_dir = cache_dir if cache_dir else Path.cwd() / ".cache"
    cache_manager = CacheManager(actual_cache_dir)
    
    stats = cache_manager.get_cache_stats()
    if stats['cached_videos'] == 0:
        typer.echo("Cache is empty")
        return
    
    if not confirm:
        typer.echo(f"This will delete {stats['cached_videos']} cached video(s) ({stats['total_size_mb']} MB)")
        if not typer.confirm("Are you sure?"):
            typer.echo("Cancelled")
            return
    
    cache_manager.clear_all()
    typer.echo("Cache cleared")


@app.command("regenerate-report")
def regenerate_report_command(
    output: Path = typer.Option(
        Path("report.html"), "--output", "-o", path_type=Path,
        help="Output HTML report path",
    ),
    json_output: Path | None = typer.Option(
        None, "--json", "-j", path_type=Path,
        help="Optional JSON output path",
    ),
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir",
        help="Cache directory (default: output parent/.cache)",
    ),
    self_contained: bool = typer.Option(
        False, "--self-contained",
        help="Embed all assets as base64 in HTML",
    ),
    pipeline_name: str = typer.Option(
        "latest", "--pipeline",
        help="Pipeline cache name to load",
    ),
) -> None:
    from .cache import CacheManager
    from .report import render_html, write_json
    
    output_dir = Path(output).parent
    actual_cache_dir = cache_dir if cache_dir else output_dir / ".cache"
    cache_manager = CacheManager(actual_cache_dir)
    
    pipeline_result = cache_manager.load_pipeline_result(pipeline_name)
    if not pipeline_result:
        typer.echo(f"No cached pipeline result found: {pipeline_name}", err=True)
        typer.echo(f"Cache directory: {actual_cache_dir}", err=True)
        raise typer.Exit(1)
    
    typer.echo(f"Regenerating report from cached pipeline: {pipeline_name}")
    
    render_html(pipeline_result, output, self_contained=self_contained)
    typer.echo(f"HTML report: {output}")
    
    if json_output:
        write_json(pipeline_result, json_output)
        typer.echo(f"JSON output: {json_output}")


if __name__ == "__main__":
    app()
