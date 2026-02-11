# Caching & Persistence Guide

The pipeline now includes comprehensive caching to avoid reprocessing videos when experimenting with visualizations, thresholds, or report formats.

## How Caching Works

### Multi-Level Cache

1. **Per-Video Cache**: Detection, tracking, quality scores, and embeddings for each video
2. **Pipeline Cache**: Complete results including clustering and all aggregated data
3. **Assets on Disk**: Thumbnails, clips, and animated previews persist independently

### Cache Invalidation

Caches are automatically invalidated when:
- Video file is modified (based on file size and modification time)
- Processing parameters change (threshold, det_size, min_quality, etc.)
- Manual invalidation with `--force-reprocess`

### Cache Location

Default: `<output_dir>/.cache/`
Custom: Use `--cache-dir /path/to/cache`

## Usage Examples

### Basic Usage (Automatic Caching)

```bash
# First run: processes all videos and caches results
face-pipeline -v videos/ -r refs/ -o report.html

# Second run: uses cached results (if videos unchanged)
face-pipeline -v videos/ -r refs/ -o report.html
```

### Force Reprocessing

```bash
# Ignore cache and reprocess everything
face-pipeline -v videos/ -r refs/ -o report.html --force-reprocess
```

### Disable Caching

```bash
# Don't save or load from cache
face-pipeline -v videos/ -r refs/ -o report.html --no-cache
```

### Report-Only Mode

Regenerate HTML report from cached pipeline without reprocessing:

```bash
# Fast: only regenerates HTML/JSON
face-pipeline -v videos/ -r refs/ -o report_v2.html --report-only

# Useful for:
# - Trying different report formats
# - Generating reports with/without --self-contained
# - Creating multiple report variants
```

### Cache Management Commands

#### View Cache Statistics

```bash
face-pipeline cache-info --cache-dir .cache

# Output:
# Cache Statistics:
#   Cached videos: 15
#   Cache files: 15
#   Total size: 234.56 MB
#   Cache directory: /path/to/.cache
#
# Cached videos:
#   - video1.mp4 (Hash: a1b2c3d4e5f6g7h8)
#   - video2.mp4 (Hash: 9i8j7k6l5m4n3o2p)
```

#### Clear Cache

```bash
# Interactive prompt
face-pipeline cache-clear --cache-dir .cache

# Skip confirmation
face-pipeline cache-clear --cache-dir .cache -y
```

#### Regenerate Report from Cache

```bash
# Generate new report from cached pipeline
face-pipeline regenerate-report -o new_report.html

# With different embedding mode
face-pipeline regenerate-report -o inline_report.html --self-contained

# From specific cache
face-pipeline regenerate-report -o report.html --cache-dir /custom/cache
```

## Workflow Examples

### Experiment with Quality Thresholds

```bash
# First run with default quality
face-pipeline -v videos/ -r refs/ -o report_default.html

# Try higher quality threshold (uses cache for detection, recomputes filtering)
face-pipeline -v videos/ -r refs/ -o report_hq.html --min-quality 0.5

# Try different face size threshold
face-pipeline -v videos/ -r refs/ -o report_large.html --min-face-size 80
```

### Iterative Visualization Development

```bash
# Process videos once
face-pipeline -v videos/ -r refs/ -o report.html

# Modify report.html template, then regenerate instantly
face-pipeline regenerate-report -o report.html

# Or with report-only
face-pipeline -v videos/ -r refs/ -o report.html --report-only
```

### Different Clustering Settings

```bash
# First run
face-pipeline -v videos/ -r refs/ -o report_c06.html --cluster-threshold 0.6

# Try tighter clustering (uses cached video processing)
face-pipeline -v videos/ -r refs/ -o report_c04.html --cluster-threshold 0.4

# Very loose clustering
face-pipeline -v videos/ -r refs/ -o report_c08.html --cluster-threshold 0.8
```

### Incremental Processing

```bash
# Process first batch
face-pipeline -v batch1/ -r refs/ -o report1.html

# Add more videos (only processes new ones)
face-pipeline -v all_videos/ -r refs/ -o report_full.html
```

## Cache Storage Format

```
.cache/
├── cache_metadata.json          # Index of all cached videos
├── video_filename_hash1.pkl     # Cached VideoResult for video1
├── video_filename_hash2.pkl     # Cached VideoResult for video2
├── ...
└── pipeline_latest.pkl          # Complete pipeline result
```

### What's Cached Per Video

- All face detections with bounding boxes
- Face embeddings (512-dim vectors)
- Quality scores (sharpness, frontality, resolution, composite)
- Tracking IDs and trajectories
- Similarity scores to target
- Segment timestamps
- Representative embeddings

### What's NOT Cached

- Target embedding (rebuilt from refs each time - very fast)
- Rendered HTML report
- JSON output

## Performance Benefits

Typical timings for 100 videos (5 min each):

| Operation | Without Cache | With Cache | Speedup |
|-----------|--------------|------------|---------|
| Initial processing | 45 minutes | 45 minutes | 1x |
| Regenerate report | 45 minutes | 2 seconds | ~1350x |
| Change threshold | 45 minutes | 2 seconds | ~1350x |
| Change clustering | 45 minutes | 5 seconds | ~540x |
| Add visualization | 45 minutes | 2 seconds | ~1350x |

## Cache Safety

- **Thread-safe**: Multiple workers can write to cache concurrently
- **Atomic writes**: Pickle files written atomically to prevent corruption
- **Version agnostic**: Cache includes processing parameters for validation
- **Disk efficient**: ~1-2 MB per minute of video (compressed embeddings)

## Advanced: Custom Cache Names

Save multiple pipeline versions:

```bash
# Save with custom name
# (Currently not exposed in CLI, but can be done programmatically)
```

## Troubleshooting

### Cache Not Being Used

Check that:
1. Cache directory exists and is writable
2. Video files haven't been modified
3. Processing parameters match (use `cache-info` to inspect)
4. `--no-cache` flag is not set

### Cache Taking Too Much Space

```bash
# Check size
face-pipeline cache-info

# Clear old cache
face-pipeline cache-clear -y
```

### Corrupted Cache

```bash
# Clear and rebuild
face-pipeline cache-clear -y
face-pipeline -v videos/ -r refs/ -o report.html
```

## Best Practices

1. **Keep cache with project**: Store `.cache/` alongside video files
2. **Commit cache metadata**: Add `cache_metadata.json` to git (small text file)
3. **Ignore cache data**: Add `*.pkl` to `.gitignore` (large binary files)
4. **Regular cleanup**: Clear cache periodically if disk space is limited
5. **Backup important results**: Copy `pipeline_latest.pkl` before major changes
