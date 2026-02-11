# Face Pipeline - Advanced Video Person Finder

A production-ready face recognition pipeline with quality filtering, clustering, and interactive reporting.

## Features

### Face Quality Assessment
- **Sharpness detection** using Laplacian variance
- **Frontality scoring** from 3D pose estimation and landmark symmetry  
- **Resolution filtering** based on face size (absolute and relative)
- **Composite quality scores** with configurable weights
- Best-shot selection prioritizes quality over similarity

### Person Re-identification
- **Cross-video clustering** identifies the same person across multiple videos
- Quality-weighted representative embeddings per track
- Configurable clustering thresholds
- Automatic target person identification

### Video Processing
- InsightFace `buffalo_l` for detection and embedding
- ByteTrack for robust multi-object tracking
- Quality-based filtering drops poor frames
- **Video clip extraction** for target segments (FFmpeg)
- **Animated WebP previews** for quick review

### Interactive HTML Report
- **Tabbed interface**: Dashboard, Person Gallery, Video Details
- **Person Gallery**: Grid view of all unique people with stats
- **Client-side filtering/sorting**: Search, filter by target, sort by quality
- **Lightbox image viewer**: Click thumbnails to enlarge
- **Quality visualization**: Progress bars for quality metrics
- **Video links**: Direct links to original files and extracted clips
- **Top-K thumbnails**: Multiple shots per person for better representation

### Caching & Persistence
- **Per-video caching**: Detection, tracking, embeddings saved to disk
- **Pipeline caching**: Complete results persist for instant report regeneration
- **Smart invalidation**: Auto-detects video changes and parameter updates
- **Report-only mode**: Regenerate HTML without reprocessing
- **Cache management**: Built-in commands for inspection and cleanup

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- Python 3.9+
- FFmpeg (for video clip extraction)
- 8GB+ RAM recommended

## Quick Start

```bash
# Basic usage
face-pipeline -v videos/ -r reference_faces/ -o report.html

# High quality mode
face-pipeline -v videos/ -r refs/ -o report.html \
  --min-quality 0.3 \
  --min-face-size 60

# Skip clip extraction (faster)
face-pipeline -v videos/ -r refs/ -o report.html --no-clips

# Regenerate report from cache (instant)
face-pipeline -v videos/ -r refs/ -o report.html --report-only
```

## CLI Options

### Input/Output
- `-v, --videos PATH`: Video directory or file (required)
- `-r, --refs PATH`: Reference image directory or file (required)
- `-o, --output PATH`: Output HTML report path (default: report.html)
- `-j, --json PATH`: Optional JSON output

### Processing
- `-t, --threshold FLOAT`: Similarity threshold 0-1 (default: 0.55)
- `-s, --frame-skip INT`: Process every Nth frame (default: 1)
- `--det-size INT`: Detection input size in pixels (default: 640)
- `--min-segment INT`: Minimum frames for valid segment (default: 3)
- `-w, --workers INT`: Parallel video workers (default: 1)

### Quality Filtering
- `--min-face-size INT`: Minimum face dimension in pixels (default: 40)
- `--min-quality FLOAT`: Minimum composite quality 0-1 (default: 0.0)

### Features
- `--no-clips`: Skip video clip extraction
- `--cluster-threshold FLOAT`: Person clustering distance (default: 0.6)
- `--self-contained`: Embed assets as base64 in HTML

### Caching
- `--cache / --no-cache`: Enable/disable caching (default: enabled)
- `--cache-dir PATH`: Custom cache directory
- `--force-reprocess`: Ignore cache and reprocess
- `--report-only`: Generate report from cache without processing
- `--cache-stats`: Show cache statistics and exit
- `--clear-cache`: Clear all cached data and exit

### Utility
- `-n, --name TEXT`: Target person name for report (default: "Target")
- `-q, --quiet`: Suppress progress output

## Commands

### Default: Process and Report
```bash
face-pipeline -v videos/ -r refs/ -o report.html
```

### Cache Management
```bash
# View cache statistics
face-pipeline cache-info

# Clear cache
face-pipeline cache-clear

# Regenerate report from cache
face-pipeline regenerate-report -o new_report.html
```

## Output Structure

```
output_dir/
├── report.html              # Interactive HTML report
├── report.json              # Optional JSON export
├── .cache/                  # Cached processing results
│   ├── cache_metadata.json
│   ├── video_*.pkl
│   └── pipeline_latest.pkl
├── thumbnails/              # Face thumbnails
│   ├── video_track0_0.png
│   ├── video_track0_1.png
│   └── video_track0_anim.webp
└── clips/                   # Extracted video clips
    └── video_track0_seg0.mp4
```

## Report Features

### Dashboard Tab
- Video summary table with target presence timelines
- Clickable rows to jump to video details
- Search and sort functionality

### Person Gallery Tab
- Grid view of all unique people found
- Thumbnail, appearance count, quality score
- Filter by target/non-target
- Sort by similarity, appearances, or quality
- Click to expand track details

### Video Details Tab
- Per-video track tables with quality metrics
- Top-K thumbnail gallery per track
- Links to original video and extracted clips
- Animated thumbnails for quick preview
- Interactive timeline visualization
- Collapsible sections for long reports

## Performance

### Processing Speed
- ~0.5-2 seconds per frame (depending on detection size)
- Parallel processing with `--workers N`
- Frame skipping with `--frame-skip N` for faster preview

### Caching Benefits
- Initial processing: Full time
- Cached re-run: 2-5 seconds (instant report)
- Changed parameters: Only affected videos reprocess

## Advanced Usage

### Experiment with Quality Thresholds
```bash
# Low quality (more faces)
face-pipeline -v videos/ -r refs/ -o report_all.html --min-quality 0.0

# Medium quality
face-pipeline -v videos/ -r refs/ -o report_mid.html --min-quality 0.3

# High quality (best shots only)
face-pipeline -v videos/ -r refs/ -o report_hq.html --min-quality 0.5
```

### Different Clustering Settings
```bash
# Tight clustering (more clusters)
face-pipeline -v videos/ -r refs/ -o report.html --cluster-threshold 0.4

# Loose clustering (fewer clusters)
face-pipeline -v videos/ -r refs/ -o report.html --cluster-threshold 0.8
```

### Incremental Processing
```bash
# Process first batch
face-pipeline -v batch1/ -r refs/ -o report1.html

# Add more videos (only new ones processed)
face-pipeline -v all_videos/ -r refs/ -o report_full.html
```

### Report Customization
```bash
# Process once
face-pipeline -v videos/ -r refs/ -o report.html

# Modify templates/report.html template

# Regenerate instantly
face-pipeline regenerate-report -o report.html
```

## Architecture

### Pipeline Flow
```
Videos → Detection → Tracking → Quality Assessment → Clustering → Report
                ↓                      ↓                    ↓
              Cache             Top-K Selection      Cross-Video Match
```

### Quality Scoring
```
Composite = 0.3*Sharpness + 0.3*Frontality + 0.2*Resolution + 0.2*Confidence

Sharpness   = Laplacian variance (normalized)
Frontality  = Pose (yaw/pitch) + Landmark symmetry
Resolution  = Face area + Absolute pixel size
Confidence  = InsightFace detector confidence
```

### Clustering
```
Track Embedding = Normalize(Σ quality_i * embedding_i)
Distance        = Cosine distance between track embeddings
Clustering      = Agglomerative with distance threshold
```

## Troubleshooting

### Out of Memory
- Reduce `--det-size` (e.g., 320 or 480)
- Increase `--frame-skip`
- Process fewer videos at once
- Use `--workers 1` to disable parallel processing

### Too Many/Few Faces
- Adjust `--min-face-size` (increase to filter small faces)
- Adjust `--min-quality` (increase to filter poor quality)
- Adjust `--threshold` (increase to be more selective for target)

### Slow Processing
- Use `--frame-skip 2` or higher
- Reduce `--det-size`
- Skip clip extraction with `--no-clips`
- Use multiple workers with `-w N`

### Cache Issues
```bash
# Check cache status
face-pipeline cache-info

# Clear corrupted cache
face-pipeline cache-clear -y

# Disable cache temporarily
face-pipeline -v videos/ -r refs/ -o report.html --no-cache
```

## Best Practices

1. **Start with defaults**, tune parameters based on results
2. **Use caching** for iterative development
3. **Quality thresholds**: Start at 0.0, increase if too many poor faces
4. **Face size**: Increase min-face-size for distant cameras
5. **Frame skip**: Use 2-5 for preview, 1 for production
6. **Clustering**: Lower threshold for stricter matching
7. **Workers**: Use N-1 cores for parallel processing

## License

MIT

## References

- InsightFace: https://github.com/deepinsight/insightface
- ByteTrack: https://github.com/ifzhang/ByteTrack
- SDD-FIQA paper: https://arxiv.org/abs/2103.05977 (quality assessment inspiration)
