#!/usr/bin/env python3
# Run: mamba activate face-pipeline && python make_collage.py
import math
import random
from pathlib import Path

from photocollage import collage, render

LIKED_THUMBS = Path(__file__).resolve().parent / "liked_thumbs"
OUTPUT = Path(__file__).resolve().parent / "collage.png"
OUT_W = 2400
OUT_H = 1800


def main() -> None:
    paths = sorted(LIKED_THUMBS.glob("*.jpg"))
    if not paths:
        raise SystemExit(f"No images in {LIKED_THUMBS}")

    photolist = render.build_photolist([str(p) for p in paths])
    ratio = OUT_H / OUT_W
    avg_ratio = sum(p.h / p.w for p in photolist) / len(photolist)
    virtual_no_imgs = 2 * len(photolist)
    no_cols = max(1, int(round(math.sqrt(avg_ratio / ratio * virtual_no_imgs))))

    page = collage.Page(1.0, ratio, no_cols)
    random.shuffle(photolist)
    for photo in photolist:
        page.add_cell(photo)
    page.adjust()

    enlargement = OUT_W / page.w
    page.scale(enlargement)

    task = render.RenderingTask(
        page,
        border_width=0,
        quality=render.QUALITY_BEST,
        output_file=str(OUTPUT),
        on_fail=lambda exception: print(exception)
    )
    task.run()

    print(f"Saved {OUTPUT} ({OUT_W}x{OUT_H}, {len(photolist)} images)")


if __name__ == "__main__":
    main()
