#!/usr/bin/env python3
"""Create compact visual-QA contact sheets from the per-sheet V5 renders."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
RENDER_ROOT = ROOT / "outputs" / "validation_v5" / "rendered"


def main() -> None:
    Image.MAX_IMAGE_PIXELS = None
    for workbook_dir in sorted(path for path in RENDER_ROOT.iterdir() if path.is_dir() and path.name != "test"):
        images = sorted(workbook_dir.glob("*.png"))
        for page, offset in enumerate(range(0, len(images), 8), start=1):
            canvas = Image.new("RGB", (2000, 2200), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 10), f"{workbook_dir.name} — sheets {offset + 1}-{min(offset + 8, len(images))}", fill="black")
            for slot, path in enumerate(images[offset:offset + 8]):
                with Image.open(path) as source:
                    image = source.convert("RGB")
                    image.thumbnail((960, 500))
                    x = 20 + (slot % 2) * 990
                    y = 55 + (slot // 2) * 530
                    draw.text((x, y), path.stem, fill="black")
                    canvas.paste(image, (x, y + 22))
            canvas.save(RENDER_ROOT / f"{workbook_dir.name}_contact_{page}.png")


if __name__ == "__main__":
    main()
