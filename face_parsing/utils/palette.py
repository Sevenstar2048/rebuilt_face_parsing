from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from PIL import Image

from face_parsing.datasets.dataset import MASK_EXTENSIONS


def normalize_palette(palette: Sequence[int]) -> List[int]:
    pal = [int(value) & 255 for value in palette]
    if len(pal) < 768:
        pal = pal + [0] * (768 - len(pal))
    elif len(pal) > 768:
        pal = pal[:768]
    return pal


def make_pascal_palette(num_colors: int = 256) -> List[int]:
    """Generate a PASCAL VOC-style palette.

    生成标准索引色板，便于 mask 直接可视化。
    """
    palette = [0] * (num_colors * 3)
    for index in range(num_colors):
        label = index
        r = g = b = 0
        bit = 0
        while label:
            r |= (((label >> 0) & 1) << (7 - bit))
            g |= (((label >> 1) & 1) << (7 - bit))
            b |= (((label >> 2) & 1) << (7 - bit))
            bit += 1
            label >>= 3
        palette[3 * index + 0] = r
        palette[3 * index + 1] = g
        palette[3 * index + 2] = b
    return normalize_palette(palette)


def load_palette_from_masks_dir(masks_dir: Path) -> Optional[List[int]]:
    if not masks_dir.exists():
        return None
    mask_files = sorted(path for path in masks_dir.iterdir() if path.is_file() and path.suffix.lower() in MASK_EXTENSIONS)
    for path in mask_files:
        try:
            with Image.open(path) as image:
                palette = image.getpalette()
                if palette:
                    return normalize_palette(palette)
        except OSError:
            continue
    return None