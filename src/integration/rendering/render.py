"""
Document image rendering / synthesis for corrected OCR blocks.

For each block where ``corrected_text != original_text``:
1. Estimates local background color around the bounding box perimeter.
2. Erases the original OCR'd text region with the estimated background color.
3. Selects a script-appropriate TrueType font (Latin, Devanagari, Bengali, or Unicode).
4. Auto-fits the font size to the bounding box and draws ``corrected_text``.

Blocks where ``corrected_text == original_text`` are left completely untouched.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.integration.contracts import CorrectedBlock, CorrectedDocument, CorrectedPage

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")

_FONT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "latin": (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
    "devanagari": (
        "/System/Library/Fonts/Kohinoor.ttc",
        "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
        "/System/Library/Fonts/Supplemental/DevanagariMT.ttc",
        "/System/Library/Fonts/Supplemental/ITFDevanagari.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    ),
    "bengali": (
        "/System/Library/Fonts/KohinoorBangla.ttc",
        "/System/Library/Fonts/Supplemental/Bangla Sangam MN.ttc",
        "/System/Library/Fonts/Supplemental/Bangla MN.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    ),
    "unicode": (
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Kohinoor.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
}


def _first_existing_font(candidates: Sequence[str]) -> Optional[str]:
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def select_font_for_text(text: str, language: str = "unknown") -> Optional[str]:
    """Select an available TrueType font path matching the script of ``text``."""
    has_devanagari = bool(_DEVANAGARI_RE.search(text)) or language == "hi"
    has_bengali = bool(_BENGALI_RE.search(text)) or language == "bn"
    has_latin = bool(_LATIN_RE.search(text))

    if (has_devanagari or has_bengali) and has_latin:
        font = _first_existing_font(_FONT_CANDIDATES["unicode"])
        if font:
            return font

    if has_devanagari:
        return _first_existing_font(_FONT_CANDIDATES["devanagari"])
    if has_bengali:
        return _first_existing_font(_FONT_CANDIDATES["bengali"])
    return _first_existing_font(_FONT_CANDIDATES["latin"])


def estimate_background_color(
    image_array: np.ndarray,
    bbox: Sequence[int],
    pad: int = 3,
) -> Tuple[int, int, int]:
    """Estimate median RGB background color from a perimeter ring around ``bbox``."""
    h, w = image_array.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return (255, 255, 255)

    rings: List[np.ndarray] = []
    if y1 > 0:
        rings.append(image_array[max(0, y1 - pad):y1, max(0, x1 - pad):min(w, x2 + pad)])
    if y2 < h:
        rings.append(image_array[y2:min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)])
    if x1 > 0:
        rings.append(image_array[y1:y2, max(0, x1 - pad):x1])
    if x2 < w:
        rings.append(image_array[y1:y2, x2:min(w, x2 + pad)])

    samples = [ring.reshape(-1, 3) for ring in rings if ring.size > 0]
    if not samples:
        corners = np.array(
            [
                image_array[y1, x1],
                image_array[y1, x2 - 1],
                image_array[y2 - 1, x1],
                image_array[y2 - 1, x2 - 1],
            ]
        )
        med = np.median(corners, axis=0).astype(int)
        return (int(med[0]), int(med[1]), int(med[2]))

    med = np.median(np.vstack(samples), axis=0).astype(int)
    return (int(med[0]), int(med[1]), int(med[2]))


def _contrasting_text_color(bg_rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Choose dark or light ink for readability against ``bg_rgb``."""
    luminance = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    return (15, 15, 15) if luminance >= 128.0 else (240, 240, 240)


def fit_font_to_bbox(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: Optional[str],
    target_width: int,
    target_height: int,
    min_size: int = 8,
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Return the largest font (up to ~85% of box height) that fits inside the bbox."""
    if not font_path:
        return ImageFont.load_default()

    max_size = max(min_size, int(target_height * 0.85))
    best_font: Optional[ImageFont.FreeTypeFont] = None

    for size in range(max_size, min_size - 1, -1):
        try:
            font = ImageFont.truetype(font_path, size)
        except OSError:
            return ImageFont.load_default()

        best_font = font
        tb = draw.textbbox((0, 0), text, font=font)
        text_w = tb[2] - tb[0]
        text_h = tb[3] - tb[1]
        if text_w <= max(1, target_width - 2) and text_h <= max(1, target_height - 2):
            return font

    return best_font if best_font is not None else ImageFont.load_default()


def _render_block(
    draw: ImageDraw.ImageDraw,
    image_array: np.ndarray,
    block: CorrectedBlock,
    img_width: int,
    img_height: int,
) -> None:
    """Erase original text in ``block.bbox`` and draw ``block.corrected_text``."""
    if len(block.bbox) != 4:
        return

    x1 = max(0, min(img_width, int(block.bbox[0])))
    y1 = max(0, min(img_height, int(block.bbox[1])))
    x2 = max(0, min(img_width, int(block.bbox[2])))
    y2 = max(0, min(img_height, int(block.bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return

    bg_color = estimate_background_color(image_array, (x1, y1, x2, y2))
    fg_color = _contrasting_text_color(bg_color)

    # Erase original OCR region
    draw.rectangle([x1, y1, x2, y2], fill=bg_color)

    if not block.corrected_text:
        return

    font_path = select_font_for_text(block.corrected_text, block.language)
    font = fit_font_to_bbox(draw, block.corrected_text, font_path, x2 - x1, y2 - y1)

    tb = draw.textbbox((0, 0), block.corrected_text, font=font)
    text_h = tb[3] - tb[1]
    draw_x = x1 + 1 - tb[0]
    draw_y = y1 + max(0, ((y2 - y1) - text_h) // 2) - tb[1]
    draw.text((draw_x, draw_y), block.corrected_text, fill=fg_color, font=font)


def _select_page(corrected_doc: CorrectedDocument, page_number: int) -> Optional[CorrectedPage]:
    for page in corrected_doc.pages:
        if page.page_number == page_number:
            return page
    return corrected_doc.pages[0] if len(corrected_doc.pages) == 1 else None


def render_corrected_image(
    image_path: Union[str, Path],
    corrected_doc: CorrectedDocument,
    output_path: Union[str, Path],
    page_number: int = 1,
) -> Path:
    """
    Render corrected text blocks onto a copy of ``image_path`` and write to ``output_path``.

    Only blocks where ``corrected_text != original_text`` are repainted; unchanged
    regions remain pixel-identical to the source image.
    """
    src_path = Path(image_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src_path) as img:
        rgb_img = img.convert("RGB")

    image_array = np.array(rgb_img)
    draw = ImageDraw.Draw(rgb_img)
    page = _select_page(corrected_doc, page_number)

    if page is not None:
        for block in page.blocks:
            if block.corrected_text != block.original_text:
                _render_block(draw, image_array, block, rgb_img.width, rgb_img.height)

    rgb_img.save(out_path)
    return out_path
