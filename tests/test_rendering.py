"""Focused unit tests for the Phase 2 image rendering / synthesis module."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from src.integration.contracts import CorrectedBlock, CorrectedDocument, CorrectedPage
from src.integration.rendering.render import (
    estimate_background_color,
    render_corrected_image,
    select_font_for_text,
)


def _make_sample_document_image(path: Path) -> Path:
    """Create a synthetic document image with one changed and one unchanged block."""
    img = Image.new("RGB", (480, 220), color=(245, 242, 230))
    draw = ImageDraw.Draw(img)
    draw.text((25, 30), "teh quick fox", fill=(20, 20, 20))
    draw.text((25, 130), "unchanged line", fill=(20, 20, 20))
    img.save(path)
    return path


def test_render_changes_only_modified_bboxes(tmp_path: Path):
    """Changed bbox pixels differ; unchanged bbox pixels remain identical."""
    src_path = _make_sample_document_image(tmp_path / "input.png")
    out_path = tmp_path / "rendered.png"

    changed_bbox = [20, 20, 260, 75]
    unchanged_bbox = [20, 115, 260, 175]

    doc = CorrectedDocument(
        document_id="render_test_1",
        pages=[
            CorrectedPage(
                page_number=1,
                blocks=[
                    CorrectedBlock(
                        block_id="b_changed",
                        original_text="teh quick fox",
                        corrected_text="the quick fox",
                        changes=[{"type": "replace", "original": "teh", "corrected": "the"}],
                        bbox=changed_bbox,
                        ocr_confidence=0.9,
                        language="en",
                        domain="general",
                    ),
                    CorrectedBlock(
                        block_id="b_unchanged",
                        original_text="unchanged line",
                        corrected_text="unchanged line",
                        changes=[],
                        bbox=unchanged_bbox,
                        ocr_confidence=0.95,
                        language="en",
                        domain="general",
                    ),
                ],
            )
        ],
    )

    result_path = render_corrected_image(src_path, doc, out_path)
    assert result_path == out_path
    assert out_path.exists()

    before = np.array(Image.open(src_path).convert("RGB"))
    after = np.array(Image.open(out_path).convert("RGB"))

    cx1, cy1, cx2, cy2 = changed_bbox
    ux1, uy1, ux2, uy2 = unchanged_bbox

    assert not np.array_equal(before[cy1:cy2, cx1:cx2], after[cy1:cy2, cx1:cx2])
    assert np.array_equal(before[uy1:uy2, ux1:ux2], after[uy1:uy2, ux1:ux2])


def test_estimate_background_color_from_ring():
    """Perimeter ring median recovers the surrounding background color."""
    arr = np.full((100, 100, 3), (230, 210, 190), dtype=np.uint8)
    arr[25:55, 25:75] = (10, 10, 10)  # dark text inside bbox
    bg = estimate_background_color(arr, [25, 25, 75, 55])
    assert bg == (230, 210, 190)


def test_select_font_for_multilingual_scripts():
    """Script-appropriate fonts are resolved for Latin, Devanagari, and Bengali."""
    en_font = select_font_for_text("Hello world", "en")
    hi_font = select_font_for_text("आवेदक का नाम", "hi")
    bn_font = select_font_for_text("আবেদনকারীর নাম", "bn")

    assert en_font is not None and Path(en_font).is_file()
    assert hi_font is not None and Path(hi_font).is_file()
    assert bn_font is not None and Path(bn_font).is_file()
    assert hi_font != en_font
    assert bn_font != en_font


def test_render_devanagari_and_bengali_blocks(tmp_path: Path):
    """Rendering supports Devanagari and Bengali corrected blocks without error."""
    src_path = tmp_path / "indic.png"
    img = Image.new("RGB", (480, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 350, 70], fill=(230, 230, 230))
    draw.rectangle([20, 100, 350, 150], fill=(230, 230, 230))
    img.save(src_path)

    out_path = tmp_path / "indic_out.png"
    doc = CorrectedDocument(
        document_id="indic_doc",
        pages=[
            CorrectedPage(
                page_number=1,
                blocks=[
                    CorrectedBlock(
                        block_id="hi_blk",
                        original_text="गलत पाठ",
                        corrected_text="सही पाठ",
                        changes=[],
                        bbox=[20, 20, 350, 70],
                        ocr_confidence=0.85,
                        language="hi",
                        domain="forms",
                    ),
                    CorrectedBlock(
                        block_id="bn_blk",
                        original_text="ভুল পাঠ",
                        corrected_text="সঠিক পাঠ",
                        changes=[],
                        bbox=[20, 100, 350, 150],
                        ocr_confidence=0.85,
                        language="bn",
                        domain="forms",
                    ),
                ],
            )
        ],
    )

    render_corrected_image(src_path, doc, out_path)
    before = np.array(Image.open(src_path).convert("RGB"))
    after = np.array(Image.open(out_path).convert("RGB"))
    assert not np.array_equal(before[20:70, 20:350], after[20:70, 20:350])
    assert not np.array_equal(before[100:150, 20:350], after[100:150, 20:350])
