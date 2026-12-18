"""Document image rendering / synthesis for corrected OCR blocks."""

from src.integration.rendering.render import (
    estimate_background_color,
    fit_font_to_bbox,
    render_corrected_image,
    select_font_for_text,
)

__all__ = [
    "estimate_background_color",
    "fit_font_to_bbox",
    "render_corrected_image",
    "select_font_for_text",
]
