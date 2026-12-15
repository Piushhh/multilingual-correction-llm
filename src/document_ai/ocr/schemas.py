"""Structured OCR output schemas compatible with ``src.integration.contracts``.

Defines ``TextBlock`` and ``OCRResult`` using Pydantic v2, with direct adapters
to ``OCRBlock``, ``OCRPage``, ``OCRDocument``, and ``OCRAdapter.parse_member1_ocr``.
"""

from typing import Any, Dict, List, Optional, Sequence
from pydantic import BaseModel, Field, field_validator, model_validator

from src.integration.contracts import OCRBlock, OCRDocument, OCRPage
from src.document_ai.ocr.bbox import validate_bbox


class TextBlock(BaseModel):
    """Single detected and recognized OCR text region."""

    block_id: str = Field(..., min_length=1, description="Unique block identifier within the page.")
    text: str = Field(..., description="Extracted UTF-8 text preserving original Unicode characters.")
    bbox: List[int] = Field(..., min_length=4, max_length=4, description="Bounding box [x1, y1, x2, y2].")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Recognition confidence in [0.0, 1.0].")
    language: str = Field("unknown", description="Script/language tag ('en', 'hi', 'bn', 'code-mixed', 'unknown').")
    line_id: Optional[int] = Field(None, ge=1, description="1-indexed reading-order line identifier.")

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, value: List[int]) -> List[int]:
        return validate_bbox(value)

    @field_validator("confidence")
    @classmethod
    def _round_confidence(cls, value: float) -> float:
        val = float(value)
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"Confidence must be within [0.0, 1.0], got {val}")
        return round(val, 4)

    def to_ocr_block(self) -> OCRBlock:
        """Convert to ``src.integration.contracts.OCRBlock``."""
        return OCRBlock(
            block_id=self.block_id,
            text=self.text,
            bbox=list(self.bbox),
            confidence=self.confidence,
        )


def _format_full_text(blocks: Sequence[TextBlock]) -> str:
    """Join blocks into line-aware reading-order text without altering Unicode characters."""
    if not blocks:
        return ""
    has_line_ids = any(b.line_id is not None for b in blocks)
    if not has_line_ids:
        return "\n".join(b.text for b in blocks if b.text)

    lines: List[str] = []
    current_line_id: Optional[int] = None
    current_parts: List[str] = []
    for blk in blocks:
        if not blk.text:
            continue
        if current_line_id is None or blk.line_id == current_line_id:
            current_parts.append(blk.text)
            current_line_id = blk.line_id
        else:
            if current_parts:
                lines.append(" ".join(current_parts))
            current_parts = [blk.text]
            current_line_id = blk.line_id
    if current_parts:
        lines.append(" ".join(current_parts))
    return "\n".join(lines)


class OCRResult(BaseModel):
    """Structured page-level OCR result consumable by ``src.integration``."""

    document_id: str = Field(..., min_length=1, description="Document identifier.")
    page_number: int = Field(1, ge=1, description="1-indexed page number.")
    source_path: Optional[str] = Field(None, description="Optional source file path.")
    image_width: int = Field(0, ge=0, description="Original image width in pixels.")
    image_height: int = Field(0, ge=0, description="Original image height in pixels.")
    languages_used: List[str] = Field(default_factory=list, description="OCR language codes used.")
    blocks: List[TextBlock] = Field(default_factory=list, description="Ordered extracted text blocks.")
    full_text: str = Field("", description="Reading-order combined UTF-8 text.")
    success: bool = Field(True, description="Whether OCR processing succeeded without fatal input errors.")
    error: Optional[str] = Field(None, description="Error description if processing failed.")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Preprocessing and engine metadata.")

    @model_validator(mode="after")
    def _populate_and_validate(self) -> "OCRResult":
        if self.image_width > 0 and self.image_height > 0:
            for blk in self.blocks:
                validate_bbox(blk.bbox, image_width=self.image_width, image_height=self.image_height)
        if not self.full_text and self.blocks:
            self.full_text = _format_full_text(self.blocks)
        return self

    def to_ocr_page(self) -> OCRPage:
        """Convert to ``src.integration.contracts.OCRPage``."""
        return OCRPage(
            page_number=self.page_number,
            blocks=[blk.to_ocr_block() for blk in self.blocks],
        )

    def to_ocr_document(self) -> OCRDocument:
        """Convert single-page result to ``src.integration.contracts.OCRDocument``."""
        return OCRDocument(
            document_id=self.document_id,
            pages=[self.to_ocr_page()],
        )

    def to_integration_dict(self) -> Dict[str, Any]:
        """Return a dict directly compatible with ``OCRAdapter.parse_member1_ocr``."""
        return self.to_ocr_document().model_dump()


def build_ocr_document(results: Sequence[OCRResult], document_id: Optional[str] = None) -> OCRDocument:
    """Combine one or more ``OCRResult`` pages into a single ``OCRDocument``."""
    if not results:
        doc_id = document_id or "empty_document"
        return OCRDocument(document_id=doc_id, pages=[])

    doc_id = document_id or results[0].document_id
    pages = [res.to_ocr_page() for res in sorted(results, key=lambda r: r.page_number)]
    return OCRDocument(document_id=doc_id, pages=pages)
