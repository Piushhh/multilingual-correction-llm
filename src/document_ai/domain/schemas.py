"""
Pydantic schemas for document domain classification.
"""

from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class DocumentCharacteristics(BaseModel):
    """Structural and surface characteristics extracted from OCR text."""

    char_count: int = 0
    word_count: int = 0
    line_count: int = 0
    avg_line_length: float = 0.0
    key_value_line_count: int = 0
    currency_mention_count: int = 0
    date_mention_count: int = 0
    numeric_line_ratio: float = 0.0
    has_blank_placeholders: bool = False
    has_checkboxes: bool = False
    has_salutation: bool = False
    has_signoff: bool = False
    has_itemized_amounts: bool = False
    has_id_number_pattern: bool = False


class DomainClassificationResult(BaseModel):
    """
    Document domain classification output.

    Compatible with `src.integration.contracts.DomainClassification`
    via `domain`, `confidence`, and `alternatives`.
    """

    domain: str = Field(
        "unknown",
        description=(
            "Predicted document category: forms, receipts, invoices, letters, "
            "identity, general, or unknown."
        ),
    )
    confidence: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Classification confidence score in [0.0, 1.0].",
    )
    alternatives: List[Dict[str, float]] = Field(
        default_factory=list,
        description="Alternative category scores, e.g. [{'general': 0.25}].",
    )
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords matched for the predicted category.",
    )
    matched_patterns: List[str] = Field(
        default_factory=list,
        description="Structural patterns matched for the predicted category.",
    )
    characteristics: DocumentCharacteristics = Field(
        default_factory=DocumentCharacteristics,
        description="Extracted document characteristics used for classification.",
    )
    scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Normalized score distribution across candidate categories.",
    )
    notes: Optional[str] = Field(
        None,
        description="Optional diagnostic note (e.g., insufficient_text).",
    )

    def to_integration_dict(self) -> Dict[str, object]:
        """Return a dict matching `src.integration.contracts.DomainClassification`."""
        return {
            "domain": self.domain,
            "confidence": self.confidence,
            "alternatives": self.alternatives,
        }
