"""
Pydantic schemas for multilingual language and script detection.
"""

from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ScriptDistribution(BaseModel):
    """Normalized distribution of detected Unicode scripts."""

    latin: float = 0.0
    devanagari: float = 0.0
    bengali: float = 0.0
    other: float = 0.0


class BlockLanguageResult(BaseModel):
    """Language and script detection result for a single OCR text block."""

    block_id: str = Field("", description="Identifier of the OCR text block.")
    text_length: int = Field(0, description="Total character length of the block text.")
    alpha_char_count: int = Field(0, description="Number of alphabetic/script characters analyzed.")
    primary_language: str = Field(
        "unknown",
        description="Primary detected language code (en, hi, bn, or unknown/other).",
    )
    secondary_languages: List[str] = Field(
        default_factory=list,
        description="Secondary language codes detected in the block.",
    )
    detected_language: str = Field(
        "unknown",
        description=(
            "Combined language label: en, hi, bn, en+hi, en+bn, hi+bn, en+hi+bn, other, or unknown."
        ),
    )
    primary_script: str = Field(
        "unknown",
        description="Dominant script: latin, devanagari, bengali, other, or unknown.",
    )
    detected_scripts: List[str] = Field(
        default_factory=list,
        description="List of scripts detected above threshold in this block.",
    )
    language_distribution: Dict[str, float] = Field(
        default_factory=dict,
        description="Normalized language proportions for the block.",
    )
    script_distribution: Dict[str, float] = Field(
        default_factory=dict,
        description="Normalized script proportions for the block.",
    )
    is_multilingual: bool = Field(
        False,
        description="True if more than one supported language is present.",
    )
    is_code_mixed: bool = Field(
        False,
        description="True if multiple languages/scripts are mixed within this block.",
    )
    confidence: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score in [0.0, 1.0] for the block language prediction.",
    )
    ocr_confidence: Optional[float] = Field(
        None,
        description="Original OCR confidence if provided.",
    )
    notes: Optional[str] = Field(
        None,
        description="Optional diagnostic note (e.g., insufficient_text, numeric_or_symbol_only).",
    )


class DocumentLanguageResult(BaseModel):
    """Aggregated language and script detection result for an entire document."""

    document_id: str = Field("", description="Document identifier.")
    primary_language: str = Field(
        "unknown",
        description="Primary language across the document.",
    )
    secondary_languages: List[str] = Field(
        default_factory=list,
        description="Secondary languages detected across the document.",
    )
    detected_language: str = Field(
        "unknown",
        description=(
            "Combined document language label: en, hi, bn, en+hi, en+bn, hi+bn, "
            "en+hi+bn, other, or unknown."
        ),
    )
    detected_scripts: List[str] = Field(
        default_factory=list,
        description="Scripts detected across the document.",
    )
    language_distribution: Dict[str, float] = Field(
        default_factory=dict,
        description="Normalized document-level language distribution.",
    )
    script_distribution: Dict[str, float] = Field(
        default_factory=dict,
        description="Normalized document-level script distribution.",
    )
    is_multilingual: bool = Field(
        False,
        description="True if the document contains more than one language.",
    )
    is_code_mixed: bool = Field(
        False,
        description="True if code-mixing is detected at block or document level.",
    )
    confidence: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Overall confidence score in [0.0, 1.0].",
    )
    block_count: int = Field(0, description="Total number of blocks analyzed.")
    block_results: List[BlockLanguageResult] = Field(
        default_factory=list,
        description="Per-block language detection results.",
    )
