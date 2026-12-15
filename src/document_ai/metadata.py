"""
Unified Document AI metadata schema and core_llm / integration compatibility layer.

Combines outputs from `LanguageDetector` and `DomainClassifier` into a
consistent, serializable `DocumentMetadata` object with safe adapters for
`src/integration/` and `src/core_llm/`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union
from pydantic import BaseModel, Field

from src.document_ai.domain.classifier import DomainClassifier
from src.document_ai.domain.schemas import (
    DocumentCharacteristics,
    DomainClassificationResult,
)
from src.document_ai.language.language_detector import LanguageDetector
from src.document_ai.language.schemas import (
    BlockLanguageResult,
    DocumentLanguageResult,
)


class OCRContext(BaseModel):
    """Summary of OCR extraction context for a document."""

    page_count: int = 0
    block_count: int = 0
    total_chars: int = 0
    avg_ocr_confidence: Optional[float] = None
    min_ocr_confidence: Optional[float] = None


class DocumentMetadata(BaseModel):
    """
    Combined language, script, domain, and OCR context metadata for a document.
    """

    document_id: str = ""
    document_category: str = "unknown"
    classification_confidence: float = Field(0.0, ge=0.0, le=1.0)
    category_alternatives: List[Dict[str, float]] = Field(default_factory=list)

    primary_language: str = "unknown"
    secondary_languages: List[str] = Field(default_factory=list)
    detected_language: str = "unknown"
    language_confidence: float = Field(0.0, ge=0.0, le=1.0)
    is_multilingual: bool = False
    is_code_mixed: bool = False

    detected_scripts: List[str] = Field(default_factory=list)
    language_distribution: Dict[str, float] = Field(default_factory=dict)
    script_distribution: Dict[str, float] = Field(default_factory=dict)

    document_characteristics: DocumentCharacteristics = Field(
        default_factory=DocumentCharacteristics
    )
    ocr_context: OCRContext = Field(default_factory=OCRContext)
    block_languages: List[BlockLanguageResult] = Field(default_factory=list)

    def to_domain_payload(self) -> Dict[str, Any]:
        """
        Return a dict compatible with `src.integration.contracts.DomainClassification`
        and `DomainAdapter.parse_member2_domain`.
        """
        return {
            "domain": self.document_category,
            "confidence": self.classification_confidence,
            "alternatives": self.category_alternatives,
        }

    def to_correction_request(
        self,
        text: str,
        block_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Build a request dict compatible with `src.correction.inference.CorrectionEngine.correct`.
        """
        lang = block_language or self.detected_language or self.primary_language or "unknown"
        return {
            "text": text,
            "language": lang,
            "domain": self.document_category or "general",
            "metadata": {
                "document_id": self.document_id,
                "primary_language": self.primary_language,
                "secondary_languages": self.secondary_languages,
                "detected_scripts": self.detected_scripts,
                "is_multilingual": self.is_multilingual,
                "is_code_mixed": self.is_code_mixed,
                "language_confidence": self.language_confidence,
                "classification_confidence": self.classification_confidence,
            },
        }

    def to_core_llm_context(self) -> Dict[str, Any]:
        """
        Return a compact, JSON-serializable metadata dict suitable for
        downstream `core_llm` / `CorrectionInference` conditioning.
        """
        return {
            "document_id": self.document_id,
            "domain": self.document_category,
            "primary_language": self.primary_language,
            "secondary_languages": self.secondary_languages,
            "detected_language": self.detected_language,
            "detected_scripts": self.detected_scripts,
            "language_distribution": self.language_distribution,
            "script_distribution": self.script_distribution,
            "classification_confidence": self.classification_confidence,
            "language_confidence": self.language_confidence,
            "is_multilingual": self.is_multilingual,
            "is_code_mixed": self.is_code_mixed,
            "ocr_context": self.ocr_context.model_dump(),
        }


def _extract_ocr_context(
    document: Union[str, Sequence[Union[str, Dict[str, Any]]], Dict[str, Any], Any],
    lang_result: DocumentLanguageResult,
) -> OCRContext:
    """Compute OCR context metrics safely from any supported document input."""
    page_count = 0
    confidences: List[float] = []
    total_chars = 0

    if isinstance(document, str):
        page_count = 1 if document.strip() else 0
        total_chars = len(document)
    elif isinstance(document, dict):
        if "pages" in document:
            pages = document.get("pages", [])
            page_count = len(pages)
            for page in pages:
                for blk in page.get("blocks", []):
                    total_chars += len(str(blk.get("text", "") or ""))
                    conf = blk.get("confidence")
                    if isinstance(conf, (int, float)):
                        confidences.append(float(conf))
        elif "blocks" in document:
            page_count = 1
            for blk in document.get("blocks", []):
                total_chars += len(str(blk.get("text", "") or ""))
                conf = blk.get("confidence")
                if isinstance(conf, (int, float)):
                    confidences.append(float(conf))
        elif "text" in document:
            page_count = 1
            total_chars = len(str(document.get("text", "") or ""))
            conf = document.get("confidence")
            if isinstance(conf, (int, float)):
                confidences.append(float(conf))
    elif hasattr(document, "pages"):
        pages = getattr(document, "pages", [])
        page_count = len(pages)
        for page in pages:
            for blk in getattr(page, "blocks", []):
                total_chars += len(str(getattr(blk, "text", "") or ""))
                conf = getattr(blk, "confidence", None)
                if isinstance(conf, (int, float)):
                    confidences.append(float(conf))
    elif isinstance(document, Sequence):
        page_count = 1 if len(document) > 0 else 0
        for item in document:
            if isinstance(item, str):
                total_chars += len(item)
            elif isinstance(item, dict):
                total_chars += len(str(item.get("text", "") or ""))
                conf = item.get("confidence")
                if isinstance(conf, (int, float)):
                    confidences.append(float(conf))
            elif hasattr(item, "text"):
                total_chars += len(str(getattr(item, "text", "") or ""))
                conf = getattr(item, "confidence", None)
                if isinstance(conf, (int, float)):
                    confidences.append(float(conf))

    avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else None
    min_conf = round(min(confidences), 4) if confidences else None

    return OCRContext(
        page_count=page_count,
        block_count=lang_result.block_count,
        total_chars=total_chars,
        avg_ocr_confidence=avg_conf,
        min_ocr_confidence=min_conf,
    )


def build_document_metadata(
    lang_result: Optional[DocumentLanguageResult] = None,
    domain_result: Optional[DomainClassificationResult] = None,
    ocr_context: Optional[OCRContext] = None,
    document_id: str = "",
) -> DocumentMetadata:
    """
    Safely combine language and domain results into `DocumentMetadata`,
    handling missing or partial results gracefully.
    """
    lang = lang_result or DocumentLanguageResult(document_id=document_id)
    dom = domain_result or DomainClassificationResult()
    ctx = ocr_context or OCRContext(block_count=lang.block_count)

    return DocumentMetadata(
        document_id=document_id or lang.document_id,
        document_category=dom.domain,
        classification_confidence=dom.confidence,
        category_alternatives=dom.alternatives,
        primary_language=lang.primary_language,
        secondary_languages=lang.secondary_languages,
        detected_language=lang.detected_language,
        language_confidence=lang.confidence,
        is_multilingual=lang.is_multilingual,
        is_code_mixed=lang.is_code_mixed,
        detected_scripts=lang.detected_scripts,
        language_distribution=lang.language_distribution,
        script_distribution=lang.script_distribution,
        document_characteristics=dom.characteristics,
        ocr_context=ctx,
        block_languages=lang.block_results,
    )


class DocumentAnalyzer:
    """
    High-level orchestrator for Member 2 Document AI analysis
    (language detection + domain classification + unified metadata).
    """

    def __init__(
        self,
        language_detector: Optional[LanguageDetector] = None,
        domain_classifier: Optional[DomainClassifier] = None,
    ) -> None:
        self.language_detector = language_detector or LanguageDetector()
        self.domain_classifier = domain_classifier or DomainClassifier()

    def analyze(
        self,
        document: Union[str, Sequence[Union[str, Dict[str, Any]]], Dict[str, Any], Any],
        document_id: str = "",
    ) -> DocumentMetadata:
        """Run language detection and domain classification on a document."""
        lang_result = self.language_detector.detect_document(
            document, document_id=document_id
        )
        domain_result = self.domain_classifier.classify(document)
        ocr_context = _extract_ocr_context(document, lang_result)
        return build_document_metadata(
            lang_result=lang_result,
            domain_result=domain_result,
            ocr_context=ocr_context,
            document_id=document_id or lang_result.document_id,
        )

    def prepare_core_llm_input(
        self,
        text: str,
        metadata: Optional[DocumentMetadata] = None,
    ) -> Dict[str, Any]:
        """
        Format text and optional DocumentMetadata for `core_llm` / `CorrectionInference`.
        Safely handles missing metadata.
        """
        if metadata is None:
            return {
                "text": text,
                "context": {
                    "domain": "unknown",
                    "primary_language": "unknown",
                    "detected_language": "unknown",
                },
            }
        return {
            "text": text,
            "context": metadata.to_core_llm_context(),
        }
