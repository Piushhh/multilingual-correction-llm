"""
Document AI package (Member 2): multilingual language detection, domain
classification, and unified metadata for downstream correction.
"""

from src.document_ai.domain import (
    CategoryRule,
    DocumentCharacteristics,
    DomainClassificationResult,
    DomainClassifier,
    DomainClassifierConfig,
)
from src.document_ai.language import (
    BlockLanguageResult,
    DocumentLanguageResult,
    LanguageDetector,
    LanguageDetectorConfig,
    ScriptAnalysis,
    ScriptDetector,
)
from src.document_ai.metadata import (
    DocumentAnalyzer,
    DocumentMetadata,
    OCRContext,
    build_document_metadata,
)

__all__ = [
    "BlockLanguageResult",
    "CategoryRule",
    "DocumentAnalyzer",
    "DocumentCharacteristics",
    "DocumentLanguageResult",
    "DocumentMetadata",
    "DomainClassificationResult",
    "DomainClassifier",
    "DomainClassifierConfig",
    "LanguageDetector",
    "LanguageDetectorConfig",
    "OCRContext",
    "ScriptAnalysis",
    "ScriptDetector",
    "build_document_metadata",
]
