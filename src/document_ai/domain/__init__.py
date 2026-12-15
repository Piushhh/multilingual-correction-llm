"""
Document domain classification module (Member 2).
"""

from src.document_ai.domain.classifier import (
    CategoryRule,
    DomainClassifier,
    DomainClassifierConfig,
)
from src.document_ai.domain.features import (
    extract_document_characteristics,
    extract_text_from_document,
)
from src.document_ai.domain.schemas import (
    DocumentCharacteristics,
    DomainClassificationResult,
)

__all__ = [
    "CategoryRule",
    "DocumentCharacteristics",
    "DomainClassificationResult",
    "DomainClassifier",
    "DomainClassifierConfig",
    "extract_document_characteristics",
    "extract_text_from_document",
]
