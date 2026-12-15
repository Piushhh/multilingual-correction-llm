"""
Multilingual language and script detection module (Member 2).
"""

from src.document_ai.language.language_detector import (
    CANONICAL_LANG_ORDER,
    LanguageDetector,
    LanguageDetectorConfig,
)
from src.document_ai.language.schemas import (
    BlockLanguageResult,
    DocumentLanguageResult,
    ScriptDistribution,
)
from src.document_ai.language.script_detector import (
    ScriptAnalysis,
    ScriptDetector,
    classify_char_script,
)

__all__ = [
    "CANONICAL_LANG_ORDER",
    "BlockLanguageResult",
    "DocumentLanguageResult",
    "LanguageDetector",
    "LanguageDetectorConfig",
    "ScriptAnalysis",
    "ScriptDetector",
    "ScriptDistribution",
    "classify_char_script",
]
