"""
Multilingual language detection for OCR text blocks and documents.

Supports English (en), Hindi (hi), Bengali (bn), all two- and three-language
combinations (en+hi, en+bn, hi+bn, en+hi+bn), as well as 'other' and 'unknown'.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from src.document_ai.language.schemas import (
    BlockLanguageResult,
    DocumentLanguageResult,
)
from src.document_ai.language.script_detector import ScriptAnalysis, ScriptDetector


# Canonical language ordering for combined labels
CANONICAL_LANG_ORDER: Tuple[str, ...] = ("en", "hi", "bn")

# Default mapping from Unicode script to primary language
DEFAULT_SCRIPT_TO_LANGUAGE: Dict[str, str] = {
    "latin": "en",
    "devanagari": "hi",
    "bengali": "bn",
    "other": "other",
}

# Common English function words for lexical confirmation & OCR noise resilience
_EN_STOPWORDS = frozenset({
    "the", "is", "are", "was", "were", "am", "be", "been", "being",
    "and", "or", "but", "if", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "as", "this", "that", "these", "those", "it", "its",
    "he", "she", "they", "we", "you", "have", "has", "had", "do", "does",
    "did", "will", "would", "can", "could", "should", "may", "might",
    "not", "no", "yes", "all", "total", "date", "name", "amount", "invoice",
    "receipt", "form", "address", "number", "page", "dear", "sincerely",
})

# Common Romanized Hindi (Hinglish) markers for intra-Latin code-mixed detection
# (Excludes common English homographs like 'the', 'main', 'par'.)
_ROMAN_HI_MARKERS = frozenset({
    "hai", "hain", "nahi", "nahin", "kya", "aur", "mein", "hum",
    "tum", "aap", "yeh", "woh", "kal", "aaj", "bahut", "accha", "achha",
    "theek", "thik", "wahan", "yahan", "kahan", "kab", "kyun", "kyunki",
    "lekin", "agar", "toh", "bhi", "kar", "karna", "karo", "karunga",
    "jaunga", "raha", "rahi", "rahe", "gaya", "gayi", "liye", "saath",
    "mera", "meri", "mere", "tera", "apna", "koi", "kuch", "sab", "ek",
    "chahiye", "hoga", "hogi", "honge", "tha", "thi", "wala", "wali",
})

# Common OCR digit-to-letter substitutions in Latin text
_OCR_LATIN_TRANS = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "8": "b",
    "@": "a",
    "$": "s",
})


@dataclass
class LanguageDetectorConfig:
    """Configurable thresholds for language detection."""

    min_alpha_chars: int = 2
    min_secondary_share: float = 0.08
    min_secondary_chars: int = 2
    code_mix_threshold: float = 0.10
    min_confidence: float = 0.25
    enable_romanized_hindi: bool = True
    romanized_hindi_min_hits: int = 2


def _normalize_ocr_latin_token(token: str) -> str:
    """Normalize common OCR digit/symbol confusions in a Latin token."""
    cleaned = re.sub(r"[^a-zA-Z0-9@$]", "", token).lower()
    if not cleaned:
        return ""
    # Only translate digits if token already contains at least one letter
    if any(c.isalpha() for c in cleaned):
        return cleaned.translate(_OCR_LATIN_TRANS)
    return cleaned


def _format_combined_language(languages: Iterable[str]) -> str:
    """Format detected languages into canonical label (e.g. 'en+hi')."""
    lang_set = {lang for lang in languages if lang not in ("unknown", "")}
    if not lang_set:
        return "unknown"
    ordered = [lang for lang in CANONICAL_LANG_ORDER if lang in lang_set]
    extras = sorted(lang for lang in lang_set if lang not in CANONICAL_LANG_ORDER)
    combined = ordered + extras
    if combined == ["other"]:
        return "other"
    # If supported languages are present alongside 'other', prioritize supported
    supported_only = [lang for lang in combined if lang != "other"]
    if supported_only:
        return "+".join(supported_only)
    return "other"


class LanguageDetector:
    """
    Modular multilingual language and script detector.

    Designed for OCR-extracted text blocks and multi-block documents across
    English, Hindi (Devanagari & optional Romanized), and Bengali.
    """

    def __init__(
        self,
        config: Optional[LanguageDetectorConfig] = None,
        script_to_language: Optional[Dict[str, str]] = None,
    ) -> None:
        self.config = config or LanguageDetectorConfig()
        self.script_to_language: Dict[str, str] = dict(DEFAULT_SCRIPT_TO_LANGUAGE)
        if script_to_language:
            self.script_to_language.update(script_to_language)

        self.script_detector = ScriptDetector(
            min_script_share=self.config.min_secondary_share,
            min_script_chars=self.config.min_secondary_chars,
        )

    def register_script_language(self, script: str, language_code: str) -> None:
        """Register or override a script-to-language mapping for extensibility."""
        self.script_to_language[script.lower()] = language_code.lower()

    def detect_block(
        self,
        text: Optional[str],
        block_id: str = "",
        ocr_confidence: Optional[float] = None,
    ) -> BlockLanguageResult:
        """
        Detect language(s) and script(s) for a single OCR text block.

        Safely handles None, empty strings, numbers, punctuation, symbols,
        single-character inputs, noisy OCR text, and code-mixed text.
        """
        safe_text = text if isinstance(text, str) else ""
        stripped = safe_text.strip()

        if not stripped:
            return BlockLanguageResult(
                block_id=block_id,
                text_length=len(safe_text),
                alpha_char_count=0,
                primary_language="unknown",
                secondary_languages=[],
                detected_language="unknown",
                primary_script="unknown",
                detected_scripts=[],
                language_distribution={},
                script_distribution={},
                is_multilingual=False,
                is_code_mixed=False,
                confidence=0.0,
                ocr_confidence=ocr_confidence,
                notes="empty_text",
            )

        script_info = self.script_detector.analyze(stripped)

        if script_info.alpha_chars == 0:
            return BlockLanguageResult(
                block_id=block_id,
                text_length=len(safe_text),
                alpha_char_count=0,
                primary_language="unknown",
                secondary_languages=[],
                detected_language="unknown",
                primary_script="unknown",
                detected_scripts=[],
                language_distribution={},
                script_distribution={},
                is_multilingual=False,
                is_code_mixed=False,
                confidence=0.0,
                ocr_confidence=ocr_confidence,
                notes="numeric_or_symbol_only",
            )

        if script_info.alpha_chars < self.config.min_alpha_chars:
            return BlockLanguageResult(
                block_id=block_id,
                text_length=len(safe_text),
                alpha_char_count=script_info.alpha_chars,
                primary_language="unknown",
                secondary_languages=[],
                detected_language="unknown",
                primary_script=script_info.primary_script,
                detected_scripts=[],
                language_distribution={},
                script_distribution=script_info.script_distribution,
                is_multilingual=False,
                is_code_mixed=False,
                confidence=0.0,
                ocr_confidence=ocr_confidence,
                notes="insufficient_text",
            )

        lang_dist, roman_hi_detected = self._compute_block_language_distribution(
            stripped, script_info
        )

        sorted_langs = sorted(lang_dist.items(), key=lambda x: x[1], reverse=True)
        primary_lang = sorted_langs[0][0] if sorted_langs else "unknown"
        secondary_langs = [
            lang
            for lang, share in sorted_langs[1:]
            if share >= self.config.min_secondary_share and lang != "other"
        ]

        active_langs = [primary_lang] + secondary_langs
        detected_language = _format_combined_language(active_langs)

        supported_active = [l for l in active_langs if l in CANONICAL_LANG_ORDER]
        is_multilingual = len(supported_active) > 1
        is_code_mixed = self._is_block_code_mixed(lang_dist, roman_hi_detected)

        confidence = self._estimate_block_confidence(
            text=stripped,
            script_info=script_info,
            lang_dist=lang_dist,
            primary_lang=primary_lang,
            ocr_confidence=ocr_confidence,
        )

        if confidence < self.config.min_confidence:
            return BlockLanguageResult(
                block_id=block_id,
                text_length=len(safe_text),
                alpha_char_count=script_info.alpha_chars,
                primary_language="unknown",
                secondary_languages=[],
                detected_language="unknown",
                primary_script=script_info.primary_script,
                detected_scripts=script_info.detected_scripts,
                language_distribution=lang_dist,
                script_distribution=script_info.script_distribution,
                is_multilingual=False,
                is_code_mixed=False,
                confidence=confidence,
                ocr_confidence=ocr_confidence,
                notes="low_confidence",
            )

        return BlockLanguageResult(
            block_id=block_id,
            text_length=len(safe_text),
            alpha_char_count=script_info.alpha_chars,
            primary_language=primary_lang,
            secondary_languages=secondary_langs,
            detected_language=detected_language,
            primary_script=script_info.primary_script,
            detected_scripts=script_info.detected_scripts,
            language_distribution=lang_dist,
            script_distribution=script_info.script_distribution,
            is_multilingual=is_multilingual,
            is_code_mixed=is_code_mixed,
            confidence=confidence,
            ocr_confidence=ocr_confidence,
        )

    def detect_document(
        self,
        document: Union[str, Sequence[Union[str, Dict[str, Any]]], Dict[str, Any], Any],
        document_id: str = "",
    ) -> DocumentLanguageResult:
        """
        Detect language and script profile across a full document.

        Accepts:
        - Plain text string (split into non-empty lines as blocks)
        - Sequence of strings or block dicts (with 'text', optional 'block_id', 'confidence')
        - Raw OCR document dict (with 'document_id' and 'pages' -> 'blocks')
        - Pydantic OCRDocument-like object (with `.document_id` and `.pages`)
        """
        doc_id, blocks = self._extract_blocks(document, document_id)

        if not blocks:
            return DocumentLanguageResult(
                document_id=doc_id,
                primary_language="unknown",
                secondary_languages=[],
                detected_language="unknown",
                detected_scripts=[],
                language_distribution={},
                script_distribution={},
                is_multilingual=False,
                is_code_mixed=False,
                confidence=0.0,
                block_count=0,
                block_results=[],
            )

        block_results: List[BlockLanguageResult] = [
            self.detect_block(
                text=blk["text"],
                block_id=blk["block_id"],
                ocr_confidence=blk["confidence"],
            )
            for blk in blocks
        ]

        return self._aggregate_block_results(doc_id, block_results)

    def _compute_block_language_distribution(
        self, text: str, script_info: ScriptAnalysis
    ) -> Tuple[Dict[str, float], bool]:
        """Map script counts to language distribution and check Romanized Hindi."""
        lang_weights: Dict[str, float] = {}
        for script, share in script_info.script_distribution.items():
            lang = self.script_to_language.get(script, "other")
            lang_weights[lang] = lang_weights.get(lang, 0.0) + share

        roman_hi_detected = False
        if (
            self.config.enable_romanized_hindi
            and "en" in lang_weights
            and lang_weights["en"] >= 0.4
        ):
            raw_tokens = re.findall(r"[A-Za-z0-9@$]+", text)
            norm_tokens = [_normalize_ocr_latin_token(t) for t in raw_tokens]
            norm_tokens = [t for t in norm_tokens if len(t) >= 2]
            if norm_tokens:
                hi_hits = sum(1 for t in norm_tokens if t in _ROMAN_HI_MARKERS)
                en_hits = sum(1 for t in norm_tokens if t in _EN_STOPWORDS)
                if hi_hits >= self.config.romanized_hindi_min_hits:
                    roman_hi_detected = True
                    total_hits = hi_hits + en_hits
                    hi_ratio = (
                        hi_hits / total_hits
                        if total_hits > 0
                        else min(0.5, hi_hits / max(len(norm_tokens), 1))
                    )
                    # Clamp ratio so English+Hindi code-mix stays balanced
                    hi_ratio = max(0.15, min(0.85, hi_ratio))
                    en_share = lang_weights.pop("en", 0.0)
                    lang_weights["en"] = round(en_share * (1.0 - hi_ratio), 4)
                    lang_weights["hi"] = round(
                        lang_weights.get("hi", 0.0) + en_share * hi_ratio, 4
                    )

        total = sum(lang_weights.values())
        if total > 0:
            lang_weights = {
                k: round(v / total, 4) for k, v in lang_weights.items() if v > 0
            }

        return lang_weights, roman_hi_detected

    def _is_block_code_mixed(
        self, lang_dist: Dict[str, float], roman_hi_detected: bool
    ) -> bool:
        """Determine if a single block exhibits code-mixing."""
        if roman_hi_detected:
            return True
        supported_shares = [
            share
            for lang, share in lang_dist.items()
            if lang in CANONICAL_LANG_ORDER and share >= self.config.code_mix_threshold
        ]
        return len(supported_shares) >= 2

    def _estimate_block_confidence(
        self,
        text: str,
        script_info: ScriptAnalysis,
        lang_dist: Dict[str, float],
        primary_lang: str,
        ocr_confidence: Optional[float],
    ) -> float:
        """Estimate confidence in [0.0, 1.0] from length, purity, and lexical cues."""
        if primary_lang == "unknown" or not lang_dist:
            return 0.0

        alpha_count = script_info.alpha_chars
        # Length factor: short text gets lower confidence; >= 20 alpha chars saturates
        length_factor = min(1.0, 0.45 + 0.55 * (alpha_count / 20.0))

        # Purity / dominance factor
        primary_share = lang_dist.get(primary_lang, 0.0)
        dominance_factor = 0.70 + 0.30 * primary_share

        # Noise factor: penalize very high symbol/punctuation ratio
        non_ws = max(1, script_info.total_chars - script_info.whitespace_chars)
        alpha_ratio = alpha_count / non_ws
        noise_factor = 0.75 + 0.25 * min(1.0, alpha_ratio / 0.6)

        # Lexical boost for Latin/English text
        lexical_bonus = 0.0
        if primary_lang == "en":
            tokens = [_normalize_ocr_latin_token(t) for t in text.split()]
            if any(t in _EN_STOPWORDS for t in tokens if t):
                lexical_bonus = 0.05

        conf = length_factor * dominance_factor * noise_factor + lexical_bonus

        if primary_lang == "other":
            conf *= 0.85

        if ocr_confidence is not None and 0.0 <= ocr_confidence <= 1.0:
            # Mildly incorporate OCR quality without letting low OCR conf zero out valid script
            conf *= 0.85 + 0.15 * ocr_confidence

        return round(max(0.0, min(0.99, conf)), 4)

    def _extract_blocks(
        self,
        document: Union[str, Sequence[Union[str, Dict[str, Any]]], Dict[str, Any], Any],
        document_id: str,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Normalize supported document inputs into a list of block dicts."""
        blocks: List[Dict[str, Any]] = []
        resolved_id = document_id

        if isinstance(document, str):
            for idx, line in enumerate(document.splitlines()):
                if line.strip():
                    blocks.append(
                        {"block_id": f"line_{idx + 1}", "text": line, "confidence": None}
                    )
            return resolved_id, blocks

        if isinstance(document, dict):
            resolved_id = resolved_id or str(document.get("document_id", ""))
            if "pages" in document:
                for page in document.get("pages", []):
                    for idx, blk in enumerate(page.get("blocks", [])):
                        blocks.append(
                            {
                                "block_id": str(blk.get("block_id", f"b_{idx + 1}")),
                                "text": blk.get("text", "") or "",
                                "confidence": blk.get("confidence"),
                            }
                        )
            elif "blocks" in document:
                for idx, blk in enumerate(document.get("blocks", [])):
                    blocks.append(
                        {
                            "block_id": str(blk.get("block_id", f"b_{idx + 1}")),
                            "text": blk.get("text", "") or "",
                            "confidence": blk.get("confidence"),
                        }
                    )
            elif "text" in document:
                blocks.append(
                    {
                        "block_id": str(document.get("block_id", "b_1")),
                        "text": document.get("text", "") or "",
                        "confidence": document.get("confidence"),
                    }
                )
            return resolved_id, blocks

        # Pydantic OCRDocument or similar object
        if hasattr(document, "pages"):
            resolved_id = resolved_id or str(getattr(document, "document_id", ""))
            for page in getattr(document, "pages", []):
                for idx, blk in enumerate(getattr(page, "blocks", [])):
                    blocks.append(
                        {
                            "block_id": str(getattr(blk, "block_id", f"b_{idx + 1}")),
                            "text": getattr(blk, "text", "") or "",
                            "confidence": getattr(blk, "confidence", None),
                        }
                    )
            return resolved_id, blocks

        if isinstance(document, Sequence):
            for idx, item in enumerate(document):
                if isinstance(item, str):
                    blocks.append(
                        {"block_id": f"b_{idx + 1}", "text": item, "confidence": None}
                    )
                elif isinstance(item, dict):
                    blocks.append(
                        {
                            "block_id": str(item.get("block_id", f"b_{idx + 1}")),
                            "text": item.get("text", "") or "",
                            "confidence": item.get("confidence"),
                        }
                    )
                elif hasattr(item, "text"):
                    blocks.append(
                        {
                            "block_id": str(getattr(item, "block_id", f"b_{idx + 1}")),
                            "text": getattr(item, "text", "") or "",
                            "confidence": getattr(item, "confidence", None),
                        }
                    )
            return resolved_id, blocks

        return resolved_id, blocks

    def _aggregate_block_results(
        self, document_id: str, block_results: List[BlockLanguageResult]
    ) -> DocumentLanguageResult:
        """Aggregate block-level results weighted by alphabetic character counts."""
        valid_blocks = [
            b for b in block_results if b.alpha_char_count > 0 and b.language_distribution
        ]

        if not valid_blocks:
            return DocumentLanguageResult(
                document_id=document_id,
                primary_language="unknown",
                secondary_languages=[],
                detected_language="unknown",
                detected_scripts=[],
                language_distribution={},
                script_distribution={},
                is_multilingual=False,
                is_code_mixed=False,
                confidence=0.0,
                block_count=len(block_results),
                block_results=block_results,
            )

        total_alpha = sum(b.alpha_char_count for b in valid_blocks)
        agg_lang: Dict[str, float] = {}
        agg_script: Dict[str, float] = {}

        for blk in valid_blocks:
            weight = blk.alpha_char_count
            for lang, share in blk.language_distribution.items():
                agg_lang[lang] = agg_lang.get(lang, 0.0) + weight * share
            for script, share in blk.script_distribution.items():
                agg_script[script] = agg_script.get(script, 0.0) + weight * share

        lang_dist = {
            k: round(v / total_alpha, 4) for k, v in agg_lang.items() if v > 0
        }
        script_dist = {
            k: round(v / total_alpha, 4) for k, v in agg_script.items() if v > 0
        }

        sorted_langs = sorted(lang_dist.items(), key=lambda x: x[1], reverse=True)
        primary_lang = sorted_langs[0][0] if sorted_langs else "unknown"

        # Secondary languages: present above share threshold OR detected reliably in a block
        secondary_set = {
            lang
            for lang, share in sorted_langs[1:]
            if share >= self.config.min_secondary_share and lang != "other"
        }
        for blk in valid_blocks:
            if (
                blk.primary_language in CANONICAL_LANG_ORDER
                and blk.primary_language != primary_lang
                and blk.alpha_char_count >= self.config.min_secondary_chars
                and blk.confidence >= self.config.min_confidence
            ):
                secondary_set.add(blk.primary_language)
            for sec in blk.secondary_languages:
                if sec in CANONICAL_LANG_ORDER and sec != primary_lang:
                    secondary_set.add(sec)

        secondary_langs = [
            l for l in CANONICAL_LANG_ORDER if l in secondary_set and l != primary_lang
        ]
        detected_language = _format_combined_language([primary_lang] + secondary_langs)

        detected_scripts = [
            s
            for s, share in sorted(script_dist.items(), key=lambda x: x[1], reverse=True)
            if share >= self.config.min_secondary_share
            or any(s in b.detected_scripts for b in valid_blocks)
        ]

        supported_present = [
            l for l in ([primary_lang] + secondary_langs) if l in CANONICAL_LANG_ORDER
        ]
        is_multilingual = len(supported_present) > 1
        is_code_mixed = any(b.is_code_mixed for b in valid_blocks)

        weighted_conf = sum(
            b.confidence * b.alpha_char_count for b in valid_blocks
        ) / max(total_alpha, 1)

        return DocumentLanguageResult(
            document_id=document_id,
            primary_language=primary_lang,
            secondary_languages=secondary_langs,
            detected_language=detected_language,
            detected_scripts=detected_scripts,
            language_distribution=lang_dist,
            script_distribution=script_dist,
            is_multilingual=is_multilingual,
            is_code_mixed=is_code_mixed,
            confidence=round(min(0.99, weighted_conf), 4),
            block_count=len(block_results),
            block_results=block_results,
        )
