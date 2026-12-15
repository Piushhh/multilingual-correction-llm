"""
Lightweight, extensible document domain classifier for multilingual OCR text.

Supports: forms, receipts, invoices, letters, identity, general, and unknown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from src.document_ai.domain.features import (
    extract_document_characteristics,
    extract_text_from_document,
)
from src.document_ai.domain.schemas import (
    DocumentCharacteristics,
    DomainClassificationResult,
)


@dataclass
class CategoryRule:
    """Extensible rule definition for a document category."""

    name: str
    strong_keywords: Tuple[str, ...] = ()
    weak_keywords: Tuple[str, ...] = ()
    patterns: Tuple[Tuple[str, str], ...] = ()  # (label, regex)
    char_scorer: Optional[Callable[[DocumentCharacteristics], float]] = None


@dataclass
class DomainClassifierConfig:
    """Configurable thresholds for document domain classification."""

    min_alpha_chars: int = 5
    min_words_for_general: int = 3
    unknown_score_threshold: float = 0.8
    general_fallback_threshold: float = 1.6
    softmax_temperature: float = 1.8


def _score_forms_chars(c: DocumentCharacteristics) -> float:
    score = 0.0
    if c.has_blank_placeholders:
        score += 2.2
    if c.has_checkboxes:
        score += 2.0
    if c.key_value_line_count >= 3:
        score += min(2.5, 0.6 * c.key_value_line_count)
    elif c.key_value_line_count >= 1:
        score += 0.7
    return score


def _score_receipts_chars(c: DocumentCharacteristics) -> float:
    score = 0.0
    if c.currency_mention_count >= 1:
        score += min(2.0, 0.8 * c.currency_mention_count)
    if c.has_itemized_amounts:
        score += 1.5
    if c.date_mention_count >= 1 and c.numeric_line_ratio >= 0.25:
        score += 1.0
    if c.line_count >= 3 and c.avg_line_length <= 35:
        score += 0.6
    return score


def _score_invoices_chars(c: DocumentCharacteristics) -> float:
    score = 0.0
    if c.currency_mention_count >= 1:
        score += min(2.0, 0.7 * c.currency_mention_count)
    if c.has_itemized_amounts:
        score += 1.5
    if c.date_mention_count >= 1 and c.key_value_line_count >= 2:
        score += 1.2
    return score


def _score_letters_chars(c: DocumentCharacteristics) -> float:
    score = 0.0
    if c.has_salutation:
        score += 2.8
    if c.has_signoff:
        score += 2.8
    if c.line_count >= 3 and c.avg_line_length >= 35 and not c.has_itemized_amounts:
        score += 0.8
    return score


def _score_identity_chars(c: DocumentCharacteristics) -> float:
    score = 0.0
    if c.has_id_number_pattern:
        score += 3.0
    if c.key_value_line_count >= 2 and c.date_mention_count >= 1:
        score += 1.0
    return score


def _build_default_categories() -> Dict[str, CategoryRule]:
    """Construct default multilingual category rules (EN, HI, BN)."""
    return {
        "forms": CategoryRule(
            name="forms",
            strong_keywords=(
                "application form", "registration form", "enrollment form",
                "declaration", "signature of applicant", "applicant name",
                "fill in the", "tick the", "office use only", "checkbox",
                "आवेदन पत्र", "प्रपत्र", "आवेदक का नाम", "हस्ताक्षर", "घोषणा",
                "আবেদনপত্র", "ফর্ম", "আবেদনকারীর নাম", "স্বাক্ষর", "ঘোষণা",
            ),
            weak_keywords=(
                "form", "applicant", "signature", "gender", "occupation",
                "nationality", "address", "email", "phone", "submit", "date",
                "नाम", "पता", "दिनांक", "मोबाइल",
                "নাম", "ঠিকানা", "তারিখ", "মোবাইল",
            ),
            patterns=(
                ("form_header", r"\b(?:application|registration|consent|feedback)\s+form\b"),
                ("signature_line", r"\b(?:signature|sign)\s*(?:of|:|_)"),
                ("office_use", r"\bfor\s+office\s+use\s+only\b"),
            ),
            char_scorer=_score_forms_chars,
        ),
        "receipts": CategoryRule(
            name="receipts",
            strong_keywords=(
                "receipt", "cash receipt", "payment receipt", "thank you for shopping",
                "cashier", "pos", "change due", "amount paid", "tendered",
                "रसीद", "भुगतान रसीद", "नकद",
                "রসিদ", "নগদ", "মূল্য পরিশোধ",
            ),
            weak_keywords=(
                "total", "subtotal", "tax", "gst", "vat", "cash", "card",
                "paid", "qty", "item", "store", "mart", "bill", "change",
                "कुल", "राशि", "मोट", "টাকা",
            ),
            patterns=(
                ("receipt_no", r"\b(?:receipt|rcpt|bill)\s*(?:no\.?|number|#|:)\s*[a-z0-9-]+"),
                ("thank_you_shop", r"\bthank\s+you\s+for\s+(?:shopping|visiting|your\s+purchase)\b"),
                ("total_line", r"\b(?:grand\s+total|total\s+paid|amount\s+paid)\b"),
            ),
            char_scorer=_score_receipts_chars,
        ),
        "invoices": CategoryRule(
            name="invoices",
            strong_keywords=(
                "invoice", "tax invoice", "proforma invoice", "bill to",
                "ship to", "due date", "purchase order", "po number",
                "gstin", "hsn", "invoice number", "amount due", "balance due",
                "चालान", "कर चालान", "देय राशि",
                "চালান", "ইনভয়েস", "মোট প্রদেয়",
            ),
            weak_keywords=(
                "subtotal", "discount", "quantity", "unit price", "rate",
                "amount", "tax", "igst", "cgst", "sgst", "vendor", "terms",
                "कुल राशि", "कर", "दर",
            ),
            patterns=(
                ("invoice_no", r"\b(?:inv|invoice)\s*(?:no\.?|number|#|:)\s*[a-z0-9-]+"),
                ("bill_ship_to", r"\b(?:bill\s+to|ship\s+to|billed\s+to)\b"),
                ("due_date", r"\b(?:due\s+date|payment\s+terms)\b"),
            ),
            char_scorer=_score_invoices_chars,
        ),
        "letters": CategoryRule(
            name="letters",
            strong_keywords=(
                "dear sir", "dear madam", "to whom it may concern",
                "yours sincerely", "yours faithfully", "best regards",
                "warm regards", "subject:", "resignation", "cover letter",
                "महोदय", "भवदीय", "विषय:", "प्रिय",
                "মহোদয়", "বিনীত", "বিষয়:", "প্রিয়",
            ),
            weak_keywords=(
                "regards", "sincerely", "faithfully", "attached", "enclosed",
                "request", "inform", "kindly", "please", "thank you",
                "धन्यवाद", "নমস্কার", "ধন্যবাদ",
            ),
            patterns=(
                ("salutation", r"(?:^|\n)\s*(?:dear|respected)\s+[a-z\u0900-\u09ff]+"),
                ("subject_line", r"(?:^|\n)\s*(?:subject|sub|विषय|বিষয়)\s*:"),
                ("closing", r"\b(?:yours\s+(?:sincerely|faithfully|truly)|warm\s+regards)\b"),
            ),
            char_scorer=_score_letters_chars,
        ),
        "identity": CategoryRule(
            name="identity",
            strong_keywords=(
                "passport", "aadhaar", "aadhar", "unique identification",
                "permanent account number", "pan card", "driving licence",
                "driving license", "voter id", "election commission",
                "national identity", "identity card", "id card", "govt of india",
                "पहचान पत्र", "आधार", "जन्म तिथि", "পাসপোর্ট",
                "জাতীয় পরিচয়পত্র", "পরিচয়পত্র", "জন্ম তারিখ",
            ),
            weak_keywords=(
                "date of birth", "dob", "father's name", "mother's name",
                "issue date", "expiry date", "nationality", "citizen",
                "blood group", "sex", "male", "female",
                "पिता का नाम", "জন্ম", "পিতার নাম",
            ),
            patterns=(
                ("dob_field", r"\b(?:d\.?o\.?b\.?|date\s+of\s+birth|जन्म\s+तिथि|জন্ম\s+তারিখ)\b"),
                ("id_header", r"\b(?:identity\s+card|passport\s+no|aadhaar|pan\s+card)\b"),
            ),
            char_scorer=_score_identity_chars,
        ),
    }


def _keyword_in_text(keyword: str, lowered_text: str) -> bool:
    """Match ASCII keywords with word boundaries and non-ASCII via substring."""
    if keyword.isascii():
        pattern = r"\b" + re.escape(keyword) + r"\b"
        return bool(re.search(pattern, lowered_text))
    return keyword in lowered_text


class DomainClassifier:
    """
    Lightweight, rule-and-feature-based document domain classifier.

    Handles multilingual, noisy, and incomplete OCR text without external APIs
    or large pretrained models.
    """

    SUPPORTED_CATEGORIES: Tuple[str, ...] = (
        "forms",
        "receipts",
        "invoices",
        "letters",
        "identity",
        "general",
        "unknown",
    )

    def __init__(
        self,
        config: Optional[DomainClassifierConfig] = None,
        categories: Optional[Dict[str, CategoryRule]] = None,
    ) -> None:
        self.config = config or DomainClassifierConfig()
        self.categories: Dict[str, CategoryRule] = _build_default_categories()
        if categories:
            self.categories.update(categories)

    def register_category(self, rule: CategoryRule) -> None:
        """Register or override a category rule for extensibility."""
        self.categories[rule.name.lower()] = rule

    def classify(
        self,
        document: Union[str, Sequence[Union[str, Dict[str, Any]]], Dict[str, Any], Any],
    ) -> DomainClassificationResult:
        """
        Classify a document from plain text, block list, raw OCR dict, or OCRDocument.
        """
        text = extract_text_from_document(document)
        stripped = text.strip() if isinstance(text, str) else ""
        characteristics = extract_document_characteristics(stripped)

        alpha_chars = sum(1 for ch in stripped if ch.isalpha())
        if not stripped or alpha_chars < self.config.min_alpha_chars:
            return DomainClassificationResult(
                domain="unknown",
                confidence=0.0,
                alternatives=[],
                characteristics=characteristics,
                scores={"unknown": 1.0},
                notes="insufficient_text" if stripped else "empty_text",
            )

        lowered = stripped.lower()
        raw_scores: Dict[str, float] = {}
        matched_keywords: Dict[str, List[str]] = {}
        matched_patterns: Dict[str, List[str]] = {}

        for cat_name, rule in self.categories.items():
            score = 0.0
            kw_hits: List[str] = []
            pat_hits: List[str] = []

            for kw in rule.strong_keywords:
                if _keyword_in_text(kw.lower(), lowered):
                    score += 2.5
                    kw_hits.append(kw)

            for kw in rule.weak_keywords:
                if _keyword_in_text(kw.lower(), lowered):
                    score += 0.75
                    kw_hits.append(kw)

            for pat_label, pat_regex in rule.patterns:
                if re.search(pat_regex, lowered, re.IGNORECASE):
                    score += 2.0
                    pat_hits.append(pat_label)

            if rule.char_scorer is not None:
                score += rule.char_scorer(characteristics)

            raw_scores[cat_name] = round(score, 4)
            matched_keywords[cat_name] = kw_hits
            matched_patterns[cat_name] = pat_hits

        sorted_cats = sorted(raw_scores.items(), key=lambda x: x[1], reverse=True)
        top_cat, top_score = sorted_cats[0]

        # If no specialized category has meaningful evidence:
        if top_score < self.config.unknown_score_threshold:
            if characteristics.word_count >= self.config.min_words_for_general:
                return DomainClassificationResult(
                    domain="general",
                    confidence=round(
                        min(0.85, 0.55 + 0.03 * min(10, characteristics.word_count)),
                        4,
                    ),
                    alternatives=[
                        {cat: round(sc, 4)}
                        for cat, sc in sorted_cats[:3]
                        if sc > 0
                    ],
                    characteristics=characteristics,
                    scores={"general": 0.75},
                    notes="general_prose_fallback",
                )
            return DomainClassificationResult(
                domain="unknown",
                confidence=0.25,
                alternatives=[],
                characteristics=characteristics,
                scores={"unknown": 1.0},
                notes="insufficient_category_evidence",
            )

        # If score is weak and text looks like general prose, classify as general
        if (
            top_score < self.config.general_fallback_threshold
            and not matched_keywords[top_cat]
            and not matched_patterns[top_cat]
            and characteristics.word_count >= self.config.min_words_for_general
        ):
            return DomainClassificationResult(
                domain="general",
                confidence=0.62,
                alternatives=[{top_cat: round(top_score / 5.0, 4)}],
                characteristics=characteristics,
                scores={"general": 0.62, top_cat: round(top_score / 5.0, 4)},
                notes="weak_signal_general_fallback",
            )

        # Compute softmax-like normalized scores over active categories + general
        temp = max(0.5, self.config.softmax_temperature)
        score_map = dict(raw_scores)
        score_map["general"] = max(0.5, self.config.general_fallback_threshold * 0.5)

        max_s = max(score_map.values())
        exp_scores = {
            k: math.exp((v - max_s) / temp) for k, v in score_map.items()
        }
        exp_sum = sum(exp_scores.values()) or 1.0
        probs = {k: round(v / exp_sum, 4) for k, v in exp_scores.items()}

        # Boost confidence when multiple distinct signals (keywords + patterns/chars) agree
        second_score = sorted_cats[1][1] if len(sorted_cats) > 1 else 0.0
        margin = max(0.0, top_score - second_score)
        signal_count = len(matched_keywords[top_cat]) + len(matched_patterns[top_cat])
        confidence = min(
            0.98,
            max(
                probs[top_cat],
                0.45 + 0.08 * min(5, signal_count) + 0.05 * min(4.0, margin),
            ),
        )
        confidence = round(confidence, 4)

        alternatives = [
            {cat: probs[cat]}
            for cat, _ in sorted(probs.items(), key=lambda x: x[1], reverse=True)
            if cat != top_cat and probs[cat] >= 0.05
        ][:3]

        return DomainClassificationResult(
            domain=top_cat,
            confidence=confidence,
            alternatives=alternatives,
            matched_keywords=matched_keywords[top_cat],
            matched_patterns=matched_patterns[top_cat],
            characteristics=characteristics,
            scores=probs,
        )
