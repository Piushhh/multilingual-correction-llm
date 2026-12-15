"""
Structural and lexical feature extraction for OCR document domain classification.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Union

from src.document_ai.domain.schemas import DocumentCharacteristics


# Currency symbols and codes (INR, USD, BDT, EUR, etc.)
_CURRENCY_RE = re.compile(
    r"(?:₹|\$|€|£|৳|rs\.?|inr|usd|bdt|taka|rupees)\s*\d|\d+(?:[.,]\d{2})\s*(?:rs\.?|inr|usd|bdt|/-)",
    re.IGNORECASE,
)

# Itemized price at end of line (e.g. "Widget x2   150.00" or "Total: ₹ 500")
_ITEMIZED_AMOUNT_RE = re.compile(
    r"(?:^|\s)(?:₹|\$|€|£|৳|rs\.?)?\s*\d{1,7}(?:,\d{3})*(?:\.\d{2})\s*$",
    re.MULTILINE,
)

# Common date formats (DD/MM/YYYY, YYYY-MM-DD, DD Month YYYY)
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{2,4})\b",
    re.IGNORECASE,
)

# Key-value form/invoice lines like "Name: John", "Date : 12/05/2025", "नाम:"
_KEY_VALUE_RE = re.compile(r"^[^\n:]{2,40}:\s*\S*.*$", re.MULTILINE)

# Blank fill-in placeholders
_BLANK_PLACEHOLDER_RE = re.compile(r"_{3,}|\.{4,}|\[[\s_]{1,3}\]|☐|☑|□")
_CHECKBOX_RE = re.compile(r"\[[\sxX✓✔]?\]|☐|☑|□")

# Letter salutations & sign-offs (English, Hindi, Bengali)
_SALUTATION_RE = re.compile(
    r"(?:^|\n)\s*(?:dear\s+\w+|to\s+whom\s+it\s+may\s+concern|respected\s+(?:sir|madam)|"
    r"प्रिय\s+|आदरणीय\s+|महोदय|প্রিয়\s+|মাননীয়\s+|মহোদয়)",
    re.IGNORECASE,
)
_SIGNOFF_RE = re.compile(
    r"(?:sincerely|yours\s+(?:faithfully|truly|sincerely)|best\s+regards|warm\s+regards|"
    r"भवदीय|आपका\s+विश्वासी|धन्यवाद|বিনীত|আপনার\s+বিশ্বস্ত|ধন্যবাদ)",
    re.IGNORECASE,
)

# Identity document number patterns (Aadhaar-like 4-4-4, PAN-like ABCDE1234F, Passport, NID)
_ID_NUMBER_RE = re.compile(
    r"\b(?:\d{4}\s+\d{4}\s+\d{4}|[A-Z]{5}\d{4}[A-Z]|[A-Z]\d{7}|"
    r"(?:id|nid|aadhaar|pan|passport|voter)\s*(?:no\.?|number|#|:)?\s*[A-Z0-9-]{5,})\b",
    re.IGNORECASE,
)


def extract_text_from_document(
    document: Union[str, Sequence[Union[str, Dict[str, Any]]], Dict[str, Any], Any],
) -> str:
    """
    Normalize plain text, block lists, raw OCR dicts, or OCRDocument objects
    into a single newline-joined OCR text string.
    """
    if isinstance(document, str):
        return document

    lines: List[str] = []
    if isinstance(document, dict):
        if "pages" in document:
            for page in document.get("pages", []):
                for blk in page.get("blocks", []):
                    txt = str(blk.get("text", "") or "").strip()
                    if txt:
                        lines.append(txt)
        elif "blocks" in document:
            for blk in document.get("blocks", []):
                txt = str(blk.get("text", "") or "").strip()
                if txt:
                    lines.append(txt)
        elif "text" in document:
            return str(document.get("text", "") or "")
        return "\n".join(lines)

    if hasattr(document, "pages"):
        for page in getattr(document, "pages", []):
            for blk in getattr(page, "blocks", []):
                txt = str(getattr(blk, "text", "") or "").strip()
                if txt:
                    lines.append(txt)
        return "\n".join(lines)

    if isinstance(document, Sequence):
        for item in document:
            if isinstance(item, str) and item.strip():
                lines.append(item.strip())
            elif isinstance(item, dict):
                txt = str(item.get("text", "") or "").strip()
                if txt:
                    lines.append(txt)
            elif hasattr(item, "text"):
                txt = str(getattr(item, "text", "") or "").strip()
                if txt:
                    lines.append(txt)
        return "\n".join(lines)

    return ""


def extract_document_characteristics(text: str) -> DocumentCharacteristics:
    """Extract structural and surface characteristics from OCR text."""
    if not text or not text.strip():
        return DocumentCharacteristics()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    line_count = len(lines)
    words = text.split()
    avg_line_len = (
        sum(len(ln) for ln in lines) / line_count if line_count > 0 else 0.0
    )

    numeric_lines = sum(
        1 for ln in lines if sum(c.isdigit() for c in ln) >= max(2, len(ln) * 0.3)
    )
    numeric_line_ratio = numeric_lines / line_count if line_count > 0 else 0.0

    return DocumentCharacteristics(
        char_count=len(text),
        word_count=len(words),
        line_count=line_count,
        avg_line_length=round(avg_line_len, 2),
        key_value_line_count=len(_KEY_VALUE_RE.findall(text)),
        currency_mention_count=len(_CURRENCY_RE.findall(text)),
        date_mention_count=len(_DATE_RE.findall(text)),
        numeric_line_ratio=round(numeric_line_ratio, 4),
        has_blank_placeholders=bool(_BLANK_PLACEHOLDER_RE.search(text)),
        has_checkboxes=bool(_CHECKBOX_RE.search(text)),
        has_salutation=bool(_SALUTATION_RE.search(text)),
        has_signoff=bool(_SIGNOFF_RE.search(text)),
        has_itemized_amounts=bool(_ITEMIZED_AMOUNT_RE.search(text)),
        has_id_number_pattern=bool(_ID_NUMBER_RE.search(text)),
    )
