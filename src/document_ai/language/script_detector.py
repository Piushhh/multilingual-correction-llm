"""
Unicode script detection utilities for multilingual OCR text.

Supports Latin, Devanagari, Bengali, and Other scripts while cleanly
separating digits, whitespace, punctuation, and symbols.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import unicodedata


# Unicode codepoint ranges for supported scripts (letters and combining marks)
SCRIPT_RANGES: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "devanagari": (
        (0x0900, 0x097F),  # Devanagari
        (0xA8E0, 0xA8FF),  # Devanagari Extended
        (0x1CD0, 0x1CFF),  # Vedic Extensions
    ),
    "bengali": (
        (0x0980, 0x09FF),  # Bengali
    ),
    "latin": (
        (0x0041, 0x005A),  # A-Z
        (0x0061, 0x007A),  # a-z
        (0x00C0, 0x00D6),  # Latin-1 Supplement letters
        (0x00D8, 0x00F6),
        (0x00F8, 0x024F),  # Latin Extended-A & B
        (0x1E00, 0x1EFF),  # Latin Extended Additional
    ),
}

# Script-specific digit ranges (counted as digits, not alphabetic prose)
SCRIPT_DIGIT_RANGES: Tuple[Tuple[int, int], ...] = (
    (0x0030, 0x0039),  # ASCII 0-9
    (0x0966, 0x096F),  # Devanagari digits
    (0x09E6, 0x09EF),  # Bengali digits
)


@dataclass(frozen=True)
class ScriptAnalysis:
    """Detailed character-level script breakdown for a text string."""

    total_chars: int
    alpha_chars: int
    digit_chars: int
    punctuation_chars: int
    whitespace_chars: int
    other_chars: int
    script_counts: Dict[str, int] = field(default_factory=dict)
    script_distribution: Dict[str, float] = field(default_factory=dict)
    primary_script: str = "unknown"
    detected_scripts: List[str] = field(default_factory=list)


def _in_ranges(codepoint: int, ranges: Tuple[Tuple[int, int], ...]) -> bool:
    for start, end in ranges:
        if start <= codepoint <= end:
            return True
    return False


def classify_char_script(ch: str) -> str:
    """
    Classify a single character into a script name or non-script category.

    Returns one of: 'latin', 'devanagari', 'bengali', 'other_alpha',
    'digit', 'whitespace', 'punctuation', 'symbol'.
    """
    if not ch:
        return "symbol"

    if ch.isspace():
        return "whitespace"

    cp = ord(ch)
    cat = unicodedata.category(ch)

    if cat.startswith("N") or _in_ranges(cp, SCRIPT_DIGIT_RANGES):
        return "digit"

    # Letters (L*) and combining marks (M* — matras, nukta, anusvara, virama, etc.)
    if cat.startswith(("L", "M")):
        for script_name, ranges in SCRIPT_RANGES.items():
            if _in_ranges(cp, ranges):
                return script_name
        return "other_alpha"

    if cat.startswith("P"):
        return "punctuation"

    return "symbol"


class ScriptDetector:
    """
    Detects Unicode scripts and computes script distributions for OCR text.
    """

    def __init__(self, min_script_share: float = 0.08, min_script_chars: int = 2) -> None:
        """
        Args:
            min_script_share: Minimum fraction of alphabetic chars for a script
                              to be included in `detected_scripts`.
            min_script_chars: Minimum character count for a script to be included
                              in `detected_scripts` (prevents single-char noise).
        """
        self.min_script_share = min_script_share
        self.min_script_chars = min_script_chars

    def analyze(self, text: str) -> ScriptAnalysis:
        """Analyze script composition of the given text."""
        if not text:
            return ScriptAnalysis(
                total_chars=0,
                alpha_chars=0,
                digit_chars=0,
                punctuation_chars=0,
                whitespace_chars=0,
                other_chars=0,
                script_counts={},
                script_distribution={},
                primary_script="unknown",
                detected_scripts=[],
            )

        counts: Dict[str, int] = {
            "latin": 0,
            "devanagari": 0,
            "bengali": 0,
            "other": 0,
        }
        digit_chars = 0
        punct_chars = 0
        ws_chars = 0
        other_sym_chars = 0

        for ch in text:
            kind = classify_char_script(ch)
            if kind in ("latin", "devanagari", "bengali"):
                counts[kind] += 1
            elif kind == "other_alpha":
                counts["other"] += 1
            elif kind == "digit":
                digit_chars += 1
            elif kind == "whitespace":
                ws_chars += 1
            elif kind == "punctuation":
                punct_chars += 1
            else:
                other_sym_chars += 1

        alpha_chars = sum(counts.values())
        if alpha_chars == 0:
            return ScriptAnalysis(
                total_chars=len(text),
                alpha_chars=0,
                digit_chars=digit_chars,
                punctuation_chars=punct_chars,
                whitespace_chars=ws_chars,
                other_chars=other_sym_chars,
                script_counts={k: v for k, v in counts.items() if v > 0},
                script_distribution={},
                primary_script="unknown",
                detected_scripts=[],
            )

        distribution = {
            script: round(cnt / alpha_chars, 4)
            for script, cnt in counts.items()
            if cnt > 0
        }

        # Sort scripts by count descending
        sorted_scripts = sorted(
            ((s, c) for s, c in counts.items() if c > 0),
            key=lambda item: item[1],
            reverse=True,
        )
        primary_script = sorted_scripts[0][0]

        detected = [
            script
            for script, cnt in sorted_scripts
            if cnt >= self.min_script_chars and (cnt / alpha_chars) >= self.min_script_share
        ]
        if not detected and sorted_scripts[0][1] >= self.min_script_chars:
            detected = [primary_script]

        return ScriptAnalysis(
            total_chars=len(text),
            alpha_chars=alpha_chars,
            digit_chars=digit_chars,
            punctuation_chars=punct_chars,
            whitespace_chars=ws_chars,
            other_chars=other_sym_chars,
            script_counts={k: v for k, v in counts.items() if v > 0},
            script_distribution=distribution,
            primary_script=primary_script,
            detected_scripts=detected,
        )
