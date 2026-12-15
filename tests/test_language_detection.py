"""
Unit tests for Member 2 multilingual language and script detection
(`src/document_ai/language/`).
"""

import pytest

from src.document_ai.language import (
    BlockLanguageResult,
    DocumentLanguageResult,
    LanguageDetector,
    LanguageDetectorConfig,
    ScriptDetector,
)


@pytest.fixture
def detector() -> LanguageDetector:
    return LanguageDetector()


# ── Single-language tests ────────────────────────────────────────────────


def test_english_only_text(detector: LanguageDetector):
    text = "The neural network achieved state of the art accuracy on the test set."
    res = detector.detect_block(text, block_id="en_1")

    assert isinstance(res, BlockLanguageResult)
    assert res.primary_language == "en"
    assert res.secondary_languages == []
    assert res.detected_language == "en"
    assert res.primary_script == "latin"
    assert res.detected_scripts == ["latin"]
    assert res.is_multilingual is False
    assert res.is_code_mixed is False
    assert res.confidence >= 0.85
    assert res.language_distribution["en"] == pytest.approx(1.0)


def test_hindi_only_text(detector: LanguageDetector):
    text = "वह बाज़ार से ताज़ी सब्ज़ियाँ और फल खरीद रही है।"
    res = detector.detect_block(text, block_id="hi_1")

    assert res.primary_language == "hi"
    assert res.secondary_languages == []
    assert res.detected_language == "hi"
    assert res.primary_script == "devanagari"
    assert res.detected_scripts == ["devanagari"]
    assert res.is_multilingual is False
    assert res.is_code_mixed is False
    assert res.confidence >= 0.80


def test_bengali_only_text(detector: LanguageDetector):
    text = "আমি বাংলায় কথা বলি এবং এটি একটি সরকারি আবেদনপত্র।"
    res = detector.detect_block(text, block_id="bn_1")

    assert res.primary_language == "bn"
    assert res.secondary_languages == []
    assert res.detected_language == "bn"
    assert res.primary_script == "bengali"
    assert res.detected_scripts == ["bengali"]
    assert res.is_multilingual is False
    assert res.is_code_mixed is False
    assert res.confidence >= 0.80


# ── Multilingual & code-mixed tests ──────────────────────────────────────


def test_english_hindi_mixed_script_text(detector: LanguageDetector):
    text = "Deep learning एक बहुत ही महत्वपूर्ण तकनीक है।"
    res = detector.detect_block(text, block_id="en_hi_1")

    assert res.detected_language == "en+hi"
    assert res.is_multilingual is True
    assert res.is_code_mixed is True
    assert set(res.detected_scripts) == {"latin", "devanagari"}
    assert "en" in res.language_distribution
    assert "hi" in res.language_distribution


def test_english_hindi_romanized_code_mixed(detector: LanguageDetector):
    text = "Main kal office jaunga aur meeting ke baad report bhejunga."
    res = detector.detect_block(text, block_id="hinglish_1")

    assert res.detected_language == "en+hi"
    assert res.is_multilingual is True
    assert res.is_code_mixed is True
    assert res.primary_script == "latin"


def test_english_bengali_mixed_text(detector: LanguageDetector):
    text = "Please submit the আবেদনপত্র before Friday."
    res = detector.detect_block(text, block_id="en_bn_1")

    assert res.detected_language == "en+bn"
    assert res.is_multilingual is True
    assert res.is_code_mixed is True
    assert set(res.detected_scripts) == {"latin", "bengali"}


def test_hindi_bengali_mixed_text(detector: LanguageDetector):
    text = "यह मेरा नाम है और এটি আমার ঠিকানা।"
    res = detector.detect_block(text, block_id="hi_bn_1")

    assert res.detected_language == "hi+bn"
    assert res.is_multilingual is True
    assert res.is_code_mixed is True
    assert set(res.detected_scripts) == {"devanagari", "bengali"}


def test_three_language_mixed_text(detector: LanguageDetector):
    text = "Invoice Number 101: कुल राशि और মোট টাকা এখানে দেখানো হয়েছে।"
    res = detector.detect_block(text, block_id="en_hi_bn_1")

    assert res.detected_language == "en+hi+bn"
    assert res.is_multilingual is True
    assert res.is_code_mixed is True
    assert set(res.detected_scripts) == {"latin", "devanagari", "bengali"}
    assert len(res.language_distribution) == 3


# ── Edge cases: short, empty, noisy, numbers/symbols ─────────────────────


def test_empty_and_whitespace_text(detector: LanguageDetector):
    for empty in ("", "   ", "\n\t  ", None):
        res = detector.detect_block(empty, block_id="empty")
        assert res.primary_language == "unknown"
        assert res.detected_language == "unknown"
        assert res.confidence == 0.0
        assert res.notes == "empty_text"


def test_numbers_and_special_characters(detector: LanguageDetector):
    for sym in ("1234567890", "₹ 1,250.00", "--- *** ### !!!", "09/12/2026"):
        res = detector.detect_block(sym, block_id="sym")
        assert res.primary_language == "unknown"
        assert res.detected_language == "unknown"
        assert res.confidence == 0.0
        assert res.notes == "numeric_or_symbol_only"


def test_single_character_not_forced(detector: LanguageDetector):
    for single in ("a", "अ", "অ"):
        res = detector.detect_block(single, block_id="single")
        assert res.primary_language == "unknown"
        assert res.detected_language == "unknown"
        assert res.confidence == 0.0
        assert res.notes == "insufficient_text"


def test_short_text_lower_confidence(detector: LanguageDetector):
    short_res = detector.detect_block("Name", block_id="short")
    long_res = detector.detect_block(
        "Applicant full name and permanent residential address", block_id="long"
    )
    assert short_res.primary_language == "en"
    assert short_res.confidence < long_res.confidence


def test_noisy_ocr_output(detector: LanguageDetector):
    noisy = "Th1s 1s an examp1e 0f n0isy 0CR text w1th @rtifacts!!"
    res = detector.detect_block(noisy, block_id="noisy_1", ocr_confidence=0.62)

    assert res.primary_language == "en"
    assert res.primary_script == "latin"
    assert res.ocr_confidence == pytest.approx(0.62)
    assert res.confidence > 0.5


def test_other_unsupported_script(detector: LanguageDetector):
    arabic_text = "مرحبا بكم في هذا المستند الرسمي"
    res = detector.detect_block(arabic_text, block_id="ar_1")

    assert res.primary_language == "other"
    assert res.detected_language == "other"
    assert res.primary_script == "other"


# ── Document-level aggregation & extensibility ───────────────────────────


def test_document_level_multilingual_aggregation(detector: LanguageDetector):
    ocr_doc = {
        "document_id": "doc_multi_lang",
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {"block_id": "b1", "text": "APPLICATION FORM", "confidence": 0.95},
                    {"block_id": "b2", "text": "आवेदक का पूरा नाम और पता", "confidence": 0.88},
                    {"block_id": "b3", "text": "12345", "confidence": 0.99},
                ],
            }
        ],
    }
    doc_res = detector.detect_document(ocr_doc)

    assert isinstance(doc_res, DocumentLanguageResult)
    assert doc_res.document_id == "doc_multi_lang"
    assert doc_res.block_count == 3
    assert doc_res.detected_language == "en+hi"
    assert doc_res.is_multilingual is True
    assert set(doc_res.detected_scripts) == {"latin", "devanagari"}
    assert sum(doc_res.language_distribution.values()) == pytest.approx(1.0, abs=0.01)


def test_extensible_script_mapping():
    custom = LanguageDetector(
        config=LanguageDetectorConfig(min_alpha_chars=2)
    )
    custom.register_script_language("other", "ar")
    res = custom.detect_block("مرحبا بكم", block_id="ext_1")
    assert res.primary_language == "ar"


def test_script_detector_directly():
    sd = ScriptDetector()
    analysis = sd.analyze("Hello नमस्ते হ্যালো 123!")
    assert analysis.digit_chars == 3
    assert set(analysis.detected_scripts) == {"latin", "devanagari", "bengali"}
