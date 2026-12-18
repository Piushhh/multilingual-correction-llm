"""
Integration tests for the end-to-end correction pipeline.

Uses explicit MockAdapter — no real models or Member 1/2 code required.
Tests cover:
    - Full pipeline: OCR → domain → correction → change detection → output
    - Field preservation: document_id, page, block, bbox, confidence, language,
      domain, original text, corrected text, correction metadata
    - Multi-page and multi-block documents
    - Domain fallback on low confidence
    - Model adapter interface compliance
"""

import pytest
from src.integration.pipeline import IntegrationPipeline
from src.integration.adapters.ocr_adapter import OCRAdapter, DomainAdapter
from src.integration.contracts import (
    CorrectedBlock,
    CorrectedDocument,
    CorrectedPage,
    DomainClassification,
    OCRBlock,
    OCRDocument,
    OCRPage,
)
from src.correction.inference import CorrectionEngine
from src.correction.model_adapter import MockAdapter, ModelAdapter
from src.document_ai.domain.classifier import DomainClassifier
from src.document_ai.domain.schemas import DomainClassificationResult
from src.document_ai.ocr.engine import RawDetection
from src.document_ai.ocr.schemas import OCRResult, TextBlock


@pytest.fixture
def mock_engine():
    """CorrectionEngine with explicit MockAdapter — no model loading."""
    engine = CorrectionEngine({"model_name": "mock"}, mock_mode=True)
    engine.load_model()
    return engine


# ── Full pipeline tests ──────────────────────────────────────────────


def test_pipeline_single_block(mock_engine):
    """End-to-end: single block with 'teh' typo gets corrected."""
    pipeline = IntegrationPipeline(mock_engine)

    raw_ocr = {
        "document_id": "doc_123",
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {"block_id": "b1", "text": "teh cat", "bbox": [0, 0, 10, 10], "confidence": 0.9}
                ],
            }
        ],
    }
    raw_domain = {"domain": "general", "confidence": 0.95}

    result = pipeline.process_document(raw_ocr, raw_domain)

    assert result.document_id == "doc_123"
    assert len(result.pages) == 1
    assert len(result.pages[0].blocks) == 1

    block = result.pages[0].blocks[0]
    assert block.block_id == "b1"
    assert block.original_text == "teh cat"
    assert "the cat" in block.corrected_text
    assert block.domain == "general"


def test_pipeline_preserves_all_fields(mock_engine):
    """Verify every required field is preserved through the pipeline."""
    pipeline = IntegrationPipeline(mock_engine)

    raw_ocr = {
        "document_id": "doc_field_test",
        "pages": [
            {
                "page_number": 3,
                "blocks": [
                    {
                        "block_id": "blk_42",
                        "text": "teh quick brown fox",
                        "bbox": [10, 20, 300, 50],
                        "confidence": 0.87,
                    }
                ],
            }
        ],
    }
    raw_domain = {"domain": "deep_learning", "confidence": 0.92}

    result = pipeline.process_document(raw_ocr, raw_domain)

    assert result.document_id == "doc_field_test"

    page = result.pages[0]
    assert page.page_number == 3

    block = page.blocks[0]
    assert block.block_id == "blk_42"
    assert block.bbox == [10, 20, 300, 50]
    assert block.ocr_confidence == 0.87
    assert block.language != ""  # must have a language value
    assert block.domain == "deep_learning"
    assert block.original_text == "teh quick brown fox"
    assert "the quick brown fox" in block.corrected_text
    assert isinstance(block.correction_metadata, dict)
    assert isinstance(block.changes, list)


def test_pipeline_multipage(mock_engine):
    """Pipeline handles multi-page, multi-block documents."""
    pipeline = IntegrationPipeline(mock_engine)

    raw_ocr = {
        "document_id": "doc_multi",
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {"block_id": "p1b1", "text": "teh first block", "bbox": [0, 0, 10, 10], "confidence": 0.95},
                    {"block_id": "p1b2", "text": "second block ok", "bbox": [0, 10, 10, 20], "confidence": 0.88},
                ],
            },
            {
                "page_number": 2,
                "blocks": [
                    {"block_id": "p2b1", "text": "teh third block", "bbox": [0, 0, 10, 10], "confidence": 0.70},
                ],
            },
        ],
    }
    raw_domain = {"domain": "medical", "confidence": 0.85}

    result = pipeline.process_document(raw_ocr, raw_domain)

    assert len(result.pages) == 2
    assert len(result.pages[0].blocks) == 2
    assert len(result.pages[1].blocks) == 1
    assert result.pages[0].blocks[0].block_id == "p1b1"
    assert result.pages[1].blocks[0].block_id == "p2b1"
    assert result.pages[1].blocks[0].domain == "medical"


# ── Adapter tests ────────────────────────────────────────────────────


def test_domain_adapter_fallback_on_low_confidence():
    """Domain adapter falls back to 'general' when confidence < 0.5."""
    result = DomainAdapter.parse_member2_domain({"domain": "legal", "confidence": 0.3})
    assert result.domain == "general"
    assert result.confidence == 0.3


def test_domain_adapter_missing_domain():
    """Domain adapter defaults to 'general' when domain key is missing."""
    result = DomainAdapter.parse_member2_domain({})
    assert result.domain == "general"


def test_domain_adapter_valid():
    """Domain adapter passes through valid classifications."""
    result = DomainAdapter.parse_member2_domain({"domain": "scientific", "confidence": 0.9})
    assert result.domain == "scientific"
    assert result.confidence == 0.9


def test_ocr_adapter_parses_valid_document():
    """OCR adapter converts raw dict to OCRDocument."""
    raw = {
        "document_id": "test_doc",
        "pages": [
            {"page_number": 1, "blocks": [{"block_id": "b1", "text": "hello", "bbox": [0, 0, 5, 5], "confidence": 0.99}]}
        ],
    }
    result = OCRAdapter.parse_member1_ocr(raw)
    assert isinstance(result, OCRDocument)
    assert result.document_id == "test_doc"
    assert result.pages[0].blocks[0].text == "hello"


# ── Model adapter interface tests ────────────────────────────────────


def test_mock_adapter_contract():
    """MockAdapter satisfies the ModelAdapter interface."""
    adapter = MockAdapter()
    assert isinstance(adapter, ModelAdapter)
    assert adapter.is_loaded() is True
    assert adapter.is_baseline is True
    assert isinstance(adapter.model_id, str)
    output = adapter.generate("test prompt")
    assert isinstance(output, str)
    assert len(output) > 0


def test_engine_with_explicit_adapter():
    """CorrectionEngine accepts an explicit adapter parameter."""
    adapter = MockAdapter()
    engine = CorrectionEngine({"model_name": "test"}, adapter=adapter)
    assert engine.adapter is adapter
    assert engine.mock_mode is True
    assert engine.is_baseline is True


# ── Real Member 1 / Member 2 adapter & language wiring tests ─────────


def test_ocr_adapter_accepts_member1_ocr_result():
    """OCRAdapter converts real Member 1 OCRResult using TextBlock.to_ocr_block()."""
    ocr_result = OCRResult(
        document_id="real_ocr_1",
        page_number=2,
        blocks=[
            TextBlock(
                block_id="tb_1",
                text="Application Form",
                bbox=[10, 20, 200, 60],
                confidence=0.93,
                language="en",
            ),
            TextBlock(
                block_id="tb_2",
                text="आवेदक का नाम",
                bbox=[10, 70, 250, 110],
                confidence=0.88,
                language="hi",
            ),
        ],
    )

    doc = OCRAdapter.parse_member1_ocr(ocr_result)
    assert isinstance(doc, OCRDocument)
    assert doc.document_id == "real_ocr_1"
    assert len(doc.pages) == 1
    assert doc.pages[0].page_number == 2
    assert doc.pages[0].blocks[0].block_id == "tb_1"
    assert doc.pages[0].blocks[0].language == "en"
    assert doc.pages[0].blocks[1].language == "hi"
    assert doc.pages[0].blocks[1].bbox == [10, 70, 250, 110]


def test_ocr_adapter_accepts_easyocr_raw_detections():
    """OCRAdapter converts EasyOCREngine.recognize() (detections, used_langs) output."""
    detections = [
        RawDetection(
            text="teh invoice",
            bbox=[5, 5, 120, 35],
            confidence=0.91,
            language="en",
            reader_langs=("en",),
        ),
        RawDetection(
            text="कुल राशि",
            bbox=[5, 45, 140, 80],
            confidence=0.85,
            language="hi",
            reader_langs=("hi", "en"),
        ),
    ]
    doc = OCRAdapter.parse_member1_ocr((detections, ["en", "hi"]), document_id="raw_det_doc")
    assert doc.document_id == "raw_det_doc"
    assert len(doc.pages[0].blocks) == 2
    assert doc.pages[0].blocks[0].text == "teh invoice"
    assert doc.pages[0].blocks[0].language == "en"
    assert doc.pages[0].blocks[1].language == "hi"


def test_ocr_adapter_accepts_multipage_ocr_results():
    """OCRAdapter converts Sequence[OCRResult] sorted by page_number."""
    p2 = OCRResult(
        document_id="multi_m1",
        page_number=2,
        blocks=[TextBlock(block_id="b2", text="page two", bbox=[0, 0, 10, 10], confidence=0.8)],
    )
    p1 = OCRResult(
        document_id="multi_m1",
        page_number=1,
        blocks=[TextBlock(block_id="b1", text="page one", bbox=[0, 0, 10, 10], confidence=0.9)],
    )
    doc = OCRAdapter.parse_member1_ocr([p2, p1])
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert doc.pages[0].blocks[0].block_id == "b1"


def test_domain_adapter_accepts_member2_result():
    """DomainAdapter maps real DomainClassificationResult (and classifier output)."""
    classifier = DomainClassifier()
    real_res = classifier.classify("TAX INVOICE\nInvoice No: 101\nTotal: ₹ 500.00")
    assert isinstance(real_res, DomainClassificationResult)

    adapted = DomainAdapter.parse_member2_domain(real_res)
    assert isinstance(adapted, DomainClassification)
    assert adapted.domain == real_res.domain
    assert adapted.confidence == real_res.confidence
    assert adapted.alternatives == real_res.alternatives


def test_domain_adapter_low_confidence_and_unknown_result():
    """DomainAdapter falls back to 'general' for low confidence or 'unknown' domain."""
    low_res = DomainClassificationResult(domain="invoices", confidence=0.35, alternatives=[{"forms": 0.2}])
    adapted_low = DomainAdapter.parse_member2_domain(low_res)
    assert adapted_low.domain == "general"
    assert adapted_low.confidence == 0.35
    assert adapted_low.alternatives == [{"forms": 0.2}]

    unk_res = DomainClassificationResult(domain="unknown", confidence=0.9)
    adapted_unk = DomainAdapter.parse_member2_domain(unk_res)
    assert adapted_unk.domain == "general"


def test_pipeline_wires_language_detector_per_block(mock_engine):
    """IntegrationPipeline detects per-block language instead of hardcoding 'unknown'."""
    pipeline = IntegrationPipeline(mock_engine)
    ocr_result = OCRResult(
        document_id="lang_pipe_doc",
        page_number=1,
        blocks=[
            TextBlock(block_id="b_en", text="teh quick brown fox", bbox=[0, 0, 100, 20], confidence=0.95),
            TextBlock(block_id="b_hi", text="आवेदक का नाम लिखें", bbox=[0, 30, 100, 50], confidence=0.90),
            TextBlock(block_id="b_mix", text="Application फॉर्म जमा करें", bbox=[0, 60, 100, 80], confidence=0.88),
        ],
    )
    domain_res = DomainClassificationResult(domain="forms", confidence=0.91)

    corrected = pipeline.process_document(ocr_result, domain_res)
    blocks = corrected.pages[0].blocks
    assert blocks[0].language == "en"
    assert "the quick brown fox" in blocks[0].corrected_text
    assert blocks[1].language == "hi"
    assert blocks[2].language == "en+hi"
    assert blocks[0].domain == "forms"


def test_pipeline_with_image_renders_corrected_output(mock_engine, tmp_path):
    """process_document(image_path=...) returns (CorrectedDocument, rendered_path) and updates changed bbox."""
    from pathlib import Path
    import numpy as np
    from PIL import Image, ImageDraw

    src_img = tmp_path / "sample_form.png"
    img = Image.new("RGB", (420, 180), color=(248, 245, 235))
    draw = ImageDraw.Draw(img)
    draw.text((20, 25), "teh applicant name", fill=(20, 20, 20))
    draw.text((20, 105), "status ok", fill=(20, 20, 20))
    img.save(src_img)

    out_img = tmp_path / "rendered_form.png"
    ocr_result = OCRResult(
        document_id="img_pipe_doc",
        page_number=1,
        blocks=[
            TextBlock(block_id="b1", text="teh applicant name", bbox=[15, 18, 260, 60], confidence=0.92),
            TextBlock(block_id="b2", text="status ok", bbox=[15, 98, 200, 140], confidence=0.96),
        ],
    )
    domain_res = DomainClassificationResult(domain="forms", confidence=0.90)

    pipeline = IntegrationPipeline(mock_engine)
    corrected_doc, rendered_path = pipeline.process_document(
        ocr_result,
        domain_res,
        image_path=src_img,
        output_image_path=out_img,
    )

    assert isinstance(corrected_doc, CorrectedDocument)
    assert isinstance(rendered_path, Path)
    assert rendered_path == out_img
    assert rendered_path.exists()
    assert "the applicant name" in corrected_doc.pages[0].blocks[0].corrected_text

    before = np.array(Image.open(src_img).convert("RGB"))
    after = np.array(Image.open(rendered_path).convert("RGB"))
    assert not np.array_equal(before[18:60, 15:260], after[18:60, 15:260])
    assert np.array_equal(before[98:140, 15:200], after[98:140, 15:200])
