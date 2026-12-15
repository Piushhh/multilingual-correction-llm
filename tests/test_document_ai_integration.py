"""
Integration tests verifying Member 2 modules (`src/document_ai/`) work
with `src/integration/`, `src/correction/`, `src/core_llm/`, and project data.
"""

import json
from pathlib import Path

from src.document_ai import (
    DocumentAnalyzer,
    DocumentMetadata,
    DomainClassifier,
    LanguageDetector,
    build_document_metadata,
)
from src.correction.inference import CorrectionEngine
from src.integration.adapters.ocr_adapter import DomainAdapter, OCRAdapter
from src.integration.contracts import OCRDocument
from src.integration.pipeline import IntegrationPipeline


def test_existing_ocr_schema_accepted():
    raw_ocr = {
        "document_id": "ocr_doc_01",
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {
                        "block_id": "b1",
                        "text": "TAX INVOICE",
                        "bbox": [10, 10, 200, 40],
                        "confidence": 0.94,
                    },
                    {
                        "block_id": "b2",
                        "text": "Invoice Number: INV-42 | Bill To: teh client",
                        "bbox": [10, 50, 400, 90],
                        "confidence": 0.86,
                    },
                    {
                        "block_id": "b3",
                        "text": "कुल राशि: ₹ 1500.00",
                        "bbox": [10, 100, 300, 140],
                        "confidence": 0.89,
                    },
                ],
            }
        ],
    }

    ocr_doc: OCRDocument = OCRAdapter.parse_member1_ocr(raw_ocr)
    analyzer = DocumentAnalyzer()
    metadata = analyzer.analyze(ocr_doc)

    assert isinstance(metadata, DocumentMetadata)
    assert metadata.document_id == "ocr_doc_01"
    assert metadata.document_category == "invoices"
    assert metadata.detected_language == "en+hi"
    assert metadata.is_multilingual is True
    assert metadata.ocr_context.page_count == 1
    assert metadata.ocr_context.block_count == 3
    assert metadata.ocr_context.avg_ocr_confidence is not None

    # Serialization round-trip
    dumped = metadata.model_dump()
    assert dumped["document_category"] == "invoices"
    assert "language_distribution" in dumped
    assert "script_distribution" in dumped


def test_integration_pipeline_consumes_member2_outputs():
    raw_ocr = {
        "document_id": "doc_pipe_m2",
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {
                        "block_id": "b1",
                        "text": "Application Form for teh scholarship",
                        "bbox": [0, 0, 100, 20],
                        "confidence": 0.91,
                    },
                    {
                        "block_id": "b2",
                        "text": "Signature of Applicant: ________",
                        "bbox": [0, 30, 100, 50],
                        "confidence": 0.88,
                    },
                ],
            }
        ],
    }

    analyzer = DocumentAnalyzer()
    metadata = analyzer.analyze(raw_ocr)

    # Pass Member 2 domain payload directly through DomainAdapter & IntegrationPipeline
    domain_payload = metadata.to_domain_payload()
    adapted_domain = DomainAdapter.parse_member2_domain(domain_payload)
    assert adapted_domain.domain == "forms"

    engine = CorrectionEngine({"model_name": "mock"}, mock_mode=True)
    engine.load_model()
    pipeline = IntegrationPipeline(engine)

    corrected_doc = pipeline.process_document(raw_ocr, domain_payload)
    assert corrected_doc.document_id == "doc_pipe_m2"
    assert corrected_doc.pages[0].blocks[0].domain == "forms"
    assert "the scholarship" in corrected_doc.pages[0].blocks[0].corrected_text


def test_correction_engine_consumes_metadata_request():
    analyzer = DocumentAnalyzer()
    metadata = analyzer.analyze("Dear Sir, Please find teh attached letter. Regards, A.")

    req = metadata.to_correction_request("Please find teh attached letter.")
    engine = CorrectionEngine({"model_name": "mock"}, mock_mode=True)
    engine.load_model()

    out = engine.correct(req)
    assert "the attached letter" in out["corrected_text"]
    assert out["metadata"]["domain"] == "letters"
    assert out["metadata"]["language"] == "en"


def test_core_llm_metadata_compatibility_and_missing_safe():
    analyzer = DocumentAnalyzer()

    # With full metadata
    meta = analyzer.analyze("वह बाजार जा रही है।")
    payload = analyzer.prepare_core_llm_input("वह बाजार जा रही है।", meta)
    assert payload["text"] == "वह बाजार जा रही है।"
    assert payload["context"]["primary_language"] == "hi"
    assert "ocr_context" in payload["context"]

    # With missing metadata (None)
    safe_payload = analyzer.prepare_core_llm_input("hello world", None)
    assert safe_payload["text"] == "hello world"
    assert safe_payload["context"]["domain"] == "unknown"
    assert safe_payload["context"]["primary_language"] == "unknown"

    # build_document_metadata with no arguments
    empty_meta = build_document_metadata()
    assert empty_meta.document_category == "unknown"
    assert empty_meta.primary_language == "unknown"


def test_starter_dataset_samples():
    starter_path = Path("data/raw/starter_dataset.jsonl")
    assert starter_path.exists()

    lang_detector = LanguageDetector()
    domain_classifier = DomainClassifier()

    samples = [
        json.loads(line)
        for line in starter_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(samples) >= 4

    for sample in samples:
        lang_res = lang_detector.detect_block(sample["incorrect_text"], block_id=sample["id"])
        dom_res = domain_classifier.classify(sample["incorrect_text"])
        assert lang_res.primary_language != "unknown"
        assert dom_res.domain in domain_classifier.SUPPORTED_CATEGORIES
