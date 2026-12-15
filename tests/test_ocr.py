"""Comprehensive unit and integration tests for the multilingual OCR module (``src/document_ai/ocr``).

Covers all 15 required test categories:
1. English document OCR
2. Hindi document OCR (Devanagari)
3. Bengali document OCR (Bengali script)
4. Code-mixed document OCR (dual-reader routing & merging)
5. Image path input (str & Path, UTF-8 safe)
6. NumPy array input (BGR, grayscale, RGBA, float)
7. Blank image handling
8. Invalid image path & unsupported extension handling
9. Corrupted / empty / Git LFS pointer image handling
10. Different image dimensions & resize bbox back-projection
11. Bounding-box coordinate validation & clamping
12. Confidence score validation & thresholding
13. Unicode text preservation (Devanagari & Bengali matras/conjuncts)
14. Multiple text blocks & reading-order sorting
15. OCR output schema validation & src/integration contract compatibility
Plus preprocessing, dataset/annotation auditing, and OCR evaluation metrics.
"""

import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from pydantic import ValidationError
import pytest

from src.correction.inference import CorrectionEngine
from src.document_ai.ocr import (
    ImageValidationError,
    OCRConfig,
    OCRDatasetLoader,
    OCRProcessor,
    OCRResult,
    PreprocessConfig,
    TextBlock,
    audit_annotations,
    clamp_bbox,
    classify_text_script,
    compute_cer,
    compute_wer,
    create_annotation_templates,
    discover_images,
    evaluate_bbox_validity,
    evaluate_ocr_dataset,
    evaluate_ocr_sample,
    export_audit_report,
    export_remaining_manifest,
    load_image,
    polygon_to_xyxy,
    preprocess_image,
    resolve_reader_groups,
    sort_reading_order,
    validate_bbox,
)
from src.document_ai.ocr.engine import EasyOCREngine
from src.integration.adapters.ocr_adapter import OCRAdapter
from src.integration.contracts import OCRDocument
from src.integration.pipeline import IntegrationPipeline


class FakeEasyOCRReader:
    """Deterministic fake EasyOCR reader returning preconfigured detections."""

    def __init__(self, detections):
        self._detections = detections
        self.calls = []

    def readtext(self, image, detail=1, paragraph=False):
        self.calls.append({"shape": image.shape, "detail": detail, "paragraph": paragraph})
        return list(self._detections)


def _make_text_like_image(width: int = 400, height: int = 200, color=(255, 255, 255)) -> np.ndarray:
    """Create a synthetic non-blank document image with dark text-like strokes."""
    img = np.full((height, width, 3), color, dtype=np.uint8)
    cv2.putText(img, "Sample Doc 123", (25, min(height - 20, 90)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 2)
    cv2.rectangle(img, (20, 110), (min(width - 20, 320), min(height - 15, 150)), (20, 20, 20), 2)
    return img


# ── 1–4. Multilingual OCR (English, Hindi, Bengali, Code-Mixed) ─────────


def test_english_document_ocr():
    img = _make_text_like_image(400, 200)
    reader = FakeEasyOCRReader([
        ([[20, 30], [220, 30], [220, 70], [20, 70]], "Deep Learning Notes", 0.96),
    ])
    engine = EasyOCREngine(OCRConfig(languages=["en"]), default_reader=reader)
    processor = OCRProcessor(config=OCRConfig(languages=["en"]), engine=engine)

    result = processor.process_image(img, document_id="en_doc")
    assert result.success is True
    assert len(result.blocks) == 1
    assert result.blocks[0].text == "Deep Learning Notes"
    assert result.blocks[0].language == "en"
    assert result.blocks[0].bbox == [20, 30, 220, 70]
    assert result.blocks[0].confidence == 0.96


def test_hindi_document_ocr():
    img = _make_text_like_image(500, 200)
    hindi_text = "कृषि विभाग आवेदन पत्र"
    reader = FakeEasyOCRReader([
        ([[15, 25], [350, 25], [350, 75], [15, 75]], hindi_text, 0.91),
    ])
    cfg = OCRConfig(languages=["hi"])
    engine = EasyOCREngine(cfg, default_reader=reader)
    processor = OCRProcessor(config=cfg, engine=engine)

    result = processor.process_image(img, document_id="hi_doc")
    assert result.success is True
    assert result.blocks[0].text == hindi_text
    assert result.blocks[0].language == "hi"
    assert result.full_text == hindi_text


def test_bengali_document_ocr():
    img = _make_text_like_image(500, 200)
    bengali_text = "বাংলাদেশ কৃষি ও শিক্ষা ফর্ম"
    reader = FakeEasyOCRReader([
        ([[10, 20], [380, 20], [380, 70], [10, 70]], bengali_text, 0.89),
    ])
    cfg = OCRConfig(languages=["bn"])
    engine = EasyOCREngine(cfg, default_reader=reader)
    processor = OCRProcessor(config=cfg, engine=engine)

    result = processor.process_image(img, document_id="bn_doc")
    assert result.success is True
    assert result.blocks[0].text == bengali_text
    assert result.blocks[0].language == "bn"


def test_code_mixed_ocr_and_dual_reader_routing():
    # Verify EasyOCR language routing splits hi+bn into compatible reader groups
    assert resolve_reader_groups(["en", "hi"]) == [["en", "hi"]]
    assert resolve_reader_groups(["en", "bn"]) == [["en", "bn"]]
    assert resolve_reader_groups(["en", "hi", "bn"]) == [["en", "hi"], ["en", "bn"]]
    assert resolve_reader_groups(["auto"]) == [["en", "hi"], ["en", "bn"]]

    img = _make_text_like_image(600, 250)
    hi_reader = FakeEasyOCRReader([
        ([[20, 20], [300, 20], [300, 60], [20, 60]], "Name: राहुल शर्मा", 0.93),
        ([[20, 100], [320, 100], [320, 140], [20, 140]], "garbled latin", 0.99),
    ])
    bn_reader = FakeEasyOCRReader([
        ([[20, 100], [320, 100], [320, 140], [20, 140]], "আবেদনকারীর নাম", 0.85),
    ])
    cfg = OCRConfig(languages=["en", "hi", "bn"], dedup_iou_threshold=0.5)
    engine = EasyOCREngine(
        cfg,
        readers={("en", "hi"): hi_reader, ("en", "bn"): bn_reader},
    )
    processor = OCRProcessor(config=cfg, engine=engine)

    result = processor.process_image(img, document_id="mixed_doc")
    assert result.success is True
    assert len(result.blocks) == 2
    assert result.blocks[0].text == "Name: राहुल शर्मा"
    assert result.blocks[0].language == "code-mixed"
    # Bengali script-aligned reader should win over non-Bengali reader on block 2
    assert result.blocks[1].text == "আবেদনকারীর নাম"
    assert result.blocks[1].language == "bn"


# ── 5–6. Input Handling (File Paths & NumPy Arrays) ─────────────────────


def test_image_path_input_str_and_path(tmp_path):
    img = _make_text_like_image(320, 160)
    img_path = tmp_path / "हिंदी_form_001.png"
    ok, encoded = cv2.imencode(".png", img)
    assert ok
    img_path.write_bytes(encoded.tobytes())

    reader = FakeEasyOCRReader([([[10, 10], [120, 10], [120, 40], [10, 40]], "Page 1", 0.95)])
    processor = OCRProcessor(engine=EasyOCREngine(default_reader=reader))

    res_path = processor.process_image(img_path)
    res_str = processor.process_image(str(img_path))
    assert res_path.success is True
    assert res_str.success is True
    assert res_path.image_width == 320
    assert res_path.image_height == 160
    assert res_path.blocks[0].text == "Page 1"


def test_numpy_array_inputs_various_dtypes_and_channels():
    # Grayscale 2D, RGBA uint8, and float32 [0, 1]
    gray = np.full((120, 240), 255, dtype=np.uint8)
    cv2.putText(gray, "ABC", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)

    rgba = np.full((120, 240, 4), 255, dtype=np.uint8)
    rgba[30:60, 30:100, :3] = 10

    flt = np.ones((120, 240, 3), dtype=np.float32)
    flt[20:60, 20:90] = 0.1

    reader = FakeEasyOCRReader([([[10, 10], [100, 10], [100, 50], [10, 50]], "OK", 0.9)])
    processor = OCRProcessor(engine=EasyOCREngine(default_reader=reader))

    for arr in (gray, rgba, flt):
        res = processor.process_image(arr)
        assert res.success is True
        assert res.image_width == 240
        assert res.image_height == 120
        assert res.blocks[0].text == "OK"


# ── 7–9. Blank, Invalid, and Corrupted Images ───────────────────────────


def test_blank_image_handled_gracefully():
    blank = np.full((300, 400, 3), 255, dtype=np.uint8)
    reader = FakeEasyOCRReader([])
    processor = OCRProcessor(engine=EasyOCREngine(default_reader=reader))

    res = processor.process_image(blank, document_id="blank_page")
    assert res.success is True
    assert res.blocks == []
    assert res.full_text == ""
    assert res.metadata.get("blank_image") is True
    assert len(reader.calls) == 0  # short-circuited before OCR


def test_invalid_image_path_and_unsupported_format(tmp_path):
    processor = OCRProcessor(engine=EasyOCREngine(default_reader=FakeEasyOCRReader([])))

    missing_res = processor.process_image(tmp_path / "does_not_exist.png")
    assert missing_res.success is False
    assert "not found" in missing_res.error.lower()

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not an image", encoding="utf-8")
    unsupported_res = processor.process_image(txt_file)
    assert unsupported_res.success is False
    assert "unsupported" in unsupported_res.error.lower()


def test_corrupted_and_lfs_pointer_and_empty_images(tmp_path):
    processor = OCRProcessor(engine=EasyOCREngine(default_reader=FakeEasyOCRReader([])))

    corrupted = tmp_path / "broken.png"
    corrupted.write_bytes(b"not-a-valid-png-header-bytes")
    res_corrupt = processor.process_image(corrupted)
    assert res_corrupt.success is False
    assert res_corrupt.error is not None

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    res_empty_file = processor.process_image(empty_file)
    assert res_empty_file.success is False

    lfs_pointer = tmp_path / "pointer.png"
    lfs_pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 1234\n",
        encoding="utf-8",
    )
    res_lfs = processor.process_image(lfs_pointer)
    assert res_lfs.success is False
    assert "git lfs" in res_lfs.error.lower()

    res_empty_arr = processor.process_image(np.array([], dtype=np.uint8))
    assert res_empty_arr.success is False

    # Batch processing must not crash when one image fails
    valid_img = _make_text_like_image(200, 100)
    batch_proc = OCRProcessor(
        engine=EasyOCREngine(default_reader=FakeEasyOCRReader([([[5, 5], [80, 5], [80, 30], [5, 30]], "Valid", 0.9)]))
    )
    batch = batch_proc.process_batch([corrupted, valid_img, tmp_path / "missing.png"])
    assert len(batch) == 3
    assert batch[0].success is False
    assert batch[1].success is True and batch[1].blocks[0].text == "Valid"
    assert batch[2].success is False


# ── 10–12. Dimensions, Bounding Boxes, Confidence ───────────────────────


def test_different_image_dimensions_and_resize_bbox_mapping():
    large_img = _make_text_like_image(1200, 800)
    # Resizing max_dimension=600 yields scale_x=0.5, scale_y=0.5 -> box [50, 100, 200, 140] maps back to [100, 200, 400, 280]
    reader = FakeEasyOCRReader([([[50, 100], [200, 100], [200, 140], [50, 140]], "Scaled", 0.88)])
    cfg = OCRConfig(preprocess=PreprocessConfig(max_dimension=600))
    processor = OCRProcessor(config=cfg, engine=EasyOCREngine(cfg, default_reader=reader))

    res = processor.process_image(large_img)
    assert res.success is True
    assert res.image_width == 1200
    assert res.image_height == 800
    assert res.blocks[0].bbox == [100, 200, 400, 280]


def test_bounding_box_validation_and_clamping():
    # Out-of-bounds polygon coordinates must be clamped inside image dimensions
    clamped = polygon_to_xyxy([[-15, -5], [520, -2], [520, 330], [-10, 330]], image_width=500, image_height=300)
    assert clamped == [0, 0, 500, 300]
    assert clamp_bbox([100, 80, 20, 10], image_width=500, image_height=300) == [20, 10, 100, 80]
    assert validate_bbox([10, 20, 100, 200], image_width=500, image_height=300) == [10, 20, 100, 200]

    with pytest.raises(ValueError):
        validate_bbox([100, 20, 50, 200])
    with pytest.raises(ValueError):
        validate_bbox([-1, 0, 10, 10])
    with pytest.raises(ValueError):
        validate_bbox([0, 0, 600, 100], image_width=500, image_height=300)


def test_confidence_validation_and_filtering():
    img = _make_text_like_image(400, 200)
    reader = FakeEasyOCRReader([
        ([[10, 10], [100, 10], [100, 40], [10, 40]], "LowConf", 0.25),
        ([[10, 60], [150, 60], [150, 90], [10, 90]], "HighConf", 0.92),
    ])
    cfg = OCRConfig(min_confidence=0.5)
    processor = OCRProcessor(config=cfg, engine=EasyOCREngine(cfg, default_reader=reader))

    res = processor.process_image(img)
    assert len(res.blocks) == 1
    assert res.blocks[0].text == "HighConf"
    assert 0.0 <= res.blocks[0].confidence <= 1.0

    with pytest.raises(ValidationError):
        TextBlock(block_id="b1", text="bad", bbox=[0, 0, 10, 10], confidence=1.5)
    with pytest.raises(ValidationError):
        TextBlock(block_id="b1", text="bad", bbox=[0, 0, 10, 10], confidence=-0.1)


# ── 13–15. Unicode Preservation, Reading Order, Integration Contracts ─────


def test_unicode_matras_and_conjuncts_preserved():
    samples = [
        "वह बाज़ार से किताबें और श्रृंखला लाया।",
        "স্বাধীনতা দিবস ও শিক্ষাব্যবস্থা",
        "Deep learning में backpropagation और বাংলা ফন্ট",
    ]
    img = _make_text_like_image(500, 300)
    reader = FakeEasyOCRReader([
        ([[10, 10], [450, 10], [450, 45], [10, 45]], samples[0], 0.90),
        ([[10, 60], [450, 60], [450, 95], [10, 95]], samples[1], 0.91),
        ([[10, 110], [450, 110], [450, 145], [10, 145]], samples[2], 0.89),
    ])
    processor = OCRProcessor(engine=EasyOCREngine(default_reader=reader))
    res = processor.process_image(img)

    assert [b.text for b in res.blocks] == samples
    assert compute_cer(samples[0], res.blocks[0].text) == 0.0
    assert compute_cer(samples[1], res.blocks[1].text) == 0.0
    assert classify_text_script(samples[2]) == "code-mixed"


def test_multiple_blocks_reading_order_and_multipage():
    img = _make_text_like_image(500, 300)
    # Deliberately out of order: line 2 first, right word before left word on line 1
    reader = FakeEasyOCRReader([
        ([[20, 120], [180, 120], [180, 150], [20, 150]], "Line2", 0.90),
        ([[200, 22], [350, 22], [350, 52], [200, 52]], "Right", 0.91),
        ([[20, 20], [150, 20], [150, 50], [20, 50]], "Left", 0.95),
    ])
    processor = OCRProcessor(engine=EasyOCREngine(default_reader=reader))
    res = processor.process_image(img, document_id="multi")

    assert [b.text for b in res.blocks] == ["Left", "Right", "Line2"]
    assert [b.block_id for b in res.blocks] == ["block_1", "block_2", "block_3"]
    assert [b.line_id for b in res.blocks] == [1, 1, 2]
    assert res.full_text == "Left Right\nLine2"

    doc = processor.process_document([img, img], document_id="doc_2p")
    assert isinstance(doc, OCRDocument)
    assert len(doc.pages) == 2
    assert doc.pages[0].page_number == 1
    assert doc.pages[1].page_number == 2


def test_integration_schema_and_pipeline_compatibility():
    img = _make_text_like_image(400, 200)
    reader = FakeEasyOCRReader([
        ([[10, 20], [250, 20], [250, 60], [10, 60]], "teh cat sat", 0.94),
    ])
    processor = OCRProcessor(engine=EasyOCREngine(default_reader=reader))
    ocr_result = processor.process_image(img, document_id="doc_int_1")

    # Validate OCRAdapter and IntegrationPipeline compatibility
    raw_dict = ocr_result.to_integration_dict()
    parsed = OCRAdapter.parse_member1_ocr(raw_dict)
    assert isinstance(parsed, OCRDocument)
    assert parsed.document_id == "doc_int_1"
    assert parsed.pages[0].blocks[0].bbox == [10, 20, 250, 60]

    engine = CorrectionEngine({"model_name": "mock"}, mock_mode=True)
    engine.load_model()
    pipeline = IntegrationPipeline(engine)
    corrected = pipeline.process_document(raw_dict, {"domain": "general", "confidence": 0.95})
    assert corrected.document_id == "doc_int_1"
    assert corrected.pages[0].blocks[0].original_text == "teh cat sat"
    assert "the cat sat" in corrected.pages[0].blocks[0].corrected_text


# ── Preprocessing, Dataset Audit & Evaluation Tests ───────────────────────


def test_modular_preprocessing_toggles():
    img = _make_text_like_image(300, 150)

    res_off = preprocess_image(img, PreprocessConfig(enabled=False))
    assert res_off.image.shape == (150, 300, 3)
    assert res_off.applied_steps == []

    cfg_full = PreprocessConfig(
        grayscale=True,
        denoise=True,
        denoise_method="bilateral",
        enhance_contrast=True,
        threshold_mode="otsu",
        deskew=True,
    )
    res_full = preprocess_image(img, cfg_full)
    assert res_full.image.ndim == 2
    assert "grayscale" in res_full.applied_steps
    assert "clahe_contrast" in res_full.applied_steps
    assert "threshold:otsu" in res_full.applied_steps


def test_dataset_loader_audit_and_evaluation(tmp_path):
    ds_dir = tmp_path / "Dataset"
    ann_dir = tmp_path / "Annotations"
    (ds_dir / "Hindi" / "PNG").mkdir(parents=True)
    (ds_dir / "Bengali" / "PNG").mkdir(parents=True)

    img = _make_text_like_image(300, 150)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    for name in ("Hindi1_001.png", "Hindi1_002.png", "Hindi1_003.png"):
        (ds_dir / "Hindi" / "PNG" / name).write_bytes(buf.tobytes())
    (ds_dir / "Bengali" / "PNG" / "Bengali1_001.png").write_bytes(buf.tobytes())

    ann_dir.mkdir(parents=True)
    # 1 completed JSON with bbox
    (ann_dir / "Hindi1_001.json").write_text(
        json.dumps({
            "language": "hi",
            "status": "completed",
            "verified": True,
            "text": "नमस्ते भारत",
            "blocks": [{"text": "नमस्ते भारत", "bbox": [10, 20, 200, 60]}],
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    # 1 incomplete JSON
    (ann_dir / "Hindi1_002.json").write_text(
        json.dumps({"language": "hi", "status": "pending", "text": ""}),
        encoding="utf-8",
    )
    # 1 malformed JSON
    (ann_dir / "Hindi1_003.json").write_text("{bad json", encoding="utf-8")
    # Bengali1_001.png left unannotated

    report = audit_annotations(ds_dir, ann_dir)
    assert report.total_images == 4
    assert report.completed_count == 1
    assert report.incomplete_count == 1
    assert report.malformed_count == 1
    assert report.unannotated_count == 1
    assert report.completion_rate == 25.0

    # Template generator creates template ONLY for unannotated image & preserves existing annotations
    created = create_annotation_templates(ds_dir, ann_dir, overwrite=False)
    assert len(created) == 1
    assert created[0].name == "Bengali1_001.json"
    assert "नमस्ते भारत" in (ann_dir / "Hindi1_001.json").read_text(encoding="utf-8")

    # Export audit JSON and remaining CSV
    json_out = export_audit_report(report, tmp_path / "out" / "audit.json")
    csv_out = export_remaining_manifest(report, tmp_path / "out" / "remaining.csv")
    assert json_out.exists()
    assert csv_out.exists()

    # Run evaluation on the 1 completed sample
    loader = OCRDatasetLoader(ds_dir, ann_dir)
    reader = FakeEasyOCRReader([([[10, 20], [200, 20], [200, 60], [10, 60]], "नमस्ते भारत", 0.95)])
    processor = OCRProcessor(engine=EasyOCREngine(default_reader=reader))
    eval_res = evaluate_ocr_dataset(processor, loader.load())

    assert eval_res["evaluated_samples"] == 1
    assert eval_res["skipped_samples"] == 3
    assert eval_res["summary"]["mean_cer"] == 0.0
    assert eval_res["summary"]["mean_wer"] == 0.0
    assert eval_res["summary"]["mean_gt_iou"] == 1.0
    assert "hi" in eval_res["by_language"]


def test_forms_dataset_discovery_if_present():
    forms_dir = Path("Forms_Dataset")
    if not forms_dir.exists():
        pytest.skip("Forms_Dataset directory not present")

    images = discover_images(forms_dir)
    assert len(images) == 396
    report = audit_annotations(forms_dir, annotations_dir=None)
    assert report.total_images == 396
    assert report.completed_count == 0
    assert report.unannotated_count == 396
    assert report.by_language["bn"]["total"] == 270
    assert report.by_language["hi"]["total"] == 126
