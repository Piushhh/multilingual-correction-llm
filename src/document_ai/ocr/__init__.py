"""Multilingual OCR package for Document AI (English, Hindi, Bengali, and code-mixed)."""

from typing import Any

from src.document_ai.ocr.bbox import (
    clamp_bbox,
    compute_iou,
    deduplicate_blocks,
    group_blocks_into_lines,
    polygon_to_xyxy,
    scale_bbox,
    sort_reading_order,
    validate_bbox,
)
from src.document_ai.ocr.config import (
    OCRConfig,
    PreprocessConfig,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_LANGUAGES,
    resolve_reader_groups,
)
from src.document_ai.ocr.dataset import (
    AnnotationBlock,
    DatasetSample,
    OCRDatasetLoader,
    discover_images,
    infer_language_from_path,
)
from src.document_ai.ocr.engine import EasyOCREngine, classify_text_script
from src.document_ai.ocr.evaluation import (
    compute_cer,
    compute_exact_match,
    compute_wer,
    evaluate_bbox_validity,
    evaluate_ocr_dataset,
    evaluate_ocr_sample,
    normalize_multilingual_text,
)
from src.document_ai.ocr.preprocess import (
    ImageValidationError,
    PreprocessResult,
    apply_threshold,
    assess_image_quality,
    denoise_image,
    deskew_image,
    enhance_contrast,
    estimate_skew_angle,
    load_image,
    preprocess_image,
    resize_image,
    to_grayscale,
)
from src.document_ai.ocr.processor import OCRProcessor
from src.document_ai.ocr.schemas import OCRResult, TextBlock, build_ocr_document

_AUDIT_EXPORTS = {
    "AnnotationAuditReport",
    "audit_annotations",
    "create_annotation_templates",
    "export_audit_report",
    "export_remaining_manifest",
}


def __getattr__(name: str) -> Any:
    if name in _AUDIT_EXPORTS:
        from src.document_ai.ocr import audit as _audit

        return getattr(_audit, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AnnotationAuditReport",
    "AnnotationBlock",
    "DatasetSample",
    "EasyOCREngine",
    "ImageValidationError",
    "OCRConfig",
    "OCRDatasetLoader",
    "OCRProcessor",
    "OCRResult",
    "PreprocessConfig",
    "PreprocessResult",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "SUPPORTED_LANGUAGES",
    "TextBlock",
    "apply_threshold",
    "assess_image_quality",
    "audit_annotations",
    "build_ocr_document",
    "clamp_bbox",
    "classify_text_script",
    "compute_cer",
    "compute_exact_match",
    "compute_iou",
    "compute_wer",
    "create_annotation_templates",
    "deduplicate_blocks",
    "denoise_image",
    "deskew_image",
    "discover_images",
    "enhance_contrast",
    "estimate_skew_angle",
    "evaluate_bbox_validity",
    "evaluate_ocr_dataset",
    "evaluate_ocr_sample",
    "export_audit_report",
    "export_remaining_manifest",
    "group_blocks_into_lines",
    "infer_language_from_path",
    "load_image",
    "normalize_multilingual_text",
    "polygon_to_xyxy",
    "preprocess_image",
    "resize_image",
    "resolve_reader_groups",
    "scale_bbox",
    "sort_reading_order",
    "to_grayscale",
    "validate_bbox",
]
