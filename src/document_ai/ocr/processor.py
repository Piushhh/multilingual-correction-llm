"""High-level OCRProcessor orchestrating validation, preprocessing, extraction, and structured output."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import uuid

from src.integration.contracts import OCRDocument
from src.document_ai.ocr.bbox import sort_reading_order
from src.document_ai.ocr.config import OCRConfig, PreprocessConfig
from src.document_ai.ocr.engine import EasyOCREngine
from src.document_ai.ocr.preprocess import ImageInput, ImageValidationError, preprocess_image
from src.document_ai.ocr.schemas import OCRResult, TextBlock, build_ocr_document


class OCRProcessor:
    """End-to-end multilingual OCR processor for English, Hindi, Bengali, and code-mixed pages."""

    def __init__(
        self,
        config: Optional[OCRConfig] = None,
        engine: Optional[EasyOCREngine] = None,
    ) -> None:
        self.config = config or OCRConfig()
        self.engine = engine or EasyOCREngine(config=self.config)

    def process_image(
        self,
        image_input: ImageInput,
        document_id: Optional[str] = None,
        page_number: int = 1,
        languages: Optional[Sequence[str]] = None,
        preprocess_config: Optional[PreprocessConfig] = None,
        min_confidence: Optional[float] = None,
    ) -> OCRResult:
        """Process a single image safely, returning a structured ``OCRResult``.

        Input validation or image decoding failures never crash the caller;
        instead, ``OCRResult(success=False, error=...)`` is returned.
        """
        source_path: Optional[str] = str(image_input) if isinstance(image_input, (str, Path)) else None
        doc_id = document_id or (
            Path(source_path).stem if source_path else f"doc_{uuid.uuid4().hex[:8]}"
        )
        pre_cfg = preprocess_config or self.config.preprocess

        try:
            prep = preprocess_image(image_input, config=pre_cfg)
        except (FileNotFoundError, ImageValidationError, TypeError, ValueError) as exc:
            return OCRResult(
                document_id=doc_id,
                page_number=page_number,
                source_path=source_path,
                languages_used=list(languages or self.config.languages),
                blocks=[],
                full_text="",
                success=False,
                error=str(exc),
                metadata={"error_type": type(exc).__name__},
            )

        if prep.quality_metrics.get("is_blank", False):
            return OCRResult(
                document_id=doc_id,
                page_number=page_number,
                source_path=source_path,
                image_width=prep.original_width,
                image_height=prep.original_height,
                languages_used=list(languages or self.config.languages),
                blocks=[],
                full_text="",
                success=True,
                error=None,
                metadata={
                    "blank_image": True,
                    "quality": prep.quality_metrics,
                    "applied_steps": prep.applied_steps,
                },
            )

        try:
            raw_detections, used_langs = self.engine.recognize(
                image=prep.image,
                orig_width=prep.original_width,
                orig_height=prep.original_height,
                scale_x=prep.scale_x,
                scale_y=prep.scale_y,
                languages=languages,
                min_confidence=min_confidence,
            )
        except Exception as exc:
            return OCRResult(
                document_id=doc_id,
                page_number=page_number,
                source_path=source_path,
                image_width=prep.original_width,
                image_height=prep.original_height,
                languages_used=list(languages or self.config.languages),
                blocks=[],
                full_text="",
                success=False,
                error=f"OCR engine failure: {exc}",
                metadata={"error_type": type(exc).__name__},
            )

        provisional_blocks = [
            TextBlock(
                block_id=f"block_{idx}",
                text=det.text,
                bbox=det.bbox,
                confidence=det.confidence,
                language=det.language,
            )
            for idx, det in enumerate(raw_detections, start=1)
        ]

        ordered_blocks = sort_reading_order(
            provisional_blocks,
            line_threshold=self.config.line_y_threshold,
            assign_line_ids=True,
        )
        for idx, blk in enumerate(ordered_blocks, start=1):
            blk.block_id = f"block_{idx}"

        return OCRResult(
            document_id=doc_id,
            page_number=page_number,
            source_path=source_path,
            image_width=prep.original_width,
            image_height=prep.original_height,
            languages_used=used_langs,
            blocks=ordered_blocks,
            success=True,
            error=None,
            metadata={
                "blank_image": False,
                "skew_angle": prep.skew_angle,
                "scale_x": prep.scale_x,
                "scale_y": prep.scale_y,
                "quality": prep.quality_metrics,
                "applied_steps": prep.applied_steps,
            },
        )

    def process_batch(
        self,
        image_inputs: Sequence[ImageInput],
        document_id: Optional[str] = None,
        languages: Optional[Sequence[str]] = None,
        preprocess_config: Optional[PreprocessConfig] = None,
        min_confidence: Optional[float] = None,
    ) -> List[OCRResult]:
        """Process multiple images/pages sequentially without halting on individual failures."""
        results: List[OCRResult] = []
        for idx, img_input in enumerate(image_inputs, start=1):
            res = self.process_image(
                image_input=img_input,
                document_id=document_id,
                page_number=idx,
                languages=languages,
                preprocess_config=preprocess_config,
                min_confidence=min_confidence,
            )
            results.append(res)
        return results

    def process_document(
        self,
        pages: Sequence[ImageInput],
        document_id: Optional[str] = None,
        languages: Optional[Sequence[str]] = None,
    ) -> OCRDocument:
        """Process a multi-page document directly into ``src.integration.contracts.OCRDocument``."""
        doc_id = document_id or f"doc_{uuid.uuid4().hex[:8]}"
        results = self.process_batch(
            image_inputs=pages,
            document_id=doc_id,
            languages=languages,
        )
        return build_ocr_document(results, document_id=doc_id)

    def extract_for_integration(
        self,
        image_input: ImageInput,
        document_id: Optional[str] = None,
        page_number: int = 1,
        languages: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Run OCR and return a dict ready for ``OCRAdapter.parse_member1_ocr``."""
        return self.process_image(
            image_input=image_input,
            document_id=document_id,
            page_number=page_number,
            languages=languages,
        ).to_integration_dict()
