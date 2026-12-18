from pathlib import Path
from typing import Any, Optional, Tuple, Union
from src.integration.contracts import OCRDocument, DomainClassification, CorrectedDocument, CorrectedPage, CorrectedBlock
from src.integration.adapters.ocr_adapter import OCRAdapter, DomainAdapter
from src.integration.rendering.render import render_corrected_image
from src.correction.inference import CorrectionEngine
from src.document_ai.language.language_detector import LanguageDetector


class IntegrationPipeline:
    """
    Coordinates the full end-to-end integration:
    OCR (Member 1) -> Language & Domain Classification (Member 2) -> Correction (Member 3) -> Image Rendering
    """
    def __init__(
        self,
        correction_engine: CorrectionEngine,
        language_detector: Optional[LanguageDetector] = None,
    ):
        self.engine = correction_engine
        self.language_detector = language_detector or LanguageDetector()

    def process_document(
        self,
        raw_ocr_data: Any,
        raw_domain_data: Any,
        image_path: Optional[Union[str, Path]] = None,
        output_image_path: Optional[Union[str, Path]] = None,
        page_number: int = 1,
    ) -> Union[CorrectedDocument, Tuple[CorrectedDocument, Path]]:
        """
        End-to-end processing pipeline for a single document.

        When ``image_path`` is provided, renders the corrected blocks onto a copy
        of the image and returns ``(CorrectedDocument, rendered_image_path)``.
        When ``image_path`` is omitted, returns ``CorrectedDocument``.
        """
        # 1. Adapt OCR
        ocr_doc = OCRAdapter.parse_member1_ocr(raw_ocr_data)

        # 2. Adapt Domain Classification
        domain_class = DomainAdapter.parse_member2_domain(raw_domain_data)

        corrected_pages = []
        for page in ocr_doc.pages:
            corrected_blocks = []

            for block in page.blocks:
                # 3. Per-block Language Detection
                lang_result = self.language_detector.detect_block(
                    block.text,
                    block_id=block.block_id,
                    ocr_confidence=block.confidence,
                )
                detected_language = lang_result.detected_language
                if detected_language == "unknown" and block.language != "unknown":
                    detected_language = block.language

                # 4. Correction Inference
                req = {
                    "text": block.text,
                    "language": detected_language,
                    "domain": domain_class.domain,
                }

                # We enforce inference safety
                result = self.engine.correct(req)

                corrected_block = CorrectedBlock(
                    block_id=block.block_id,
                    original_text=block.text,
                    corrected_text=result["corrected_text"],
                    changes=result["changes"],
                    bbox=block.bbox,
                    ocr_confidence=block.confidence,
                    language=result.get("metadata", {}).get("language", detected_language),
                    domain=domain_class.domain,
                    correction_metadata=result.get("metadata", {}),
                )
                corrected_blocks.append(corrected_block)

            corrected_pages.append(CorrectedPage(page_number=page.page_number, blocks=corrected_blocks))

        corrected_doc = CorrectedDocument(document_id=ocr_doc.document_id, pages=corrected_pages)

        if image_path is not None:
            src = Path(image_path)
            target_out = (
                Path(output_image_path)
                if output_image_path is not None
                else src.with_name(f"{src.stem}_corrected{src.suffix or '.png'}")
            )
            rendered_path = render_corrected_image(
                image_path=src,
                corrected_doc=corrected_doc,
                output_path=target_out,
                page_number=page_number,
            )
            return corrected_doc, rendered_path

        return corrected_doc
