from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from src.document_ai.domain.schemas import DomainClassificationResult
from src.document_ai.ocr.engine import RawDetection
from src.document_ai.ocr.schemas import OCRResult, TextBlock
from src.integration.contracts import (
    DomainClassification,
    OCRBlock,
    OCRDocument,
    OCRPage,
)


def _text_block_to_ocr_block(block: TextBlock) -> OCRBlock:
    """Convert a Member 1 TextBlock via its public ``to_ocr_block()`` method."""
    ocr_block = block.to_ocr_block()
    if block.language and block.language != "unknown":
        return ocr_block.model_copy(update={"language": block.language})
    return ocr_block


def _raw_block_to_ocr_block(raw_block: Any, idx: int) -> OCRBlock:
    """Normalize a block item (TextBlock, RawDetection, OCRBlock, or dict) to OCRBlock."""
    if isinstance(raw_block, OCRBlock):
        return raw_block
    if isinstance(raw_block, TextBlock):
        return _text_block_to_ocr_block(raw_block)
    if isinstance(raw_block, RawDetection):
        tb = TextBlock(
            block_id=f"blk_{idx}",
            text=raw_block.text,
            bbox=list(raw_block.bbox),
            confidence=raw_block.confidence,
            language=raw_block.language or "unknown",
        )
        return _text_block_to_ocr_block(tb)
    if isinstance(raw_block, dict):
        if "block_id" in raw_block:
            ocr_block = OCRBlock(**raw_block)
            return ocr_block
        tb = TextBlock(
            block_id=f"blk_{idx}",
            text=raw_block.get("text", ""),
            bbox=raw_block.get("bbox", [0, 0, 1, 1]),
            confidence=float(raw_block.get("confidence", 1.0)),
            language=raw_block.get("language", "unknown"),
        )
        return _text_block_to_ocr_block(tb)
    raise TypeError(f"Unsupported OCR block type: {type(raw_block).__name__}")


class OCRAdapter:
    """Adapts Member 1's OCR outputs to the Correction pipeline standard."""

    @staticmethod
    def parse_member1_ocr(
        raw_data: Union[
            OCRDocument,
            OCRResult,
            Sequence[OCRResult],
            Sequence[TextBlock],
            Sequence[RawDetection],
            Tuple[Sequence[RawDetection], Sequence[str]],
            Dict[str, Any],
        ],
        document_id: Optional[str] = None,
    ) -> OCRDocument:
        """
        Parse Member 1's OCR output into the pipeline ``OCRDocument`` contract.

        Supports:
        - ``OCRDocument`` (already normalized)
        - ``OCRResult`` or ``Sequence[OCRResult]`` (from ``OCRProcessor``)
        - ``Sequence[TextBlock]`` (converted via ``TextBlock.to_ocr_block()``)
        - ``Sequence[RawDetection]`` or ``(detections, used_langs)`` from ``EasyOCREngine.recognize()``
        - Raw dicts matching ``OCRDocument``, ``OCRResult``, or ``{"regions": [...]}``
        """
        if isinstance(raw_data, OCRDocument):
            return raw_data

        if isinstance(raw_data, OCRResult):
            return OCRDocument(
                document_id=document_id or raw_data.document_id,
                pages=[
                    OCRPage(
                        page_number=raw_data.page_number,
                        blocks=[_text_block_to_ocr_block(b) for b in raw_data.blocks],
                    )
                ],
            )

        # Tuple returned directly by EasyOCREngine.recognize(): (detections, used_langs)
        if (
            isinstance(raw_data, tuple)
            and len(raw_data) == 2
            and isinstance(raw_data[0], Sequence)
        ):
            raw_data = raw_data[0]

        if isinstance(raw_data, Sequence) and not isinstance(raw_data, (str, bytes)):
            items = list(raw_data)
            if not items:
                return OCRDocument(document_id=document_id or "empty_document", pages=[])
            if all(isinstance(item, OCRResult) for item in items):
                doc_id = document_id or items[0].document_id
                pages = [
                    OCRPage(
                        page_number=res.page_number,
                        blocks=[_text_block_to_ocr_block(b) for b in res.blocks],
                    )
                    for res in sorted(items, key=lambda r: r.page_number)
                ]
                return OCRDocument(document_id=doc_id, pages=pages)
            blocks = [_raw_block_to_ocr_block(item, idx) for idx, item in enumerate(items, start=1)]
            return OCRDocument(
                document_id=document_id or "doc_ocr",
                pages=[OCRPage(page_number=1, blocks=blocks)],
            )

        if isinstance(raw_data, dict):
            if "pages" in raw_data:
                pages: List[OCRPage] = []
                for page_idx, page in enumerate(raw_data.get("pages", []), start=1):
                    if isinstance(page, OCRPage):
                        pages.append(page)
                    elif isinstance(page, OCRResult):
                        pages.append(
                            OCRPage(
                                page_number=page.page_number,
                                blocks=[_text_block_to_ocr_block(b) for b in page.blocks],
                            )
                        )
                    else:
                        raw_blocks = page.get("blocks", [])
                        blocks = [
                            _raw_block_to_ocr_block(b, idx)
                            for idx, b in enumerate(raw_blocks, start=1)
                        ]
                        pages.append(
                            OCRPage(
                                page_number=page.get("page_number", page_idx),
                                blocks=blocks,
                            )
                        )
                return OCRDocument(
                    document_id=document_id or raw_data.get("document_id", "doc_ocr"),
                    pages=pages,
                )

            if "blocks" in raw_data:
                blocks = [
                    _raw_block_to_ocr_block(b, idx)
                    for idx, b in enumerate(raw_data.get("blocks", []), start=1)
                ]
                return OCRDocument(
                    document_id=document_id or raw_data.get("document_id", "doc_ocr"),
                    pages=[
                        OCRPage(
                            page_number=raw_data.get("page_number", 1),
                            blocks=blocks,
                        )
                    ],
                )

            if "regions" in raw_data:
                blocks = [
                    _raw_block_to_ocr_block(r, idx)
                    for idx, r in enumerate(raw_data.get("regions", []), start=1)
                ]
                return OCRDocument(
                    document_id=document_id or raw_data.get("document_id", "doc_ocr"),
                    pages=[OCRPage(page_number=1, blocks=blocks)],
                )

            return OCRDocument(**raw_data)

        raise TypeError(f"Unsupported OCR input type: {type(raw_data).__name__}")


class DomainAdapter:
    """Adapts Member 2's domain classification outputs to the Correction pipeline standard."""

    @staticmethod
    def parse_member2_domain(
        raw_data: Optional[Union[DomainClassificationResult, DomainClassification, Dict[str, Any]]],
    ) -> DomainClassification:
        """
        Parse Member 2's ``DomainClassificationResult`` or dict into ``DomainClassification``.
        """
        if raw_data is None:
            return DomainClassification(domain="general", confidence=1.0)

        if isinstance(raw_data, DomainClassification):
            if raw_data.confidence < 0.5:
                return DomainClassification(
                    domain="general",
                    confidence=raw_data.confidence,
                    alternatives=list(raw_data.alternatives),
                )
            return raw_data

        if isinstance(raw_data, DomainClassificationResult):
            confidence = float(raw_data.confidence)
            domain = raw_data.domain or "general"
            if confidence < 0.5 or domain == "unknown":
                domain = "general"
            return DomainClassification(
                domain=domain,
                confidence=confidence,
                alternatives=list(raw_data.alternatives),
            )

        if isinstance(raw_data, dict):
            if not raw_data or "domain" not in raw_data:
                return DomainClassification(domain="general", confidence=1.0)

            confidence = float(raw_data.get("confidence", 1.0))
            alternatives = list(raw_data.get("alternatives", []))
            domain = raw_data["domain"] or "general"

            if confidence < 0.5 or domain == "unknown":
                return DomainClassification(
                    domain="general",
                    confidence=confidence,
                    alternatives=alternatives,
                )

            return DomainClassification(
                domain=domain,
                confidence=confidence,
                alternatives=alternatives,
            )

        raise TypeError(f"Unsupported domain input type: {type(raw_data).__name__}")
