"""EasyOCR engine wrapper with multilingual script routing for English, Hindi, Bengali, and code-mixed text."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.document_ai.ocr.bbox import compute_iou, polygon_to_xyxy, scale_bbox
from src.document_ai.ocr.config import OCRConfig, resolve_reader_groups


def classify_text_script(text: str) -> str:
    """Classify the dominant Unicode script in ``text`` without altering any characters.

    Returns one of ``'en'``, ``'hi'``, ``'bn'``, ``'code-mixed'``, or ``'unknown'``.
    """
    if not text:
        return "unknown"

    latin_count = 0
    devanagari_count = 0
    bengali_count = 0

    for ch in text:
        cp = ord(ch)
        if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
            latin_count += 1
        elif 0x0900 <= cp <= 0x097F:
            devanagari_count += 1
        elif 0x0980 <= cp <= 0x09FF:
            bengali_count += 1

    total = latin_count + devanagari_count + bengali_count
    if total == 0:
        return "unknown"

    active = [
        name
        for name, cnt in (("en", latin_count), ("hi", devanagari_count), ("bn", bengali_count))
        if cnt > 0 and (cnt / total) >= 0.10
    ]
    if len(active) > 1:
        return "code-mixed"
    if devanagari_count >= latin_count and devanagari_count >= bengali_count:
        return "hi"
    if bengali_count >= latin_count and bengali_count >= devanagari_count:
        return "bn"
    return "en"


@dataclass
class RawDetection:
    """Internal representation of a single EasyOCR detection before final ordering."""

    text: str
    bbox: List[int]
    confidence: float
    language: str
    reader_langs: Tuple[str, ...]


def _parse_easyocr_item(
    item: Any,
    orig_width: int,
    orig_height: int,
    scale_x: float,
    scale_y: float,
    reader_langs: Tuple[str, ...],
) -> Optional[RawDetection]:
    """Parse one EasyOCR ``readtext`` output item into a validated ``RawDetection``."""
    if not item or len(item) < 2:
        return None

    polygon = item[0]
    # Preserve all Unicode characters (matras, nukta, halant, conjuncts); only trim outer whitespace.
    text = str(item[1]).strip()
    if not text:
        return None

    raw_conf = float(item[2]) if len(item) > 2 else 1.0
    confidence = max(0.0, min(1.0, raw_conf))

    proc_w = max(1, int(round(orig_width * scale_x))) if orig_width > 0 else None
    proc_h = max(1, int(round(orig_height * scale_y))) if orig_height > 0 else None
    bbox = polygon_to_xyxy(polygon, image_width=proc_w, image_height=proc_h)

    if abs(scale_x - 1.0) > 1e-6 or abs(scale_y - 1.0) > 1e-6:
        bbox = scale_bbox(
            bbox,
            scale_x=scale_x,
            scale_y=scale_y,
            image_width=orig_width if orig_width > 0 else None,
            image_height=orig_height if orig_height > 0 else None,
        )

    return RawDetection(
        text=text,
        bbox=bbox,
        confidence=round(confidence, 4),
        language=classify_text_script(text),
        reader_langs=reader_langs,
    )


def _merge_multi_reader_detections(
    detections: Sequence[RawDetection],
    iou_threshold: float,
) -> List[RawDetection]:
    """Merge detections across multiple EasyOCR readers using script-alignment + confidence."""
    if not detections:
        return []

    def _priority(det: RawDetection) -> Tuple[int, float]:
        # Native Indic ('hi', 'bn') or code-mixed detections from a matching reader
        # take precedence over generic Latin/English guesses on the same region.
        if det.language in ("hi", "bn") and det.language in det.reader_langs:
            tier = 2
        elif det.language == "code-mixed":
            tier = 2
        elif det.language in det.reader_langs:
            tier = 1
        else:
            tier = 0
        return (tier, det.confidence)

    ordered = sorted(detections, key=_priority, reverse=True)
    kept: List[RawDetection] = []
    for det in ordered:
        if any(compute_iou(det.bbox, existing.bbox) >= iou_threshold for existing in kept):
            continue
        kept.append(det)
    return kept


class EasyOCREngine:
    """Lazy-loading multilingual EasyOCR wrapper handling script-group routing."""

    def __init__(
        self,
        config: Optional[OCRConfig] = None,
        readers: Optional[Dict[Tuple[str, ...], Any]] = None,
        default_reader: Optional[Any] = None,
    ) -> None:
        self.config = config or OCRConfig()
        self._readers: Dict[Tuple[str, ...], Any] = dict(readers or {})
        self._default_reader = default_reader

    def _get_reader(self, lang_group: Sequence[str]) -> Any:
        key = tuple(lang_group)
        if key in self._readers:
            return self._readers[key]
        if self._default_reader is not None:
            return self._default_reader

        import easyocr

        reader = easyocr.Reader(
            list(lang_group),
            gpu=self.config.gpu,
            model_storage_directory=self.config.model_storage_directory,
            download_enabled=self.config.download_enabled,
            verbose=self.config.verbose,
        )
        self._readers[key] = reader
        return reader

    def recognize(
        self,
        image: np.ndarray,
        orig_width: int,
        orig_height: int,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        languages: Optional[Sequence[str]] = None,
        min_confidence: Optional[float] = None,
    ) -> Tuple[List[RawDetection], List[str]]:
        """Run EasyOCR across the resolved reader group(s) and return merged detections."""
        groups = resolve_reader_groups(languages) if languages is not None else self.config.reader_groups()
        threshold = self.config.min_confidence if min_confidence is None else float(min_confidence)

        all_detections: List[RawDetection] = []
        used_langs: List[str] = []

        for group in groups:
            for code in group:
                if code not in used_langs:
                    used_langs.append(code)
            reader = self._get_reader(group)
            raw_items = reader.readtext(
                image,
                detail=1,
                paragraph=self.config.paragraph,
            )
            group_tuple = tuple(group)
            for item in raw_items or []:
                parsed = _parse_easyocr_item(
                    item=item,
                    orig_width=orig_width,
                    orig_height=orig_height,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    reader_langs=group_tuple,
                )
                if parsed is None:
                    continue
                if parsed.confidence < threshold:
                    continue
                all_detections.append(parsed)

        if len(groups) > 1 or self.config.dedup_iou_threshold < 1.0:
            merged = _merge_multi_reader_detections(
                all_detections,
                iou_threshold=self.config.dedup_iou_threshold,
            )
        else:
            merged = all_detections

        return merged, used_langs
