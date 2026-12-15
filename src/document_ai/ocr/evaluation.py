"""OCR evaluation metrics and dataset benchmarking (CER, WER, exact match, bbox validity).

Uses Unicode NFC normalization so Hindi matras, Bengali vowel signs, and
conjuncts are preserved faithfully during metric computation.
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence
import unicodedata

try:
    import Levenshtein

    _HAS_LEVENSHTEIN = True
except ImportError:
    _HAS_LEVENSHTEIN = False

from src.document_ai.ocr.bbox import compute_iou, validate_bbox
from src.document_ai.ocr.dataset import DatasetSample
from src.document_ai.ocr.processor import OCRProcessor
from src.document_ai.ocr.schemas import OCRResult, TextBlock


def normalize_multilingual_text(
    text: str,
    unicode_nfc: bool = True,
    collapse_whitespace: bool = True,
) -> str:
    """Normalize text gently without removing Devanagari/Bengali matras or diacritics."""
    out = text or ""
    if unicode_nfc:
        out = unicodedata.normalize("NFC", out)
    if collapse_whitespace:
        out = " ".join(out.split())
    else:
        out = out.strip()
    return out


def _edit_distance(seq1: Sequence[Any], seq2: Sequence[Any]) -> int:
    """Pure-Python Wagner-Fischer fallback when python-Levenshtein is unavailable."""
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


def _distance(seq1: Sequence[Any], seq2: Sequence[Any]) -> int:
    if _HAS_LEVENSHTEIN:
        return int(Levenshtein.distance(seq1, seq2))
    return _edit_distance(list(seq1), list(seq2))


def compute_cer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """Compute Character Error Rate: ``edit_distance(ref, hyp) / len(ref)``."""
    ref = normalize_multilingual_text(reference) if normalize else reference.strip()
    hyp = normalize_multilingual_text(hypothesis) if normalize else hypothesis.strip()
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(_distance(ref, hyp) / len(ref), 4)


def compute_wer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """Compute Word Error Rate: ``word_edit_distance(ref, hyp) / num_words(ref)``."""
    ref_words = (normalize_multilingual_text(reference) if normalize else reference).split()
    hyp_words = (normalize_multilingual_text(hypothesis) if normalize else hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return round(_distance(ref_words, hyp_words) / len(ref_words), 4)


def compute_exact_match(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """Compute 1.0 if normalized reference equals hypothesis, else 0.0."""
    ref = normalize_multilingual_text(reference) if normalize else reference.strip()
    hyp = normalize_multilingual_text(hypothesis) if normalize else hypothesis.strip()
    return 1.0 if ref == hyp else 0.0


def evaluate_bbox_validity(
    blocks: Sequence[TextBlock],
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
    gt_boxes: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Validate predicted bounding boxes and optionally compute mean best IoU vs. ground truth."""
    total = len(blocks)
    valid_count = 0
    in_bounds_count = 0
    invalid_details: List[str] = []

    for blk in blocks:
        try:
            validate_bbox(blk.bbox)
            valid_count += 1
        except ValueError as exc:
            invalid_details.append(f"{blk.block_id}: {exc}")
            continue

        if image_width and image_height:
            try:
                validate_bbox(blk.bbox, image_width=image_width, image_height=image_height)
                in_bounds_count += 1
            except ValueError as exc:
                invalid_details.append(f"{blk.block_id}: {exc}")
        else:
            in_bounds_count += 1

    mean_gt_iou: Optional[float] = None
    gt_iou_note: Optional[str] = None
    if gt_boxes:
        if blocks:
            best_ious = [
                max(compute_iou(blk.bbox, gt) for gt in gt_boxes)
                for blk in blocks
            ]
            mean_gt_iou = round(sum(best_ious) / len(best_ious), 4)
        else:
            mean_gt_iou = 0.0
    else:
        gt_iou_note = "Ground-truth bounding boxes not available for this sample."

    return {
        "total_blocks": total,
        "valid_bbox_count": valid_count,
        "in_bounds_bbox_count": in_bounds_count,
        "bbox_validity_rate": round(valid_count / total, 4) if total else 1.0,
        "bbox_in_bounds_rate": round(in_bounds_count / total, 4) if total else 1.0,
        "mean_gt_iou": mean_gt_iou,
        "gt_iou_note": gt_iou_note,
        "invalid_details": invalid_details,
    }


def evaluate_ocr_sample(
    prediction: OCRResult,
    reference_text: str,
    reference_boxes: Optional[Sequence[Sequence[int]]] = None,
    language: str = "unknown",
) -> Dict[str, Any]:
    """Evaluate a single ``OCRResult`` against reference ground-truth text and optional boxes."""
    cer = compute_cer(reference_text, prediction.full_text)
    wer = compute_wer(reference_text, prediction.full_text)
    exact_match = compute_exact_match(reference_text, prediction.full_text)
    char_accuracy = round(max(0.0, 1.0 - cer), 4)

    bbox_eval = evaluate_bbox_validity(
        blocks=prediction.blocks,
        image_width=prediction.image_width or None,
        image_height=prediction.image_height or None,
        gt_boxes=reference_boxes,
    )

    mean_conf = (
        round(sum(b.confidence for b in prediction.blocks) / len(prediction.blocks), 4)
        if prediction.blocks
        else 0.0
    )

    return {
        "document_id": prediction.document_id,
        "language": language,
        "success": prediction.success,
        "cer": cer,
        "wer": wer,
        "char_accuracy": char_accuracy,
        "exact_match": exact_match,
        "mean_confidence": mean_conf,
        "bbox_metrics": bbox_eval,
    }


def evaluate_ocr_dataset(
    processor: OCRProcessor,
    samples: Sequence[DatasetSample],
) -> Dict[str, Any]:
    """Run OCR and compute real evaluation metrics over completed annotated samples.

    Samples without completed ground truth are reported as skipped and never
    fabricated. If no completed samples exist, returns zero-sample summary with
    an explanatory note.
    """
    completed = [s for s in samples if s.annotation_status == "completed" and s.ground_truth_text]
    skipped = len(samples) - len(completed)

    if not completed:
        return {
            "evaluated_samples": 0,
            "skipped_samples": skipped,
            "summary": None,
            "by_language": {},
            "details": [],
            "note": (
                "No completed ground-truth annotations were available to compute CER/WER. "
                "Add verified annotations under a configured annotations directory to run evaluation."
            ),
        }

    details: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for sample in completed:
        lang = sample.language if sample.language != "unknown" else None
        lang_arg = [lang] if lang in ("en", "hi", "bn", "code-mixed") else None
        pred = processor.process_image(
            sample.image_path,
            document_id=sample.sample_id,
            languages=lang_arg,
        )
        gt_boxes = [b.bbox for b in sample.ground_truth_blocks if b.bbox is not None]
        metrics = evaluate_ocr_sample(
            prediction=pred,
            reference_text=sample.ground_truth_text or "",
            reference_boxes=gt_boxes or None,
            language=sample.language,
        )
        details.append(metrics)
        grouped[sample.language].append(metrics)

    def _aggregate(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(items)
        iou_vals = [
            it["bbox_metrics"]["mean_gt_iou"]
            for it in items
            if it["bbox_metrics"]["mean_gt_iou"] is not None
        ]
        return {
            "sample_count": n,
            "mean_cer": round(sum(it["cer"] for it in items) / n, 4),
            "mean_wer": round(sum(it["wer"] for it in items) / n, 4),
            "mean_char_accuracy": round(sum(it["char_accuracy"] for it in items) / n, 4),
            "exact_match_rate": round(sum(it["exact_match"] for it in items) / n, 4),
            "mean_confidence": round(sum(it["mean_confidence"] for it in items) / n, 4),
            "bbox_validity_rate": round(
                sum(it["bbox_metrics"]["bbox_validity_rate"] for it in items) / n, 4
            ),
            "mean_gt_iou": round(sum(iou_vals) / len(iou_vals), 4) if iou_vals else None,
        }

    return {
        "evaluated_samples": len(details),
        "skipped_samples": skipped,
        "summary": _aggregate(details),
        "by_language": {lang: _aggregate(items) for lang, items in sorted(grouped.items())},
        "details": details,
        "note": None,
    }
