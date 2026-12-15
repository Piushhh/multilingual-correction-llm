"""Configurable OCR dataset discovery, annotation loading, and validation utilities.

Supports directory-based image discovery (e.g., ``Forms_Dataset/``) and
configurable annotation formats (per-image ``.json``, per-image ``.txt``,
consolidated ``.jsonl``, or manifest ``.csv``) without assuming fixed sizes,
hardcoded paths, or fabricating ground-truth text.
"""

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.document_ai.ocr.bbox import validate_bbox
from src.document_ai.ocr.config import SUPPORTED_IMAGE_EXTENSIONS


_LANG_DIR_ALIASES: Dict[str, str] = {
    "english": "en",
    "en": "en",
    "hindi": "hi",
    "hi": "hi",
    "bengali": "bn",
    "bangla": "bn",
    "bn": "bn",
    "code-mixed": "code-mixed",
    "code_mixed": "code-mixed",
}


def natural_sort_key(path: Path) -> List[Any]:
    """Sort filenames naturally (e.g., Hindi2_001.png before Hindi10_001.png)."""
    return [
        int(chunk) if chunk.isdigit() else chunk.lower()
        for chunk in re.split(r"(\d+)", path.name)
    ]


def infer_language_from_path(image_path: Path) -> str:
    """Infer language code ('en', 'hi', 'bn', 'code-mixed', or 'unknown') from path parts."""
    for part in reversed(image_path.parts[:-1]):
        norm = part.strip().lower()
        if norm in _LANG_DIR_ALIASES:
            return _LANG_DIR_ALIASES[norm]
    stem_lower = image_path.stem.lower()
    for prefix, code in (("bengali", "bn"), ("hindi", "hi"), ("english", "en"), ("code_mixed", "code-mixed"), ("real_cm", "code-mixed"), ("real_hi", "hi"), ("real_en", "en")):
        if prefix in stem_lower:
            return code
    return "unknown"


@dataclass
class AnnotationBlock:
    """Validated ground-truth block from an annotation file."""

    text: str
    bbox: Optional[List[int]] = None
    language: Optional[str] = None


@dataclass
class DatasetSample:
    """Represents a discovered image paired with its annotation status and optional ground truth."""

    sample_id: str
    image_path: Path
    language: str
    annotation_status: str  # 'completed' | 'incomplete' | 'malformed' | 'unannotated'
    annotation_path: Optional[Path] = None
    ground_truth_text: Optional[str] = None
    ground_truth_blocks: List[AnnotationBlock] = field(default_factory=list)
    verified: bool = False
    validation_errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def discover_images(
    dataset_dir: Path | str,
    extensions: Sequence[str] = SUPPORTED_IMAGE_EXTENSIONS,
) -> List[Path]:
    """Recursively discover image files under ``dataset_dir`` in deterministic natural order."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    images = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in ext_set
    ]
    images.sort(key=lambda p: (str(p.parent).lower(), natural_sort_key(p)))
    return images


def _extract_gt_text_and_blocks(
    payload: Dict[str, Any],
) -> Tuple[Optional[str], List[AnnotationBlock], List[str]]:
    """Parse text and block annotations from a JSON/JSONL record."""
    errors: List[str] = []

    raw_text: Optional[str] = None
    for key in ("text", "ground_truth", "gt_text", "full_text", "transcription"):
        if key in payload and payload[key] is not None:
            raw_text = str(payload[key])
            break

    raw_blocks = payload.get("blocks") or payload.get("regions") or payload.get("annotations") or []
    blocks: List[AnnotationBlock] = []
    if not isinstance(raw_blocks, list):
        errors.append("'blocks'/'regions' must be a list")
    else:
        for idx, item in enumerate(raw_blocks):
            if not isinstance(item, dict):
                errors.append(f"Block {idx} is not a JSON object")
                continue
            blk_text = str(item.get("text", "")).strip()
            blk_bbox = item.get("bbox")
            validated_bbox: Optional[List[int]] = None
            if blk_bbox is not None:
                try:
                    validated_bbox = validate_bbox(blk_bbox)
                except (ValueError, TypeError) as exc:
                    errors.append(f"Block {idx} invalid bbox {blk_bbox}: {exc}")
                    continue
            if not blk_text and validated_bbox is None:
                errors.append(f"Block {idx} is missing both 'text' and 'bbox'")
                continue
            blocks.append(
                AnnotationBlock(
                    text=blk_text,
                    bbox=validated_bbox,
                    language=item.get("language"),
                )
            )

    if raw_text is None and blocks:
        joined = "\n".join(b.text for b in blocks if b.text)
        raw_text = joined if joined else None

    return raw_text, blocks, errors


def _parse_json_annotation(
    ann_path: Path,
    sample_id: str,
    image_path: Path,
    default_language: str,
) -> DatasetSample:
    try:
        content = ann_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return DatasetSample(
            sample_id=sample_id,
            image_path=image_path,
            language=default_language,
            annotation_status="malformed",
            annotation_path=ann_path,
            validation_errors=[f"Failed to read UTF-8 annotation file: {exc}"],
        )

    if not content.strip():
        return DatasetSample(
            sample_id=sample_id,
            image_path=image_path,
            language=default_language,
            annotation_status="malformed",
            annotation_path=ann_path,
            validation_errors=["Annotation JSON file is empty"],
        )

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        return DatasetSample(
            sample_id=sample_id,
            image_path=image_path,
            language=default_language,
            annotation_status="malformed",
            annotation_path=ann_path,
            validation_errors=[f"Invalid JSON: {exc}"],
        )

    if not isinstance(payload, dict):
        return DatasetSample(
            sample_id=sample_id,
            image_path=image_path,
            language=default_language,
            annotation_status="malformed",
            annotation_path=ann_path,
            validation_errors=["Annotation JSON root must be an object"],
        )

    lang = str(payload.get("language") or default_language).strip() or default_language
    status_flag = str(payload.get("status", "")).strip().lower()
    verified = bool(payload.get("verified", False))
    gt_text, blocks, errors = _extract_gt_text_and_blocks(payload)

    if errors:
        return DatasetSample(
            sample_id=sample_id,
            image_path=image_path,
            language=lang,
            annotation_status="malformed",
            annotation_path=ann_path,
            ground_truth_text=gt_text,
            ground_truth_blocks=blocks,
            verified=verified,
            validation_errors=errors,
            metadata={"raw_status": status_flag},
        )

    has_text = bool(gt_text and gt_text.strip())
    has_block_text = any(b.text for b in blocks)
    if status_flag in ("pending", "incomplete", "in_progress", "todo") or (not has_text and not has_block_text):
        reason = (
            f"Annotation marked '{status_flag}'"
            if status_flag in ("pending", "incomplete", "in_progress", "todo")
            else "Annotation contains no ground-truth text"
        )
        return DatasetSample(
            sample_id=sample_id,
            image_path=image_path,
            language=lang,
            annotation_status="incomplete",
            annotation_path=ann_path,
            ground_truth_text=gt_text,
            ground_truth_blocks=blocks,
            verified=verified,
            validation_errors=[reason],
            metadata={"raw_status": status_flag},
        )

    return DatasetSample(
        sample_id=sample_id,
        image_path=image_path,
        language=lang,
        annotation_status="completed",
        annotation_path=ann_path,
        ground_truth_text=gt_text,
        ground_truth_blocks=blocks,
        verified=verified,
        validation_errors=[],
        metadata={"raw_status": status_flag or "completed"},
    )


def _parse_txt_annotation(
    ann_path: Path,
    sample_id: str,
    image_path: Path,
    default_language: str,
) -> DatasetSample:
    try:
        text = ann_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return DatasetSample(
            sample_id=sample_id,
            image_path=image_path,
            language=default_language,
            annotation_status="malformed",
            annotation_path=ann_path,
            validation_errors=[f"Failed to read UTF-8 text file: {exc}"],
        )

    if not text.strip():
        return DatasetSample(
            sample_id=sample_id,
            image_path=image_path,
            language=default_language,
            annotation_status="incomplete",
            annotation_path=ann_path,
            ground_truth_text="",
            validation_errors=["Ground-truth text file is empty"],
        )

    return DatasetSample(
        sample_id=sample_id,
        image_path=image_path,
        language=default_language,
        annotation_status="completed",
        annotation_path=ann_path,
        ground_truth_text=text.strip(),
        verified=True,
    )


def _index_file_annotations(annotations_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Dict[str, Any]], List[str]]:
    """Index per-image (.json/.txt) and consolidated (.jsonl/.csv) annotations under ``annotations_dir``."""
    per_stem: Dict[str, Path] = {}
    records_by_key: Dict[str, Dict[str, Any]] = {}
    index_errors: List[str] = []

    if not annotations_dir.exists():
        return per_stem, records_by_key, index_errors

    for file_path in sorted(annotations_dir.rglob("*")):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        if suffix in (".json", ".txt"):
            # Prefer .json over .txt if both exist for the same stem
            stem = file_path.stem
            if stem not in per_stem or suffix == ".json":
                per_stem[stem] = file_path
        elif suffix == ".jsonl":
            try:
                for line_no, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    key = str(obj.get("image_id") or obj.get("sample_id") or Path(str(obj.get("image_path") or obj.get("image") or "")).stem)
                    if key:
                        obj["_annotation_source"] = str(file_path)
                        records_by_key[key] = obj
                    else:
                        index_errors.append(f"{file_path}:{line_no}: missing image identifier")
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                index_errors.append(f"{file_path}: failed to parse JSONL: {exc}")
        elif suffix == ".csv":
            try:
                with file_path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    for row_no, row in enumerate(reader, start=1):
                        img_ref = row.get("image_path") or row.get("image") or row.get("image_id") or ""
                        key = Path(img_ref).stem if img_ref else ""
                        if not key:
                            index_errors.append(f"{file_path}:{row_no}: missing image_path/image_id")
                            continue
                        row_copy: Dict[str, Any] = dict(row)
                        row_copy["_annotation_source"] = str(file_path)
                        gt_path_str = row.get("ground_truth_path")
                        if gt_path_str and not row.get("text"):
                            gt_candidate = Path(gt_path_str)
                            if not gt_candidate.is_absolute():
                                # Resolve relative to repo/cwd or manifest parent
                                if (file_path.parent / gt_candidate).exists():
                                    gt_candidate = file_path.parent / gt_candidate
                            if gt_candidate.exists():
                                row_copy["text"] = gt_candidate.read_text(encoding="utf-8").strip()
                                row_copy["_gt_file"] = str(gt_candidate)
                        records_by_key[key] = row_copy
            except (OSError, UnicodeDecodeError, csv.Error) as exc:
                index_errors.append(f"{file_path}: failed to parse CSV: {exc}")

    return per_stem, records_by_key, index_errors


class OCRDatasetLoader:
    """Configurable loader pairing dataset images with optional OCR ground-truth annotations."""

    def __init__(
        self,
        dataset_dir: Path | str,
        annotations_dir: Optional[Path | str] = None,
        extensions: Sequence[str] = SUPPORTED_IMAGE_EXTENSIONS,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.annotations_dir = Path(annotations_dir) if annotations_dir is not None else None
        self.extensions = tuple(extensions)
        self.index_errors: List[str] = []
        self.orphan_annotations: List[Path] = []

    def load(self) -> List[DatasetSample]:
        """Discover all images and match/validate any annotations found in ``annotations_dir``."""
        image_paths = discover_images(self.dataset_dir, extensions=self.extensions)

        per_stem: Dict[str, Path] = {}
        records_by_key: Dict[str, Dict[str, Any]] = {}
        self.index_errors = []
        self.orphan_annotations = []

        if self.annotations_dir is not None and self.annotations_dir.exists():
            per_stem, records_by_key, self.index_errors = _index_file_annotations(self.annotations_dir)

        image_stems = {p.stem for p in image_paths}
        self.orphan_annotations = [
            path for stem, path in sorted(per_stem.items()) if stem not in image_stems
        ]

        samples: List[DatasetSample] = []
        for img_path in image_paths:
            sample_id = img_path.stem
            default_lang = infer_language_from_path(img_path)

            if sample_id in per_stem:
                ann_path = per_stem[sample_id]
                if ann_path.suffix.lower() == ".json":
                    sample = _parse_json_annotation(ann_path, sample_id, img_path, default_lang)
                else:
                    sample = _parse_txt_annotation(ann_path, sample_id, img_path, default_lang)
                samples.append(sample)
            elif sample_id in records_by_key:
                rec = records_by_key[sample_id]
                lang = str(rec.get("language") or default_lang).strip() or default_lang
                gt_text, blocks, errors = _extract_gt_text_and_blocks(rec)
                raw_ann_src = rec.get("_gt_file") or rec.get("_annotation_source")
                ann_src = Path(raw_ann_src) if raw_ann_src else None
                if errors:
                    status = "malformed"
                elif not (gt_text and gt_text.strip()) and not any(b.text for b in blocks):
                    status = "incomplete"
                    errors = ["Annotation record contains no ground-truth text"]
                else:
                    status = "completed"
                samples.append(
                    DatasetSample(
                        sample_id=sample_id,
                        image_path=img_path,
                        language=lang,
                        annotation_status=status,
                        annotation_path=ann_src,
                        ground_truth_text=gt_text,
                        ground_truth_blocks=blocks,
                        verified=bool(rec.get("verified", status == "completed")),
                        validation_errors=errors,
                    )
                )
            else:
                samples.append(
                    DatasetSample(
                        sample_id=sample_id,
                        image_path=img_path,
                        language=default_lang,
                        annotation_status="unannotated",
                    )
                )

        return samples

    def load_completed(self) -> List[DatasetSample]:
        """Return only samples with valid, completed ground-truth annotations."""
        return [s for s in self.load() if s.annotation_status == "completed"]

    def load_remaining(self) -> List[DatasetSample]:
        """Return samples that are unannotated, incomplete, or malformed."""
        return [s for s in self.load() if s.annotation_status != "completed"]
