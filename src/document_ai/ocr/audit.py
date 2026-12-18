"""Annotation audit & remaining-work tracking workflow for the OCR dataset.

Tracks total images, completed annotations, incomplete/malformed files,
and remaining unannotated images without modifying original images,
overwriting verified annotations, or inventing ground-truth text.
"""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.document_ai.ocr.dataset import DatasetSample, OCRDatasetLoader


@dataclass
class AnnotationAuditReport:
    """Structured record of OCR annotation progress and validation issues."""

    dataset_dir: str
    annotations_dir: Optional[str]
    total_images: int
    completed_count: int
    incomplete_count: int
    malformed_count: int
    unannotated_count: int
    completion_rate: float
    by_language: Dict[str, Dict[str, int]] = field(default_factory=dict)
    completed_ids: List[str] = field(default_factory=list)
    remaining_records: List[Dict[str, Any]] = field(default_factory=list)
    malformed_records: List[Dict[str, Any]] = field(default_factory=list)
    orphan_annotations: List[str] = field(default_factory=list)
    index_errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def audit_annotations(
    dataset_dir: Path | str,
    annotations_dir: Optional[Path | str] = None,
) -> AnnotationAuditReport:
    """Audit dataset images against available annotations."""
    loader = OCRDatasetLoader(dataset_dir=dataset_dir, annotations_dir=annotations_dir)
    samples: List[DatasetSample] = loader.load()

    counts = Counter(s.annotation_status for s in samples)
    by_lang: Dict[str, Dict[str, int]] = {}
    completed_ids: List[str] = []
    remaining_records: List[Dict[str, Any]] = []
    malformed_records: List[Dict[str, Any]] = []

    for sample in samples:
        lang_bucket = by_lang.setdefault(
            sample.language,
            {"total": 0, "completed": 0, "incomplete": 0, "malformed": 0, "unannotated": 0},
        )
        lang_bucket["total"] += 1
        lang_bucket[sample.annotation_status] += 1

        if sample.annotation_status == "completed":
            completed_ids.append(sample.sample_id)
        else:
            rec = {
                "sample_id": sample.sample_id,
                "image_path": str(sample.image_path),
                "language": sample.language,
                "status": sample.annotation_status,
                "annotation_path": str(sample.annotation_path) if sample.annotation_path else None,
                "errors": sample.validation_errors,
            }
            remaining_records.append(rec)
            if sample.annotation_status == "malformed":
                malformed_records.append(rec)

    total = len(samples)
    completed = counts.get("completed", 0)
    completion_rate = round((completed / total) * 100.0, 2) if total > 0 else 0.0

    return AnnotationAuditReport(
        dataset_dir=str(dataset_dir),
        annotations_dir=str(annotations_dir) if annotations_dir is not None else None,
        total_images=total,
        completed_count=completed,
        incomplete_count=counts.get("incomplete", 0),
        malformed_count=counts.get("malformed", 0),
        unannotated_count=counts.get("unannotated", 0),
        completion_rate=completion_rate,
        by_language=dict(sorted(by_lang.items())),
        completed_ids=completed_ids,
        remaining_records=remaining_records,
        malformed_records=malformed_records,
        orphan_annotations=[str(p) for p in loader.orphan_annotations],
        index_errors=list(loader.index_errors),
    )


def export_audit_report(report: AnnotationAuditReport, output_path: Path | str) -> Path:
    """Write the complete annotation audit report as UTF-8 JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def export_remaining_manifest(report: AnnotationAuditReport, output_path: Path | str) -> Path:
    """Export remaining (unannotated/incomplete/malformed) images to CSV for manual annotation."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "image_path", "language", "status", "annotation_path", "errors"],
        )
        writer.writeheader()
        for rec in report.remaining_records:
            writer.writerow(
                {
                    "sample_id": rec["sample_id"],
                    "image_path": rec["image_path"],
                    "language": rec["language"],
                    "status": rec["status"],
                    "annotation_path": rec["annotation_path"] or "",
                    "errors": "; ".join(rec["errors"]),
                }
            )
    return out


def create_annotation_templates(
    dataset_dir: Path | str,
    annotations_dir: Path | str,
    overwrite: bool = False,
) -> List[Path]:
    """Create blank pending JSON annotation templates ONLY for unannotated images.

    Never overwrites existing completed or in-progress annotations (unless
    explicitly overridden) and never invents ground-truth text.
    """
    loader = OCRDatasetLoader(dataset_dir=dataset_dir, annotations_dir=annotations_dir)
    samples = loader.load()
    ann_root = Path(annotations_dir)
    created: List[Path] = []

    for sample in samples:
        if sample.annotation_status != "unannotated":
            continue
        lang_subdir = ann_root / sample.language if sample.language != "unknown" else ann_root
        lang_subdir.mkdir(parents=True, exist_ok=True)
        target = lang_subdir / f"{sample.sample_id}.json"
        if target.exists() and not overwrite:
            continue

        template = {
            "sample_id": sample.sample_id,
            "image_path": sample.image_path.name,
            "language": sample.language,
            "status": "pending",
            "verified": False,
            "text": "",
            "blocks": [],
        }
        target.write_text(json.dumps(template, indent=2, ensure_ascii=False), encoding="utf-8")
        created.append(target)

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit OCR dataset images and annotations.")
    parser.add_argument("--dataset-dir", type=str, default="Forms_Dataset", help="Root image dataset directory.")
    parser.add_argument("--annotations-dir", type=str, default=None, help="Optional annotations directory.")
    parser.add_argument("--report-out", type=str, default=None, help="Optional JSON audit report output path.")
    parser.add_argument("--remaining-csv", type=str, default=None, help="Optional CSV output for remaining images.")
    parser.add_argument(
        "--init-templates",
        action="store_true",
        help="Create empty pending JSON templates for unannotated images inside --annotations-dir.",
    )
    args = parser.parse_args()

    report = audit_annotations(dataset_dir=args.dataset_dir, annotations_dir=args.annotations_dir)
    print(f"Dataset Directory   : {report.dataset_dir}")
    print(f"Annotations Dir     : {report.annotations_dir or '(none provided)'}")
    print(f"Total Images        : {report.total_images}")
    print(f"Completed           : {report.completed_count}")
    print(f"Incomplete          : {report.incomplete_count}")
    print(f"Malformed           : {report.malformed_count}")
    print(f"Unannotated         : {report.unannotated_count}")
    print(f"Completion Rate     : {report.completion_rate:.2f}%")
    if report.by_language:
        print("By Language         :")
        for lang, stats in report.by_language.items():
            print(f"  - {lang}: {stats}")

    if args.report_out:
        path = export_audit_report(report, args.report_out)
        print(f"Audit JSON saved    : {path}")
    if args.remaining_csv:
        path = export_remaining_manifest(report, args.remaining_csv)
        print(f"Remaining CSV saved : {path}")
    if args.init_templates:
        if not args.annotations_dir:
            raise SystemExit("--annotations-dir is required when using --init-templates")
        created = create_annotation_templates(args.dataset_dir, args.annotations_dir, overwrite=False)
        print(f"Templates created   : {len(created)}")


if __name__ == "__main__":
    main()
