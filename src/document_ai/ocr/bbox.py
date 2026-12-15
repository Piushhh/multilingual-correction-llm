"""Bounding box conversion, boundary clamping, validation, IoU, and reading-order sorting.

Standard coordinate format across the pipeline is ``[x1, y1, x2, y2]``:
- ``(x1, y1)``: top-left corner (integer pixel coordinate, >= 0)
- ``(x2, y2)``: bottom-right corner (integer pixel coordinate, >= x1, y1)
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def clamp_bbox(
    bbox: Sequence[Union[int, float]],
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> List[int]:
    """Clamp ``[x1, y1, x2, y2]`` coordinates to non-negative integers within image bounds."""
    if len(bbox) != 4:
        raise ValueError(f"Expected 4 bounding box elements [x1, y1, x2, y2], got {len(bbox)}")

    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = max(x1, x2)
    y2 = max(y1, y2)

    if image_width is not None and image_width > 0:
        x1 = min(x1, image_width)
        x2 = min(max(x1, x2), image_width)
    if image_height is not None and image_height > 0:
        y1 = min(y1, image_height)
        y2 = min(max(y1, y2), image_height)

    return [x1, y1, x2, y2]


def polygon_to_xyxy(
    polygon: Sequence[Sequence[Union[int, float]]],
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> List[int]:
    """Convert a polygon (e.g., 4-point EasyOCR quadrilateral) to ``[x1, y1, x2, y2]``."""
    if not polygon:
        raise ValueError("Polygon sequence cannot be empty")

    xs = [float(pt[0]) for pt in polygon]
    ys = [float(pt[1]) for pt in polygon]
    return clamp_bbox(
        [min(xs), min(ys), max(xs), max(ys)],
        image_width=image_width,
        image_height=image_height,
    )


def validate_bbox(
    bbox: Sequence[Union[int, float]],
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> List[int]:
    """Validate that ``bbox`` is ``[x1, y1, x2, y2]`` with valid ordering and optional image bounds."""
    if len(bbox) != 4:
        raise ValueError(f"Expected 4 bounding box elements, got {len(bbox)}")

    x1, y1, x2, y2 = (int(v) for v in bbox)
    if any(isinstance(v, bool) for v in bbox):
        raise ValueError("Bounding box coordinates cannot be booleans")
    if x1 < 0 or y1 < 0 or x2 < 0 or y2 < 0:
        raise ValueError(f"Bounding box coordinates must be non-negative: [{x1}, {y1}, {x2}, {y2}]")
    if x2 < x1 or y2 < y1:
        raise ValueError(f"Invalid bounding box ordering: [{x1}, {y1}, {x2}, {y2}]")

    if image_width is not None and image_width > 0 and x2 > image_width:
        raise ValueError(f"Bounding box x2={x2} exceeds image width {image_width}")
    if image_height is not None and image_height > 0 and y2 > image_height:
        raise ValueError(f"Bounding box y2={y2} exceeds image height {image_height}")

    return [x1, y1, x2, y2]


def scale_bbox(
    bbox: Sequence[Union[int, float]],
    scale_x: float,
    scale_y: float,
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> List[int]:
    """Map bounding box coordinates from a resized image back to the original image dimensions."""
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError(f"Scale factors must be positive, got ({scale_x}, {scale_y})")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return clamp_bbox(
        [x1 / scale_x, y1 / scale_y, x2 / scale_x, y2 / scale_y],
        image_width=image_width,
        image_height=image_height,
    )


def compute_iou(bbox_a: Sequence[int], bbox_b: Sequence[int]) -> float:
    """Compute Intersection-over-Union (IoU) between two ``[x1, y1, x2, y2]`` boxes."""
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def _get_bbox_and_conf(item: Any) -> Tuple[List[int], float]:
    if isinstance(item, dict):
        return list(item["bbox"]), float(item.get("confidence", 0.0))
    return list(item.bbox), float(item.confidence)


def deduplicate_blocks(blocks: Sequence[Any], iou_threshold: float = 0.5) -> List[Any]:
    """Suppress overlapping duplicate OCR blocks (e.g. from multi-reader passes).

    Keeps the higher-confidence detection when IoU >= ``iou_threshold``.
    """
    if not blocks:
        return []

    indexed = sorted(
        enumerate(blocks),
        key=lambda pair: _get_bbox_and_conf(pair[1])[1],
        reverse=True,
    )
    kept: List[Tuple[int, Any, List[int]]] = []
    for orig_idx, blk in indexed:
        bbox, _ = _get_bbox_and_conf(blk)
        if any(compute_iou(bbox, k_bbox) >= iou_threshold for _, _, k_bbox in kept):
            continue
        kept.append((orig_idx, blk, bbox))

    kept.sort(key=lambda entry: entry[0])
    return [entry[1] for entry in kept]


def group_blocks_into_lines(
    blocks: Sequence[Any],
    line_threshold: int = 15,
    y_overlap_ratio: float = 0.4,
) -> List[List[Any]]:
    """Group blocks into horizontal reading lines and sort each line left-to-right."""
    if not blocks:
        return []

    def _y_center(b: List[int]) -> float:
        return (b[1] + b[3]) / 2.0

    def _vertical_overlap(b1: List[int], b2: List[int]) -> float:
        overlap = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
        min_h = max(1, min(b1[3] - b1[1], b2[3] - b2[1]))
        return overlap / min_h

    ordered_y = sorted(blocks, key=lambda blk: (_get_bbox_and_conf(blk)[0][1], _get_bbox_and_conf(blk)[0][0]))

    lines: List[List[Any]] = []
    line_boxes: List[List[int]] = []

    for blk in ordered_y:
        bbox, _ = _get_bbox_and_conf(blk)
        placed = False
        for idx, ref_box in enumerate(line_boxes):
            same_band = abs(_y_center(bbox) - _y_center(ref_box)) <= max(1, line_threshold)
            overlaps = _vertical_overlap(bbox, ref_box) >= y_overlap_ratio
            if same_band or overlaps:
                lines[idx].append(blk)
                line_boxes[idx] = [
                    min(ref_box[0], bbox[0]),
                    min(ref_box[1], bbox[1]),
                    max(ref_box[2], bbox[2]),
                    max(ref_box[3], bbox[3]),
                ]
                placed = True
                break
        if not placed:
            lines.append([blk])
            line_boxes.append(list(bbox))

    # Sort lines top-to-bottom by top y, and blocks within each line left-to-right by x1
    paired = sorted(zip(line_boxes, lines), key=lambda pair: (pair[0][1], pair[0][0]))
    sorted_lines: List[List[Any]] = []
    for _, line_items in paired:
        line_items.sort(key=lambda blk: (_get_bbox_and_conf(blk)[0][0], _get_bbox_and_conf(blk)[0][1]))
        sorted_lines.append(line_items)
    return sorted_lines


def sort_reading_order(
    blocks: Sequence[Any],
    line_threshold: int = 15,
    assign_line_ids: bool = False,
) -> List[Any]:
    """Sort blocks in top-to-bottom, left-to-right document reading order."""
    lines = group_blocks_into_lines(blocks, line_threshold=line_threshold)
    ordered: List[Any] = []
    for line_idx, line in enumerate(lines, start=1):
        for blk in line:
            if assign_line_ids:
                if isinstance(blk, dict):
                    blk["line_id"] = line_idx
                elif hasattr(blk, "line_id"):
                    blk.line_id = line_idx
            ordered.append(blk)
    return ordered
