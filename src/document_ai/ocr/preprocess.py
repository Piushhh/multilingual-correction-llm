"""Image loading, input validation, quality assessment, and modular preprocessing for OCR.

Supports file paths (UTF-8 safe on Windows), NumPy arrays, and PIL Images.
Each preprocessing step is modular and controlled by ``PreprocessConfig`` so
that Indic matras (Devanagari/Bengali) are not damaged by aggressive transforms.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image, ImageOps

from src.document_ai.ocr.config import PreprocessConfig, SUPPORTED_IMAGE_EXTENSIONS


ImageInput = Union[str, Path, np.ndarray, Image.Image]


class ImageValidationError(ValueError):
    """Raised when an input image is missing, corrupted, empty, or unsupported."""


@dataclass
class PreprocessResult:
    """Container holding the preprocessed image and geometric/quality metadata."""

    image: np.ndarray
    original_width: int
    original_height: int
    scale_x: float = 1.0
    scale_y: float = 1.0
    skew_angle: float = 0.0
    quality_metrics: Dict[str, Any] = field(default_factory=dict)
    applied_steps: List[str] = field(default_factory=list)


def _is_git_lfs_pointer(file_bytes: bytes) -> bool:
    return file_bytes.startswith(b"version https://git-lfs.github.com/spec/v1")


def _normalize_numpy_image(arr: np.ndarray) -> np.ndarray:
    """Validate and normalize a NumPy image array to uint8 BGR or 2D grayscale."""
    if arr.size == 0:
        raise ImageValidationError("Input numpy image array is empty")
    if arr.ndim not in (2, 3):
        raise ImageValidationError(f"Expected 2D or 3D image array, got {arr.ndim}D shape {arr.shape}")

    height, width = arr.shape[:2]
    if height == 0 or width == 0:
        raise ImageValidationError(f"Image has zero dimension: {arr.shape}")

    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels not in (1, 3, 4):
            raise ImageValidationError(f"Expected 1, 3, or 4 channels, got {channels}")

    img = arr.copy()
    if np.issubdtype(img.dtype, np.floating):
        if np.isnan(img).any() or np.isinf(img).any():
            raise ImageValidationError("Input image contains NaN or Inf values")
        max_val = float(np.max(img))
        if max_val <= 1.0:
            img = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            img = np.clip(img, 0.0, 255.0).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]

    return img


def load_image(image_input: ImageInput, auto_orient: bool = True) -> np.ndarray:
    """Load and validate an image from a path, NumPy array, or PIL Image."""
    if isinstance(image_input, (str, Path)):
        img_path = Path(image_input)
        if not img_path.exists():
            raise FileNotFoundError(f"Image file not found: {img_path}")
        if not img_path.is_file():
            raise ImageValidationError(f"Path is not a file: {img_path}")

        ext = img_path.suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ImageValidationError(
                f"Unsupported image extension '{ext}'. Supported: {SUPPORTED_IMAGE_EXTENSIONS}"
            )

        raw_bytes = img_path.read_bytes()
        if not raw_bytes:
            raise ImageValidationError(f"Image file is empty (0 bytes): {img_path}")
        if _is_git_lfs_pointer(raw_bytes):
            raise ImageValidationError(
                f"Image file is an unmaterialized Git LFS pointer: {img_path}. "
                "Run 'git lfs fetch && git lfs checkout' to restore the image."
            )

        if auto_orient:
            try:
                with Image.open(img_path) as pil_img:
                    pil_img.load()
                    oriented = ImageOps.exif_transpose(pil_img)
                    rgb = np.array(oriented.convert("RGB"))
                    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            except Exception:
                # Fall back to OpenCV decoder if PIL fails on an edge format
                pass

        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ImageValidationError(f"Corrupted or unreadable image file: {img_path}")
        return _normalize_numpy_image(img)

    if isinstance(image_input, Image.Image):
        try:
            pil_img = ImageOps.exif_transpose(image_input) if auto_orient else image_input
            rgb = np.array(pil_img.convert("RGB"))
        except Exception as exc:
            raise ImageValidationError(f"Failed to read PIL image: {exc}") from exc
        return _normalize_numpy_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    if isinstance(image_input, np.ndarray):
        return _normalize_numpy_image(image_input)

    raise TypeError(
        f"Unsupported image input type: {type(image_input).__name__}. "
        "Expected str, Path, np.ndarray, or PIL.Image.Image."
    )


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to 2D grayscale."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def assess_image_quality(image: np.ndarray) -> Dict[str, Any]:
    """Compute basic image quality metrics and detect blank/uniform pages."""
    gray = to_grayscale(image)
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    dynamic_range = int(np.max(gray)) - int(np.min(gray))
    is_blank = contrast_std < 2.0 or dynamic_range < 5

    return {
        "is_blank": is_blank,
        "mean_brightness": round(mean_brightness, 2),
        "contrast_std": round(contrast_std, 2),
        "laplacian_variance": round(lap_var, 2),
        "dynamic_range": dynamic_range,
        "is_low_contrast": contrast_std < 35.0 and not is_blank,
        "is_blurry": lap_var < 80.0 and not is_blank,
    }


def resize_image(
    image: np.ndarray,
    max_dimension: Optional[int] = None,
    min_dimension: Optional[int] = None,
) -> Tuple[np.ndarray, float, float]:
    """Resize image preserving aspect ratio; returns ``(resized, scale_x, scale_y)``."""
    height, width = image.shape[:2]
    scale = 1.0

    longest = max(height, width)
    shortest = min(height, width)

    if max_dimension is not None and longest > max_dimension:
        scale = max_dimension / float(longest)
    elif min_dimension is not None and shortest < min_dimension:
        scale = min_dimension / float(shortest)

    if abs(scale - 1.0) < 1e-6:
        return image, 1.0, 1.0

    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    return resized, new_w / float(width), new_h / float(height)


def denoise_image(image: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Apply edge-preserving denoising suitable for Devanagari and Bengali scripts."""
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=5, sigmaColor=50, sigmaSpace=50)
    if method == "median":
        return cv2.medianBlur(image, 3)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (3, 3), 0)
    raise ValueError(f"Unsupported denoise method: {method}")


def enhance_contrast(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast using CLAHE (on L channel if BGR, directly if grayscale)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if image.ndim == 2:
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_threshold(image: np.ndarray, mode: str = "otsu") -> np.ndarray:
    """Apply Otsu or adaptive Gaussian thresholding on a grayscale image."""
    gray = to_grayscale(image)
    if mode == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    if mode == "adaptive":
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=21,
            C=10,
        )
    raise ValueError(f"Unsupported threshold mode: {mode}")


def estimate_skew_angle(image: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate document skew angle (degrees) via horizontal projection variance."""
    gray = to_grayscale(image)
    # Downscale for fast angle estimation on high-res scans
    h, w = gray.shape
    if max(h, w) > 800:
        scale = 800.0 / float(max(h, w))
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if int(np.count_nonzero(thresh)) < 20:
        return 0.0

    best_angle = 0.0
    best_score = -1.0
    gh, gw = thresh.shape
    center = (gw / 2.0, gh / 2.0)

    # Coarse 1-degree search, then 0.25-degree refinement around best coarse angle
    coarse_angles = np.arange(-max_angle, max_angle + 0.5, 1.0)
    for angle in coarse_angles:
        rot = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(thresh, rot, (gw, gh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = np.sum(rotated, axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    fine_angles = np.arange(max(-max_angle, best_angle - 1.0), min(max_angle, best_angle + 1.0) + 0.1, 0.25)
    for angle in fine_angles:
        rot = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(thresh, rot, (gw, gh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = np.sum(rotated, axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return round(best_angle, 2)


def deskew_image(
    image: np.ndarray,
    max_angle: float = 15.0,
    min_angle: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Rotate image to correct small skew angles while preserving background color."""
    angle = estimate_skew_angle(image, max_angle=max_angle)
    if abs(angle) < min_angle:
        return image, 0.0

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot = cv2.getRotationMatrix2D(center, angle, 1.0)
    border_val = int(np.median(image)) if image.ndim == 2 else tuple(int(c) for c in np.median(image, axis=(0, 1)))
    rotated = cv2.warpAffine(
        image,
        rot,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    return rotated, angle


def preprocess_image(
    image_input: ImageInput,
    config: Optional[PreprocessConfig] = None,
) -> PreprocessResult:
    """Run the modular preprocessing pipeline on a document image."""
    cfg = config or PreprocessConfig()
    img = load_image(image_input, auto_orient=cfg.auto_orient)
    orig_h, orig_w = img.shape[:2]
    applied: List[str] = []

    quality: Dict[str, Any] = assess_image_quality(img) if cfg.quality_check else {}

    if not cfg.enabled:
        return PreprocessResult(
            image=img,
            original_width=orig_w,
            original_height=orig_h,
            scale_x=1.0,
            scale_y=1.0,
            skew_angle=0.0,
            quality_metrics=quality,
            applied_steps=[],
        )

    # 1. Resize if bounds configured
    img, scale_x, scale_y = resize_image(
        img,
        max_dimension=cfg.max_dimension,
        min_dimension=cfg.min_dimension,
    )
    if abs(scale_x - 1.0) > 1e-6 or abs(scale_y - 1.0) > 1e-6:
        applied.append("resize")

    # 2. Grayscale conversion
    if cfg.grayscale:
        img = to_grayscale(img)
        applied.append("grayscale")

    # 3. Denoising (explicit or quality-gated)
    should_denoise = cfg.denoise or (cfg.auto_quality and quality.get("is_blurry", False))
    if should_denoise and not quality.get("is_blank", False):
        img = denoise_image(img, method=cfg.denoise_method)
        applied.append(f"denoise:{cfg.denoise_method}")

    # 4. Contrast enhancement (explicit or quality-gated)
    should_contrast = cfg.enhance_contrast or (cfg.auto_quality and quality.get("is_low_contrast", False))
    if should_contrast and not quality.get("is_blank", False):
        img = enhance_contrast(
            img,
            clip_limit=cfg.clahe_clip_limit,
            tile_grid_size=cfg.clahe_tile_grid_size,
        )
        applied.append("clahe_contrast")

    # 5. Skew correction
    skew_angle = 0.0
    if cfg.deskew and not quality.get("is_blank", False):
        img, skew_angle = deskew_image(
            img,
            max_angle=cfg.max_skew_angle,
            min_angle=cfg.min_skew_angle,
        )
        if abs(skew_angle) > 0.0:
            applied.append(f"deskew:{skew_angle}")

    # 6. Optional thresholding
    if cfg.threshold_mode is not None and not quality.get("is_blank", False):
        img = apply_threshold(img, mode=cfg.threshold_mode)
        applied.append(f"threshold:{cfg.threshold_mode}")

    return PreprocessResult(
        image=img,
        original_width=orig_w,
        original_height=orig_h,
        scale_x=scale_x,
        scale_y=scale_y,
        skew_angle=skew_angle,
        quality_metrics=quality,
        applied_steps=applied,
    )
