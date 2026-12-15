"""Configuration dataclasses and script-routing definitions for the OCR module."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


SUPPORTED_LANGUAGES: Tuple[str, ...] = ("en", "hi", "bn")
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


def resolve_reader_groups(languages: Sequence[str]) -> List[List[str]]:
    """Resolve requested OCR languages into EasyOCR-compatible reader groups.

    EasyOCR supports combining English (``'en'``) with either Devanagari
    (``'hi'``) or Bengali (``'bn'``) in a single ``Reader``, but does not allow
    Devanagari and Bengali in the same ``Reader`` instance. When both ``'hi'``
    and ``'bn'`` are requested (or ``'auto'``/``'all'``), this returns two
    reader groups so both scripts are handled accurately.
    """
    normalized: List[str] = []
    for raw in languages:
        code = str(raw).strip().lower()
        if code in ("all", "auto", "multilingual"):
            for lang in ("en", "hi", "bn"):
                if lang not in normalized:
                    normalized.append(lang)
        elif code in ("code-mixed", "code_mixed", "en+hi", "hi+en"):
            for lang in ("en", "hi"):
                if lang not in normalized:
                    normalized.append(lang)
        elif code in ("en+bn", "bn+en"):
            for lang in ("en", "bn"):
                if lang not in normalized:
                    normalized.append(lang)
        elif code in ("hi+bn", "bn+hi"):
            for lang in ("hi", "bn"):
                if lang not in normalized:
                    normalized.append(lang)
        elif code in ("en+hi+bn", "en+bn+hi"):
            for lang in ("en", "hi", "bn"):
                if lang not in normalized:
                    normalized.append(lang)
        elif code in SUPPORTED_LANGUAGES:
            if code not in normalized:
                normalized.append(code)
        else:
            raise ValueError(
                f"Unsupported OCR language '{raw}'. Supported languages: {SUPPORTED_LANGUAGES} "
                "or code-mixed aliases ('code-mixed', 'en+hi', 'en+bn', 'en+hi+bn', 'auto')."
            )

    if not normalized:
        return [["en", "hi"]]

    has_en = "en" in normalized
    has_hi = "hi" in normalized
    has_bn = "bn" in normalized

    if has_hi and has_bn:
        # EasyOCR cannot load Devanagari and Bengali recognizers in one Reader.
        return [["en", "hi"], ["en", "bn"]] if has_en else [["hi"], ["bn"]]
    if has_hi:
        return [["en", "hi"]] if has_en else [["hi"]]
    if has_bn:
        return [["en", "bn"]] if has_en else [["bn"]]
    return [["en"]]


@dataclass
class PreprocessConfig:
    """Modular configuration for document image preprocessing."""

    enabled: bool = True
    grayscale: bool = True
    denoise: bool = False
    denoise_method: str = "bilateral"  # 'bilateral' | 'median' | 'gaussian'
    enhance_contrast: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    threshold_mode: Optional[str] = None  # None | 'otsu' | 'adaptive'
    deskew: bool = False
    max_skew_angle: float = 15.0
    min_skew_angle: float = 0.5
    auto_orient: bool = True
    max_dimension: Optional[int] = None
    min_dimension: Optional[int] = None
    quality_check: bool = True
    auto_quality: bool = False

    def __post_init__(self) -> None:
        if self.denoise_method not in ("bilateral", "median", "gaussian"):
            raise ValueError(f"Unsupported denoise_method: {self.denoise_method}")
        if self.threshold_mode not in (None, "otsu", "adaptive"):
            raise ValueError(f"Unsupported threshold_mode: {self.threshold_mode}")
        if self.clahe_clip_limit <= 0:
            raise ValueError("clahe_clip_limit must be positive")
        if self.max_skew_angle <= 0 or self.max_skew_angle > 45:
            raise ValueError("max_skew_angle must be in (0, 45]")
        if self.max_dimension is not None and self.max_dimension <= 0:
            raise ValueError("max_dimension must be positive")
        if self.min_dimension is not None and self.min_dimension <= 0:
            raise ValueError("min_dimension must be positive")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PreprocessConfig":
        fields = cls.__dataclass_fields__
        kwargs = {k: v for k, v in data.items() if k in fields}
        if "clahe_tile_grid_size" in kwargs and isinstance(kwargs["clahe_tile_grid_size"], list):
            kwargs["clahe_tile_grid_size"] = tuple(kwargs["clahe_tile_grid_size"])
        return cls(**kwargs)


@dataclass
class OCRConfig:
    """Configuration for the multilingual EasyOCR engine and processor."""

    languages: List[str] = field(default_factory=lambda: ["en", "hi"])
    gpu: bool = False
    min_confidence: float = 0.0
    paragraph: bool = False
    line_y_threshold: int = 15
    dedup_iou_threshold: float = 0.5
    model_storage_directory: Optional[str] = None
    download_enabled: bool = True
    verbose: bool = False
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)

    def __post_init__(self) -> None:
        if not self.languages:
            raise ValueError("languages cannot be empty")
        # Validate language selection eagerly
        resolve_reader_groups(self.languages)
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        if self.line_y_threshold <= 0:
            raise ValueError("line_y_threshold must be positive")
        if not (0.0 <= self.dedup_iou_threshold <= 1.0):
            raise ValueError("dedup_iou_threshold must be in [0.0, 1.0]")

    def reader_groups(self) -> List[List[str]]:
        """Return EasyOCR-compatible language reader groups."""
        return resolve_reader_groups(self.languages)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OCRConfig":
        raw = dict(data)
        pre_raw = raw.pop("preprocess", None)
        if isinstance(pre_raw, dict):
            raw["preprocess"] = PreprocessConfig.from_dict(pre_raw)
        elif isinstance(pre_raw, PreprocessConfig):
            raw["preprocess"] = pre_raw
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in raw.items() if k in fields})
