# Multilingual OCR Module (`src/document_ai/ocr/`)

## 1. Overview
The OCR module provides modular document-image validation, preprocessing, multilingual text extraction, bounding-box standardization, dataset/annotation auditing, and OCR evaluation for **English (`en`)**, **Hindi (`hi`)**, **Bengali (`bn`)**, and **code-mixed** documents, producing structured outputs compatible with `src/integration/contracts.py` and `src/integration/adapters/ocr_adapter.py`.

---

## 2. Module Architecture
```text
src/document_ai/ocr/
├── __init__.py      # Public API exports (with lazy audit loading)
├── config.py        # OCRConfig, PreprocessConfig, EasyOCR script routing
├── schemas.py       # TextBlock, OCRResult, build_ocr_document, integration converters
├── preprocess.py    # Input validation, quality checks, modular image transforms
├── bbox.py          # Polygon -> [x1, y1, x2, y2], clamping, validation, IoU, reading order
├── engine.py        # EasyOCREngine wrapper, Unicode script classification, multi-reader merge
├── processor.py     # OCRProcessor orchestration (single image, batch, multi-page document)
├── dataset.py       # Configurable image discovery and multi-format annotation loader
├── evaluation.py    # Unicode-safe CER, WER, exact match, bbox validity, per-language summary
├── audit.py         # Annotation progress auditor, remaining-work CSV/JSON & template CLI
└── README.md        # Module documentation
```

---

## 3. Selected OCR Engine & Rationale
- **Selected Engine:** **EasyOCR (`1.7.2`)**
- **Why EasyOCR:**
  1. Already installed in the project environment alongside `torch`, `opencv-python`, and `pillow`, requiring no separate OS binary (unlike Tesseract, whose binary and `pytesseract` are not installed in this environment).
  2. Supports Latin (`en`), Devanagari (`hi`), and Bengali (`bn`) scripts out of the box with polygon bounding boxes and per-block confidence scores.
  3. Cleanly handles UTF-8 Unicode output for Devanagari matras/conjuncts and Bengali vowel signs.
- **Evaluated Alternatives:**
  - *Tesseract (`pytesseract`)*: Requires external OS binary + language packs (`eng`, `hin`, `ben`) not present in the environment.
  - *PaddleOCR*: Not installed in the environment and adds heavy extra runtime dependencies.

---

## 4. Supported Languages & Script Routing
| Requested Languages | EasyOCR Reader Group(s) | Notes |
|---|---|---|
| `["en"]` | `[["en"]]` | English / Latin script |
| `["hi"]` | `[["hi"]]` | Hindi / Devanagari script |
| `["bn"]` | `[["bn"]]` | Bengali script |
| `["en", "hi"]` / `["code-mixed"]` | `[["en", "hi"]]` | English + Hindi code-mixed |
| `["en", "bn"]` | `[["en", "bn"]]` | English + Bengali code-mixed |
| `["en", "hi", "bn"]` / `["auto"]` | `[["en", "hi"], ["en", "bn"]]` | Dual-reader pass merged by script alignment + IoU |

**Why dual-reader routing is used:** EasyOCR permits combining `'en'` with either `'hi'` or `'bn'` in one `Reader`, but cannot load Devanagari and Bengali recognition networks inside a single `Reader`. `resolve_reader_groups()` automatically routes combined `hi+bn` requests across two readers and merges overlapping detections via IoU + Unicode script alignment.

---

## 5. Supported Image Formats & Input Types
- **Input types:** `str` path, `pathlib.Path` (UTF-8 safe on Windows), `numpy.ndarray` (2D grayscale, 3-channel BGR, 4-channel RGBA/BGRA, `uint8` or normalized `float`), and `PIL.Image.Image`.
- **Supported file extensions:** `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`.
- **Handled failure modes (never crashes batch/pipeline):** missing files, directories, unsupported extensions, 0-byte files, corrupted image headers, unmaterialized Git LFS pointers, NaN/Inf arrays, empty arrays, and blank/uniform images.

---

## 6. Installation & Dependency Requirements
Dependencies already used from the project environment (`Python >= 3.10`):
- `easyocr >= 1.7.0` (verified with `1.7.2`)
- `torch` / `torchvision`
- `opencv-python`
- `pillow`
- `numpy`
- `pydantic >= 2.0`
- `Levenshtein` (optional pure-Python edit-distance fallback included)

To install project dependencies in a fresh environment:
```bash
pip install -r requirements.txt
```
*(First live EasyOCR run downloads the CRAFT detector and requested language recognizer weights into `~/.EasyOCR/model/` or `OCRConfig.model_storage_directory`.)*

---

## 7. Image Preprocessing Workflow
Controlled per-step by `PreprocessConfig`:
1. **Load & Validate (`load_image`):** Validates path/array, checks LFS pointers, applies EXIF orientation when `auto_orient=True`.
2. **Quality Assessment (`assess_image_quality`):** Computes brightness, contrast std, Laplacian blur variance, and `is_blank` short-circuit.
3. **Optional Resize (`resize_image`):** Enforces `max_dimension` / `min_dimension` while tracking `(scale_x, scale_y)` to map bounding boxes back to original pixel dimensions.
4. **Grayscale Conversion (`to_grayscale`):** Enabled by default (`grayscale=True`).
5. **Optional Denoising (`denoise_image`):** Off by default (`denoise=False`); supports `bilateral`, `median`, `gaussian`.
6. **Contrast Enhancement (`enhance_contrast`):** CLAHE (`clip_limit=2.0`, `tile_grid_size=(8, 8)`), enabled by default (`enhance_contrast=True`).
7. **Optional Deskew (`deskew_image`):** Off by default (`deskew=False`); projection-profile variance search within `[-max_skew_angle, +max_skew_angle]`.
8. **Optional Thresholding (`apply_threshold`):** Off by default (`threshold_mode=None`); supports `"otsu"` or `"adaptive"`.

---

## 8. Usage Examples

### Basic Multilingual OCR
```python
from src.document_ai.ocr import OCRConfig, OCRProcessor, PreprocessConfig

config = OCRConfig(
    languages=["en", "hi"],  # or ["en", "bn"] or ["en", "hi", "bn"]
    gpu=False,
    min_confidence=0.3,
    preprocess=PreprocessConfig(grayscale=True, enhance_contrast=True),
)
processor = OCRProcessor(config=config)

result = processor.process_image("Forms_Dataset/Hindi/PNG/Hindi1_001.png")
print("Success:", result.success)
print("Text:\n", result.full_text)
for block in result.blocks:
    print(block.block_id, block.bbox, block.confidence, block.language, block.text)
```

### Integration Pipeline Compatibility
```python
from src.integration.adapters.ocr_adapter import OCRAdapter

integration_payload = result.to_integration_dict()
ocr_doc = OCRAdapter.parse_member1_ocr(integration_payload)
```

---

## 9. Output Schemas (`TextBlock`, `OCRResult`, Bounding Boxes, Confidence)
- **`TextBlock`:**
  - `block_id` (`str`): Sequential reading-order ID (`"block_1"`, `"block_2"`, ...).
  - `text` (`str`): Extracted UTF-8 string with original Unicode characters preserved.
  - `bbox` (`List[int]`): Axis-aligned `[x1, y1, x2, y2]` integer pixel coordinates clamped within `[0, image_width]` and `[0, image_height]`, enforcing `0 <= x1 <= x2` and `0 <= y1 <= y2`.
  - `confidence` (`float`): Score in `[0.0, 1.0]` rounded to 4 decimals.
  - `language` (`str`): Detected Unicode script tag (`"en"`, `"hi"`, `"bn"`, `"code-mixed"`, `"unknown"`).
  - `line_id` (`Optional[int]`): 1-indexed reading-order line group.
- **`OCRResult`:**
  - `document_id`, `page_number`, `source_path`, `image_width`, `image_height`, `languages_used`, `blocks`, `full_text`, `success`, `error`, `metadata`.
  - `.to_ocr_page()`, `.to_ocr_document()`, `.to_integration_dict()` convert directly to `src/integration/contracts.py` models.

---

## 10. Dataset & Annotation Format
The repository dataset (`Forms_Dataset/`) contains:
- **Bengali:** 90 PDFs (`Forms_Dataset/Bengali/PDFs/`), 270 PNGs (`Forms_Dataset/Bengali/PNG/`)
- **Hindi:** 42 PDFs (`Forms_Dataset/Hindi/PDFs/`), 126 PNGs (`Forms_Dataset/Hindi/PNG/`)
- **Total:** 132 PDFs, 396 PNGs (`2480 x 3509`, RGB).

`OCRDatasetLoader` accepts any configurable `dataset_dir` and `annotations_dir` and supports:
1. **Per-image JSON** (`<image_stem>.json`):
   ```json
   {
     "sample_id": "Hindi1_001",
     "language": "hi",
     "status": "completed",
     "verified": true,
     "text": "पूर्ण पाठ...",
     "blocks": [
       {"text": "लाइन 1", "bbox": [10, 20, 300, 60]}
     ]
   }
   ```
2. **Per-image UTF-8 TXT** (`<image_stem>.txt`)
3. **Consolidated JSONL** (`*.jsonl`)
4. **Manifest CSV** (`*.csv` with `image_path`, `ground_truth_path` or `text`, `language`)

### Annotation Audit & Remaining Work CLI
```bash
python -m src.document_ai.ocr.audit \
  --dataset-dir Forms_Dataset \
  --annotations-dir path/to/annotations \
  --report-out data/interim/ocr_audit.json \
  --remaining-csv data/interim/remaining_annotations.csv
```
Pass `--init-templates` to create blank `"status": "pending"` JSON skeletons **only** for unannotated images without overwriting existing files.

---

## 11. Evaluation Methodology
`src/document_ai/ocr/evaluation.py` evaluates completed image/annotation pairs using:
- **Character Error Rate (CER):** `edit_distance(ref, hyp) / len(ref)` using Unicode **NFC** normalization (preserving Hindi matras and Bengali vowel signs).
- **Word Error Rate (WER):** `word_edit_distance(ref_words, hyp_words) / len(ref_words)`.
- **Exact Match & Character Accuracy (`1 - CER`).**
- **Bounding-Box Validity:** Percentage of valid and in-bounds `[x1, y1, x2, y2]` boxes, plus `mean_gt_iou` when ground-truth boxes are provided (`None` with explanatory note otherwise).
- **Per-Language Breakdown:** Aggregates metrics separately by language (`en`, `hi`, `bn`, `code-mixed`).

---

## 12. Running Tests
```bash
# Run OCR tests
python -m pytest tests/test_ocr.py -v

# Run full project test suite
python -m pytest -v
```

---

## 13. Known Limitations
1. **Combined Hindi + Bengali Pages:** EasyOCR requires two separate `Reader` instances when both `'hi'` and `'bn'` are active, increasing inference latency and memory compared to a single-script reader.
2. **Model Weight Download:** First-time live EasyOCR execution requires cached or downloadable CRAFT/recognition model weights.
3. **Dense Forms / Tables:** Reading-order sorting assumes predominantly single-column horizontal text lines (`line_y_threshold`); complex multi-column tables may require layout segmentation.
4. **Ground-Truth Annotations:** No verified OCR ground-truth annotations are currently present in `Forms_Dataset/`; live dataset CER/WER benchmarks require pointing `OCRDatasetLoader` to verified annotations.
