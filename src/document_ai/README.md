# Document AI (Member 2)

Member 2's Document AI package provides **multilingual language & script detection**, **lightweight document domain classification**, and a **unified metadata interface** compatible with `src/integration/`, `src/correction/`, and `src/core_llm/`.

## File Structure

```text
src/document_ai/
├── __init__.py                 # Public exports (DocumentAnalyzer, LanguageDetector, DomainClassifier, ...)
├── metadata.py                 # Unified DocumentMetadata, OCRContext, DocumentAnalyzer, core_llm adapters
├── README.md                   # This documentation
├── language/
│   ├── __init__.py
│   ├── schemas.py              # BlockLanguageResult, DocumentLanguageResult, ScriptDistribution
│   ├── script_detector.py      # Unicode script detection (Latin, Devanagari, Bengali, Other)
│   └── language_detector.py    # Block-level & document-level LanguageDetector + config
└── domain/
    ├── __init__.py
    ├── schemas.py              # DomainClassificationResult, DocumentCharacteristics
    ├── features.py             # Structural & lexical feature extraction from OCR text
    └── classifier.py           # Lightweight multilingual DomainClassifier + extensible CategoryRule
```

## Installation Requirements

Uses the project's existing dependencies (`pydantic` and Python 3.10+ standard library). No external APIs or large pretrained model weights are required.

For running tests:
```bash
pip install -r requirements.txt
```

## Supported Languages & Scripts

- **Languages**:
  - `en` (English)
  - `hi` (Hindi)
  - `bn` (Bengali)
  - `en+hi` (English + Hindi, including script-mixed and Romanized Hinglish)
  - `en+bn` (English + Bengali)
  - `hi+bn` (Hindi + Bengali)
  - `en+hi+bn` (English + Hindi + Bengali)
  - `other` (non-Latin/Devanagari/Bengali alphabetic scripts)
  - `unknown` (empty text, numbers/symbols only, single-character or low-evidence input)
- **Scripts**: `latin`, `devanagari`, `bengali`, `other`, `unknown`

## Classification Categories

- `forms` — application/registration forms, key-value fields, checkboxes, blank placeholders
- `receipts` — POS receipts, cashier/payment totals, itemized store bills
- `invoices` — tax invoices, `Bill To` / `Ship To`, GSTIN, due dates, itemized charges
- `letters` — salutations, subject lines, prose body, sign-offs
- `identity` — Aadhaar, PAN, Passport, Voter ID, Driving License, DOB/ID number patterns
- `general` — general prose or technical documents without specialized layout markers
- `unknown` — empty, numeric-only, or insufficient text

## Main Classes & Functions

- **`LanguageDetector`** (`src/document_ai/language/language_detector.py`)
  - `detect_block(text, block_id="", ocr_confidence=None) -> BlockLanguageResult`
  - `detect_document(document, document_id="") -> DocumentLanguageResult`
  - `register_script_language(script, language_code)` for extending script-to-language mappings.
- **`ScriptDetector`** (`src/document_ai/language/script_detector.py`)
  - `analyze(text) -> ScriptAnalysis`
- **`DomainClassifier`** (`src/document_ai/domain/classifier.py`)
  - `classify(document) -> DomainClassificationResult`
  - `register_category(CategoryRule(...))` for adding custom categories.
- **`DocumentAnalyzer`** (`src/document_ai/metadata.py`)
  - `analyze(document, document_id="") -> DocumentMetadata`
  - `prepare_core_llm_input(text, metadata=None) -> Dict[str, Any]`
- **`build_document_metadata(...)`** (`src/document_ai/metadata.py`)
  - Safely combines optional `DocumentLanguageResult` and `DomainClassificationResult`.

## Input & Output Schemas

All detectors accept:
1. Plain text (`str`)
2. List/sequence of strings or block dicts (`[{"block_id": ..., "text": ..., "confidence": ...}]`)
3. Raw OCR dict (`{"document_id": ..., "pages": [{"page_number": 1, "blocks": [...]}]}`)
4. `src.integration.contracts.OCRDocument` instances

Key output models:
- `BlockLanguageResult`: `primary_language`, `secondary_languages`, `detected_language`, `primary_script`, `detected_scripts`, `language_distribution`, `script_distribution`, `is_multilingual`, `is_code_mixed`, `confidence`, `ocr_confidence`, `notes`.
- `DocumentLanguageResult`: document-level aggregation + `block_count` + `block_results`.
- `DomainClassificationResult`: `domain`, `confidence`, `alternatives`, `matched_keywords`, `matched_patterns`, `characteristics`, `scores`.
- `DocumentMetadata`: combines `document_category`, `classification_confidence`, `primary_language`, `secondary_languages`, `detected_scripts`, `language_distribution`, `script_distribution`, `document_characteristics`, and `ocr_context`.

## Usage Examples

```python
from src.document_ai import DocumentAnalyzer

analyzer = DocumentAnalyzer()

raw_ocr = {
    "document_id": "doc_001",
    "pages": [
        {
            "page_number": 1,
            "blocks": [
                {"block_id": "b1", "text": "TAX INVOICE", "bbox": [0, 0, 100, 20], "confidence": 0.95},
                {"block_id": "b2", "text": "कुल राशि: ₹ 1500.00", "bbox": [0, 30, 150, 50], "confidence": 0.89},
            ],
        }
    ],
}

metadata = analyzer.analyze(raw_ocr)
print(metadata.document_category)    # "invoices"
print(metadata.detected_language)    # "en+hi"
print(metadata.detected_scripts)     # ["devanagari", "latin"]
```

## Integration Instructions

1. **With `src/integration/pipeline.py` & `DomainAdapter`**:
   ```python
   domain_payload = metadata.to_domain_payload()  # {"domain": ..., "confidence": ..., "alternatives": ...}
   corrected = pipeline.process_document(raw_ocr, domain_payload)
   ```
2. **With `src/correction/inference.py` (`CorrectionEngine`)**:
   ```python
   req = metadata.to_correction_request(block_text)
   result = engine.correct(req)
   ```
3. **With `src/core_llm/`**:
   ```python
   core_payload = analyzer.prepare_core_llm_input(block_text, metadata)
   # Safely handles metadata=None as well
   ```

## Testing Commands

```bash
python -m pytest tests/test_language_detection.py tests/test_domain_classification.py tests/test_document_ai_integration.py -v
```
