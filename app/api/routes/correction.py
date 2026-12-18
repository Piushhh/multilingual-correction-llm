"""
Correction API routes.

POST /correct                — Correct a single text
POST /correct/batch          — Correct multiple texts (max 50)
POST /correct/document-image — Correct OCR blocks and render updated document image

Mock mode is a property of the engine singleton (set at startup via
CORRECTION_MOCK_MODE). Individual requests cannot toggle mock mode at
runtime — this prevents production traffic from silently receiving
fabricated corrections.
"""

import base64
import json
from pathlib import Path
import tempfile
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.dependencies import get_correction_engine
from app.schemas.correction import (
    BatchCorrectionRequest,
    BatchCorrectionResponse,
    CorrectionRequest,
    CorrectionResponse,
    DocumentImageCorrectionResponse,
)
from src.correction.inference import CorrectionEngine
from src.integration.pipeline import IntegrationPipeline

router = APIRouter(prefix="/correct", tags=["correction"])


def _assert_engine_ready(engine: CorrectionEngine) -> None:
    """Raises HTTP 503 if the engine cannot serve real traffic."""
    if not engine.mock_mode and engine.model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model not loaded. The server started but the correction "
                "model is not available. Check /health for details."
            ),
        )


@router.post("", response_model=CorrectionResponse)
def correct_text(
    request: CorrectionRequest,
    engine: CorrectionEngine = Depends(get_correction_engine),
):
    """
    Correct a single text input.

    In production mode the real model is used. In mock mode (server started
    with CORRECTION_MOCK_MODE=true) a deterministic mock correction is
    returned. The per-request `mock_mode` field is ignored for safety —
    mock behavior is controlled only at the server level.
    """
    _assert_engine_ready(engine)

    try:
        result = engine.correct(request.model_dump(exclude={"mock_mode"}))
        return result
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch", response_model=BatchCorrectionResponse)
def correct_batch(
    request: BatchCorrectionRequest,
    engine: CorrectionEngine = Depends(get_correction_engine),
):
    """
    Correct a batch of text inputs (maximum 50).

    Uses the same shared engine instance — the model is NOT reloaded
    for each item. Mock mode is controlled at the server level.
    """
    if len(request.requests) > 50:
        raise HTTPException(
            status_code=400,
            detail="Batch size exceeds limit of 50.",
        )

    _assert_engine_ready(engine)

    responses = []
    for req in request.requests:
        try:
            result = engine.correct(req.model_dump(exclude={"mock_mode"}))
            responses.append(result)
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e))

    return {"responses": responses}


@router.post("/document-image", response_model=DocumentImageCorrectionResponse)
async def correct_document_image(
    image: UploadFile = File(...),
    ocr_payload: str = Form(...),
    domain_payload: Optional[str] = Form(None),
    page_number: int = Form(1),
    engine: CorrectionEngine = Depends(get_correction_engine),
):
    """
    Run end-to-end OCR correction + image rendering on an uploaded document image.

    Accepts an image upload plus JSON-encoded ``ocr_payload`` and optional
    ``domain_payload``. Preserves ``CORRECTION_MOCK_MODE`` and ``is_baseline``.
    """
    _assert_engine_ready(engine)

    try:
        raw_ocr = json.loads(ocr_payload)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid ocr_payload JSON: {exc}") from exc

    raw_domain = None
    if domain_payload is not None and domain_payload.strip():
        try:
            raw_domain = json.loads(domain_payload)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid domain_payload JSON: {exc}") from exc

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    suffix = Path(image.filename or "document.png").suffix or ".png"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        src_path = tmp_path / f"input{suffix}"
        out_path = tmp_path / "rendered.png"
        src_path.write_bytes(image_bytes)

        pipeline = IntegrationPipeline(engine)
        try:
            corrected_doc, rendered_path = pipeline.process_document(
                raw_ocr_data=raw_ocr,
                raw_domain_data=raw_domain,
                image_path=src_path,
                output_image_path=out_path,
                page_number=page_number,
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        rendered_b64 = base64.b64encode(rendered_path.read_bytes()).decode("ascii")

    return DocumentImageCorrectionResponse(
        corrected_document=corrected_doc,
        rendered_image_base64=rendered_b64,
        rendered_image_mime="image/png",
        is_baseline=engine.is_baseline,
        mock_mode=engine.mock_mode,
    )
