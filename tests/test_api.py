"""
API endpoint tests for correction and model info routes.

All tests run with CORRECTION_MOCK_MODE=true so no real model is needed.
"""

import os
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import reset_engine


@pytest.fixture(autouse=True)
def _clean_engine():
    """Reset the singleton engine before each test."""
    reset_engine()
    os.environ["CORRECTION_MOCK_MODE"] = "true"
    yield
    reset_engine()
    os.environ.pop("CORRECTION_MOCK_MODE", None)


@pytest.fixture
def client():
    """Create a fresh TestClient with lifespan."""
    from app.api.main import app
    with TestClient(app) as c:
        yield c


# ── /model/info ──────────────────────────────────────────────────────

def test_model_info(client):
    """Model info endpoint returns expected fields."""
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "model_id" in data
    assert "device" in data
    assert "loaded" in data
    assert "mock_mode" in data
    assert "baseline" in data
    assert data["mock_mode"] is True


def test_model_info_baseline_flag(client):
    """Model info correctly flags the baseline model."""
    response = client.get("/model/info")
    data = response.json()
    # Default config uses gemma, so baseline should be True
    assert data["baseline"] is True
    assert "baseline" in data["note"].lower()


# ── POST /correct ────────────────────────────────────────────────────

def test_correct_mock(client):
    """Correction endpoint returns structured output in mock mode."""
    req = {
        "text": "teh cat",
        "language": "en",
        "domain": "general",
    }
    response = client.post("/correct", json=req)
    assert response.status_code == 200
    data = response.json()
    assert "the cat" in data["corrected_text"]
    assert "changes" in data
    assert "metadata" in data
    assert data["metadata"]["language"] == "en"


def test_correct_empty_text(client):
    """Correction handles empty text gracefully."""
    req = {"text": "", "language": "en", "domain": "general"}
    response = client.post("/correct", json=req)
    assert response.status_code == 200
    data = response.json()
    assert data["corrected_text"] == ""


def test_correct_hindi_text(client):
    """Correction handles Hindi text input."""
    req = {"text": "यह एक परीक्षण है", "language": "hi", "domain": "general"}
    response = client.post("/correct", json=req)
    assert response.status_code == 200
    data = response.json()
    assert data["metadata"]["language"] == "hi"


# ── POST /correct/batch ─────────────────────────────────────────────

def test_correct_batch_mock(client):
    """Batch correction returns structured output for multiple inputs."""
    req = {
        "requests": [
            {"text": "teh cat", "language": "en", "domain": "general"},
            {"text": "he have", "language": "en", "domain": "general"},
        ]
    }
    response = client.post("/correct/batch", json=req)
    assert response.status_code == 200
    data = response.json()
    assert len(data["responses"]) == 2
    assert "the cat" in data["responses"][0]["corrected_text"]


def test_batch_exceeds_limit(client):
    """Batch endpoint rejects requests exceeding the 50-item limit."""
    req = {
        "requests": [
            {"text": f"text {i}", "language": "en", "domain": "general"}
            for i in range(51)
        ]
    }
    response = client.post("/correct/batch", json=req)
    assert response.status_code == 400
    assert "limit" in response.json()["detail"].lower()


# ── Schema validation ───────────────────────────────────────────────

def test_correct_missing_text(client):
    """Correction endpoint requires the 'text' field."""
    response = client.post("/correct", json={"language": "en"})
    assert response.status_code == 422  # Pydantic validation error


# ── POST /correct/document-image ────────────────────────────────────


def test_correct_document_image_mock(client):
    """Document-image endpoint corrects OCR blocks, renders image, and preserves baseline/mock flags."""
    import base64
    import io
    import json
    import numpy as np
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (360, 140), color=(250, 248, 240))
    draw = ImageDraw.Draw(img)
    draw.text((20, 25), "teh receipt", fill=(15, 15, 15))
    draw.text((20, 85), "total 100", fill=(15, 15, 15))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    ocr_payload = {
        "document_id": "api_img_doc",
        "pages": [
            {
                "page_number": 1,
                "blocks": [
                    {"block_id": "b1", "text": "teh receipt", "bbox": [15, 18, 200, 55], "confidence": 0.91},
                    {"block_id": "b2", "text": "total 100", "bbox": [15, 78, 180, 115], "confidence": 0.97},
                ],
            }
        ],
    }
    domain_payload = {"domain": "receipts", "confidence": 0.93}

    response = client.post(
        "/correct/document-image",
        files={"image": ("receipt.png", buf, "image/png")},
        data={
            "ocr_payload": json.dumps(ocr_payload),
            "domain_payload": json.dumps(domain_payload),
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["mock_mode"] is True
    assert data["is_baseline"] is True
    assert data["rendered_image_mime"] == "image/png"

    blocks = data["corrected_document"]["pages"][0]["blocks"]
    assert "the receipt" in blocks[0]["corrected_text"]
    assert blocks[0]["language"] == "en"
    assert blocks[0]["domain"] == "receipts"

    rendered_bytes = base64.b64decode(data["rendered_image_base64"])
    after = np.array(Image.open(io.BytesIO(rendered_bytes)).convert("RGB"))
    before = np.array(img)
    assert not np.array_equal(before[18:55, 15:200], after[18:55, 15:200])
    assert np.array_equal(before[78:115, 15:180], after[78:115, 15:180])


def test_correct_document_image_invalid_json(client):
    """Invalid ocr_payload JSON returns HTTP 400."""
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (60, 60), color=(255, 255, 255)).save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/correct/document-image",
        files={"image": ("doc.png", buf, "image/png")},
        data={"ocr_payload": "{not-valid-json"},
    )
    assert response.status_code == 400
    assert "ocr_payload" in response.json()["detail"]
