import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import segmentation as seg
from app.main import app, get_client
from fakes import FakeClient, final_proposal


@pytest.fixture
def api():
    return TestClient(app)


@pytest.fixture
def image_id(api):
    return api.post("/api/images/sample").json()["id"]


def test_png(api, image_id):
    r = api.get(f"/api/images/{image_id}.png")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


def test_segment_returns_decodable_labels(api, image_id):
    r = api.post(f"/api/images/{image_id}/segment", json=seg.DEFAULT_PARAMS.model_dump()).json()
    labels = np.frombuffer(base64.b64decode(r["labels_b64"]), dtype="<u2").reshape(r["height"], r["width"])
    assert labels.max() == r["metrics"]["object_count"]


def test_segment_rejects_bad_params(api, image_id):
    r = api.post(f"/api/images/{image_id}/segment", json={**seg.DEFAULT_PARAMS.model_dump(), "block_size": 2})
    assert r.status_code == 422


def test_unknown_image(api):
    assert api.get("/api/images/nope/stats").status_code == 404


def test_upload(api):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(seg.synthetic_nuclei()).save(buf, format="PNG")
    r = api.post("/api/images", files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200 and r.json()["width"] == 256


def test_agent_endpoint_only_proposes(api, image_id):
    app.dependency_overrides[get_client] = lambda: FakeClient([final_proposal()])
    try:
        r = api.post(f"/api/images/{image_id}/agent", json={"goal": ""})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 200
    assert r.json()["proposal"]["params"]["method"] == "watershed"
