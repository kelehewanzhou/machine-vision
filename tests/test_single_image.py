"""单图接口离线测试，不调用真实API。"""
import json
import os
from pathlib import Path
from unittest.mock import patch
import pytest
from PIL import Image
from src import vlm_eval

CONFIG = {
    "schema_version": "1.0",
    "vlm": {"enabled": True, "model_id": "openai/gpt-5.4-nano",
            "prompt_id": "pairwise_v1", "timeout_seconds": 30, "max_retries": 0,
            "backend_options": {"endpoint_env": "PHOTO_VLM_ENDPOINT", "api_key_env": "PHOTO_VLM_API_KEY"}}
}
VALID_JSON = json.dumps({
    "subject": "海岸", "composition": "三分法", "lighting_color": "蓝色调",
    "strengths": ["层次丰富"], "weaknesses": [], "suggestion": "保留",
    "confidence": 0.8
}, ensure_ascii=False)

class FakeResponse:
    def __init__(self, body): self.body = json.dumps(body, ensure_ascii=False).encode()
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self, _=None): return self.body


def make_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm_eval, "PROJECT_ROOT", tmp_path)
    image = tmp_path / "photo.png"
    Image.new("RGB", (32, 32), color="blue").save(image)
    return {"group_id": "A01", "image_id": "img001", "image_path": "photo.png",
            "crop_path": "photo.png", "crop_id": 0, "box": [0, 0, 32, 32],
            "image_width": 32, "image_height": 32, "is_original": True,
            "subject_coverage": None, "saliency_retention": None}


def test_single_api_sends_exactly_one_image(tmp_path, monkeypatch):
    image = tmp_path / "test.png"
    Image.new("RGB", (32, 32), color="red").save(image)
    seen = {}
    def fake_urlopen(req, timeout):
        seen["body"] = json.loads(req.data)
        seen["timeout"] = timeout
        return FakeResponse({"choices": [{"message": {"content": VALID_JSON}}]})
    with patch.dict(os.environ, {"PHOTO_VLM_API_KEY": "fake-key", "PHOTO_VLM_ENDPOINT": "https://example.com/v1/chat/completions"}):
        with patch.object(vlm_eval.urlrequest, "urlopen", side_effect=fake_urlopen):
            raw = vlm_eval._invoke_single_model(image, "system", "user", CONFIG)
    assert json.loads(raw)["subject"] == "海岸"
    parts = seen["body"]["messages"][1]["content"]
    pictures = [p for p in parts if p["type"] == "image_url"]
    assert len(pictures) == 1
    assert pictures[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert seen["timeout"] == 30


def test_single_structured_result(tmp_path, monkeypatch):
    candidate = make_candidate(tmp_path, monkeypatch)
    with patch.object(vlm_eval, "_invoke_single_model", return_value=VALID_JSON):
        result = vlm_eval.understand_image(candidate, vlm_eval.SINGLE_IMAGE_PROMPT, CONFIG)
    assert result["status"] == "ok"
    assert result["data"]["subject"] == "海岸"
    assert result["data"]["image"]["image_id"] == "img001"
    assert result["data"]["confidence"] == .8


def test_single_rejects_bad_json(tmp_path, monkeypatch):
    candidate = make_candidate(tmp_path, monkeypatch)
    with patch.object(vlm_eval, "_invoke_single_model", return_value="not-json"):
        result = vlm_eval.understand_image(candidate, vlm_eval.SINGLE_IMAGE_PROMPT, CONFIG)
    assert result["status"] == "error"
    assert result["errors"][0]["code"] == "INVALID_MODEL_RESPONSE"


def test_single_unavailable(tmp_path, monkeypatch):
    candidate = make_candidate(tmp_path, monkeypatch)
    with patch.object(vlm_eval, "_invoke_single_model", side_effect=vlm_eval.ModelUnavailable("unavailable")):
        result = vlm_eval.understand_image(candidate, vlm_eval.SINGLE_IMAGE_PROMPT, CONFIG)
    assert result["status"] == "error"
    assert result["errors"][0]["code"] == "MODEL_UNAVAILABLE"
