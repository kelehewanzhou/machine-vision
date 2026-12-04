"""仅用本地模拟 HTTP 响应验证双图请求格式，不调用真实 API。"""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from src import vlm_eval

class FakeResponse:
    def __init__(self, obj):
        self.data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, n=-1): return self.data

class TestAPIRequest(unittest.TestCase):
    def test_sends_two_image_data_urls(self):
        with tempfile.TemporaryDirectory() as d:
            pa, pb = Path(d) / "a.png", Path(d) / "b.png"
            Image.new("RGB", (60, 50), "red").save(pa)
            Image.new("RGB", (50, 60), "blue").save(pb)
            config = {"vlm": {"model_id": "openai/gpt-5.4-nano", "timeout_seconds": 30,
                              "backend_options": {"endpoint_env": "PHOTO_VLM_ENDPOINT", "api_key_env": "PHOTO_VLM_API_KEY"}}}
            captured = {}
            def fake_urlopen(req, timeout):
                captured["body"] = json.loads(req.data)
                captured["timeout"] = timeout
                return FakeResponse({"choices": [{"message": {"content": '{"preferred":"b","confidence":0.84,"reason":"B构图更好"}'}}]})
            with patch.dict(os.environ, {"PHOTO_VLM_API_KEY": "unit-test-key",
                                              "PHOTO_VLM_ENDPOINT": "https://gen.pollinations.ai/v1/chat/completions"}):
                with patch.object(vlm_eval.urlrequest, "urlopen", side_effect=fake_urlopen):
                    raw = vlm_eval._invoke_model(pa,pb,"system","user",config)
            self.assertEqual(json.loads(raw)["preferred"], "b")
            parts = captured["body"]["messages"][1]["content"]
            images = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
            self.assertEqual(len(images), 2)
            self.assertTrue(all(p.startswith("data:image/jpeg;base64,") for p in images))
            self.assertEqual(captured["timeout"], 30)

if __name__ == "__main__": unittest.main()
