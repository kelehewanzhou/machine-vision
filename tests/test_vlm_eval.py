"""不联网、不要 API Key 的接口单元测试；使用明确标注的固定假响应。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import vlm_eval
from src.contracts import validate_comparison


class TestVLMInterface(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=vlm_eval.PROJECT_ROOT)
        self.folder = Path(self.tmp.name)
        relative = self.folder.relative_to(vlm_eval.PROJECT_ROOT).as_posix()
        self.paths = []
        for name in ("A", "B"):
            p = self.folder / (name + ".png")
            # 这里是接口单元测试的占位文件；不会传给真实模型推理。
            p.write_bytes(b"PNG unit test placeholder")
            self.paths.append(relative + "/" + name + ".png")
        self.a, self.b = [self._candidate("scene1", name, path) for name, path in zip(("A", "B"), self.paths)]
        self.config = {"schema_version": "1.0", "vlm": {"enabled": True,
                       "model_id": "unit-test-not-a-real-model", "prompt_id": "pairwise_v1",
                       "timeout_seconds": 30, "max_retries": 2}}

    def tearDown(self):
        self.tmp.cleanup()

    def _candidate(self, group, name, path):
        return {"group_id": group, "image_id": name, "image_path": path,
                "crop_id": 0, "box": [0, 0, 100, 100],
                "image_width": 100, "image_height": 100,
                "crop_path": path, "is_original": True,
                "subject_coverage": None, "saliency_retention": None}

    def test_unconnected_model_returns_honest_error(self):
        result = vlm_eval.compare_images(self.a, self.b, vlm_eval.DEFAULT_PAIR_PROMPT, self.config)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["errors"][0]["code"], "MODEL_UNAVAILABLE")
        self.assertIsNone(result["data"])
        validate_comparison(result, "scene1")

    def test_known_mock_response_roundtrip(self):
        with patch.object(vlm_eval, "_invoke_model", return_value='{"preferred":"b","confidence":0.91,"reason":"B构图更完整"}'):
            result = vlm_eval.compare_images(self.a, self.b, vlm_eval.DEFAULT_PAIR_PROMPT, self.config)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["data"]["preferred"], "b")
        self.assertEqual(result["data"]["attempts"], 1)
        validate_comparison(result, "scene1")

    def test_invalid_json_or_confidence_does_not_fake_success(self):
        for bad in ("not-json", '{"preferred":"A","confidence":0.8,"reason":"理由"}',
                    '{"preferred":"a","confidence":2,"reason":"理由"}'):
            with self.subTest(bad=bad), patch.object(vlm_eval, "_invoke_model", return_value=bad):
                result = vlm_eval.compare_images(self.a, self.b, "比较", self.config)
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["errors"][0]["code"], "INVALID_MODEL_RESPONSE")
                validate_comparison(result, "scene1")

    def test_timeout_retry_once(self):
        with patch.object(vlm_eval, "_invoke_model", side_effect=[vlm_eval.ModelTimeout("timeout"),
                           '{"preferred":"tie","confidence":0.6,"reason":"差异不明显"}']), \
             patch.object(vlm_eval.time, "sleep") as sleeper:
            result = vlm_eval.compare_images(self.a, self.b, "比较", self.config)
        self.assertEqual(result["data"]["attempts"], 2)
        sleeper.assert_called_once_with(1)
        validate_comparison(result, "scene1")

    def test_wrong_group_rejected(self):
        wrong = dict(self.b, group_id="scene2")
        result = vlm_eval.compare_images(self.a, wrong, "比较", self.config)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["errors"][0]["code"], "INVALID_INPUT")


if __name__ == "__main__":
    unittest.main()
