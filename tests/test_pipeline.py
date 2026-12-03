"""真实图像贯通测试；不下载模型、不连接外部服务。"""
from copy import deepcopy
import base64
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile
import threading
from uuid import uuid4
from urllib.error import HTTPError

import numpy as np
from PIL import Image
import pytest

from src import pipeline, score, vlm_eval
from src.contracts import validate_scored_candidate
from src.gui.support import (annotated_image, build_report, csv_text, import_images,
                             validate_display_result, write_json)


@pytest.fixture
def scene():
    output_root = pipeline.PROJECT_ROOT / "outputs"
    output_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pipeline_test_", dir=output_root) as temporary:
        folder = Path(temporary)
        image = np.full((240, 320, 3), 128, dtype=np.uint8)
        image[70:170, 100:220] = np.random.default_rng(42).integers(0, 256, (100, 120, 3), dtype=np.uint8)
        Image.fromarray(image).save(folder / "clear.png")
        Image.fromarray(np.full_like(image, 20)).save(folder / "dark.png")
        records = [{"group_id": "test_scene", "image_id": name,
                    "image_path": (folder / f"{name}.png").relative_to(pipeline.PROJECT_ROOT).as_posix()}
                   for name in ("clear", "dark")]
        runs = []

        def run(config=None, images=None, **kwargs):
            run_id = "test_pipeline_" + uuid4().hex
            runs.append(output_root / run_id)
            return pipeline.select_scene("test_scene", records if images is None else images,
                                         config, run_id=run_id, **kwargs)

        yield folder, records, run
        for target in runs:
            assert target.resolve().is_relative_to(output_root.resolve())
            if target.exists():
                shutil.rmtree(target)


@pytest.mark.parametrize("mode", ["best_original", "best_overall"])
def test_real_images_rank_and_export(scene, mode):
    folder, records, run = scene
    config = {"mode": mode}
    original = deepcopy(records)
    result = run(config)
    assert records == original and config == {"mode": mode}
    assert result["status"] == "partial"  # NIMA 主动关闭，缺失维度不伪造。
    data = result["data"]
    assert data["scene"]["selected_image_id"] == "clear"
    assert len(data["scene"]["ranking"]) == 2
    if mode == "best_overall":
        assert any(c["crop_id"] > 0 for c in data["scene"]["candidates"])
    for candidate in data["scene"]["candidates"]:
        validate_scored_candidate(candidate, "test_scene")
        assert candidate["aesthetic_score"] is None
        assert candidate["effective_weights"]["aesthetic"] == 0
    validate_display_result(result, records, mode)
    artifacts = data["artifacts"]
    saved = json.loads((pipeline.PROJECT_ROOT / artifacts["result_path"]).read_text(encoding="utf-8"))
    assert saved == result
    rows = [json.loads(line) for line in (pipeline.PROJECT_ROOT / artifacts["candidates_path"]).read_text(encoding="utf-8").splitlines()]
    assert {r["metadata"]["module"] for r in rows} == {"crop", "score"}
    assert (pipeline.PROJECT_ROOT / artifacts["comparisons_path"]).read_text() == ""
    items = [{"record": record, "filename": record["image_id"] + ".png",
              "external_image_id": record["image_id"]} for record in records]
    report = build_report(result, items, pipeline.load_config(config), False)
    write_json(folder / "report.json", report)
    csv_rows = list(csv.DictReader(io.StringIO(csv_text(report))))
    assert len(csv_rows) == len(data["scene"]["candidates"])
    selected = next(c for c in data["scene"]["candidates"]
                    if c["image_id"] == data["scene"]["selected_image_id"]
                    and c["crop_id"] == data["scene"]["selected_crop_id"])
    annotated_image(selected, False).save(folder / "best_box.png")
    assert Image.open(folder / "best_box.png").size == (320, 240)


def test_import_preserves_bytes_and_id_mapping(scene):
    folder, _, _ = scene
    # 在隔离目录验证外部文件导入、ID 映射和逐字节复制。
    imported = import_images([folder / "clear.png", folder / "dark.png"], "imported", set(),
                             lambda *args: None, threading.Event(), root=folder)
    assert not imported["errors"] and len(imported["items"]) == 2
    for item in imported["items"]:
        assert (folder / item["record"]["image_path"]).read_bytes() == Path(item["source_path"]).read_bytes()


def test_corrupt_image_keeps_other_photo(scene):
    folder, records, run = scene
    (folder / "dark.png").write_bytes(b"invalid PNG")
    result = run()
    assert result["status"] == "partial"
    assert len(result["data"]["scene"]["ranking"]) == 1
    assert {"IMAGE_DECODE_FAILED", "INSUFFICIENT_IMAGES"} <= {e["code"] for e in result["errors"]}
    lines = (pipeline.PROJECT_ROOT / result["data"]["artifacts"]["candidates_path"]).read_text(encoding="utf-8")
    assert any(r["status"] == "error" for r in map(json.loads, lines.splitlines()))


def test_all_images_fail(scene):
    folder, records, run = scene
    for record in records:
        (pipeline.PROJECT_ROOT / record["image_path"]).write_bytes(b"corrupt")
    result = run()
    assert result["status"] == "error" and result["data"] is None
    assert "NO_VALID_CANDIDATES" in {e["code"] for e in result["errors"]}


@pytest.mark.parametrize("config", [
    {"unknown": True}, {"rank": {"top_k": True}}, {"score": {"weights": {"color": -1}}},
    {"image": {"max_image_pixels": False}}, {"crop": {"backend_options": {"unknown": 1}}},
    {"score": {"normalization_id": "pending"}}, {"vlm": {"enabled": True}},
    {"vlm": {"max_retries": 3}}, {"score": {"aesthetic_enabled": "yes"}},
])
def test_invalid_config(scene, config):
    result = scene[2](config)
    assert result["status"] == "error" and result["data"] is None
    assert result["errors"][0]["code"] == "INVALID_CONFIG"


def test_insufficient_and_duplicate_input(scene):
    _, records, run = scene
    assert run(images=records[:1])["errors"][0]["code"] == "INSUFFICIENT_IMAGES"
    assert run(images=[records[0], records[0]])["errors"][0]["code"] == "DUPLICATE_ID"


def test_optional_models_never_called_when_disabled(scene, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled model was called")
    monkeypatch.setattr(score, "calculate_aesthetic", unexpected)
    monkeypatch.setattr(vlm_eval, "compare_images", unexpected)
    assert scene[2]()["data"] is not None


def test_vlm_candidate_projection_and_reranking(scene, monkeypatch):
    _, records, run = scene
    # 将有效分差设为 0，保证比较计划包含这一对；固定响应仅用于验证接口。
    monkeypatch.setattr(score, "calculate_sharpness", lambda image: (100.0, 80.0))
    monkeypatch.setattr(score, "calculate_exposure", lambda image: (100.0, 80.0))
    monkeypatch.setattr(score, "calculate_color", lambda image: (0.4, 80.0))
    monkeypatch.setattr(score, "calculate_composition", lambda *args, **kwargs: (80.0, 80.0))
    called = []

    def compare(a, b, prompt, config):
        vlm_eval._validate_candidate(a)
        vlm_eval._validate_candidate(b)
        called.append((a["image_id"], b["image_id"]))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(vlm_eval, "_invoke_model", lambda *args: {
                "preferred": "b", "confidence": 0.95, "reason": "固定单元测试响应"})
            return real_compare(a, b, prompt, config)

    real_compare = vlm_eval.compare_images
    monkeypatch.setattr(vlm_eval, "compare_images", compare)
    result = run({"vlm": {"enabled": True, "model_id": "test-model"}})
    assert called == [("clear", "dark")]
    assert result["data"]["scene"]["selected_image_id"] == "dark"
    assert result["data"]["scene"]["vlm_applied"] is True


def test_output_failure_never_claims_success(scene, monkeypatch):
    monkeypatch.setattr(pipeline, "_atomic", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
    result = scene[2]()
    assert result["status"] == "error" and result["data"] is None
    assert "OUTPUT_WRITE_FAILED" in {e["code"] for e in result["errors"]}


def test_cancellation(scene):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(pipeline.PipelineCancelled):
        scene[2](cancel=cancel)


def test_score_orientation_and_transparency(scene):
    folder, _, _ = scene
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (40, 20), "red").save(folder / "oriented.jpg", exif=exif)
    assert score.read_rgb(folder / "oriented.jpg").size == (20, 40)
    Image.new("RGBA", (40, 20), (0, 0, 0, 0)).save(folder / "transparent.png")
    assert np.all(np.asarray(score.read_rgb(folder / "transparent.png")) == 255)


def test_vlm_transport_encodes_two_actual_images(scene, monkeypatch):
    folder, _, _ = scene
    monkeypatch.setenv("PHOTO_VLM_ENDPOINT", "http://127.0.0.1:9999/v1/chat/completions")
    monkeypatch.setenv("PHOTO_VLM_API_KEY", "unit-test-key")
    captured = []
    raw = '{"preferred":"a","confidence":0.9,"reason":"测试响应"}'

    def urlopen(req, timeout):
        captured.append((req, timeout))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": raw}}]}).encode())

    monkeypatch.setattr(vlm_eval.request, "urlopen", urlopen)
    config = pipeline.load_config({"vlm": {"enabled": True, "model_id": "test-model"}})
    assert vlm_eval._invoke_model(folder / "clear.png", folder / "dark.png", "system", "pair", config) == raw
    req, timeout = captured[0]
    payload = json.loads(req.data)
    assert timeout == 30 and payload["model"] == "test-model"
    assert req.get_header("Authorization") == "Bearer unit-test-key"
    images = payload["messages"][1]["content"][1:]
    assert len(images) == 2
    for item in images:
        encoded = item["image_url"]["url"].split(",", 1)[1]
        assert Image.open(io.BytesIO(base64.b64decode(encoded))).size == (320, 240)


@pytest.mark.parametrize("status,exception", [
    (429, vlm_eval.RateLimited), (504, vlm_eval.ModelTimeout),
    (503, vlm_eval.ServiceUnavailable), (401, vlm_eval.ModelUnavailable),
    (400, vlm_eval.InferenceFailed),
])
def test_vlm_transport_http_failures(scene, monkeypatch, status, exception):
    folder, _, _ = scene
    monkeypatch.setenv("PHOTO_VLM_ENDPOINT", "http://127.0.0.1:9999/v1/chat/completions")

    def fail(*args, **kwargs):
        raise HTTPError("http://127.0.0.1", status, "test", {}, None)

    monkeypatch.setattr(vlm_eval.request, "urlopen", fail)
    with pytest.raises(exception):
        vlm_eval._invoke_model(folder / "clear.png", folder / "dark.png", "system", "pair",
                               {"vlm": {"model_id": "test-model"}})
