import sys
import os
import subprocess
from pathlib import Path
import cv2
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.gui.score as score
import src.gui.crop as crop

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "test_output"
OUTPUT_DIR.mkdir(exist_ok=True)

@pytest.fixture
def test_image(tmp_path):
    image = np.random.randint(0, 256, (300, 400, 3), dtype=np.uint8)
    path = tmp_path / "test.jpg"
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    path.write_bytes(encoded.tobytes())
    return path

def read_test_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def test_sharpness_score(test_image):
    image = read_test_image(test_image)
    raw, result = score.calculate_sharpness(image)
    assert raw >= 0
    assert 0 <= result <= 100

def test_exposure_score(test_image):
    image = read_test_image(test_image)
    raw, result = score.calculate_exposure(image)
    assert "mean_brightness" in raw
    assert "dark_ratio" in raw
    assert "bright_ratio" in raw
    assert 0 <= result <= 100

def test_color_score(test_image):
    image = read_test_image(test_image)
    raw, result = score.calculate_color(image)
    assert 0 <= raw <= 1
    assert 0 <= result <= 100

def test_total_score_full_dim():
    scores = {
        "sharpness": 80,
        "exposure": 90,
        "color": 70,
        "aesthetic": 85,
        "composition": 75
    }
    total, eff_w = score.calculate_total_score(scores)
    assert total == pytest.approx(80.50)

def test_total_score_missing_aesthetic():
    scores = {
        "sharpness": 80,
        "exposure": 90,
        "color": 70,
        "aesthetic": None,
        "composition": 75
    }
    total, eff_w = score.calculate_total_score(scores)
    assert total == pytest.approx(79.375)
    assert eff_w["aesthetic"] == 0.0

def test_total_score_all_none():
    scores = {
        "sharpness": None,
        "exposure": None,
        "color": None,
        "aesthetic": None,
        "composition": None
    }
    total, _ = score.calculate_total_score(scores)
    assert total is None

def test_nima_failure(monkeypatch):
    def fake_load():
        raise RuntimeError("模拟NIMA加载失败")
    monkeypatch.setattr(score, "load_nima_model", fake_load)
    raw, result = score.calculate_aesthetic("fake.jpg")
    assert raw is None
    assert result is None

def test_score_image_missing_file():
    res = score.score_image("not_exist_image.jpg")
    assert res["status"] == "error"

def test_invalid_image(tmp_path):
    invalid_path = tmp_path / "bad.jpg"
    invalid_path.write_bytes(b"this is not image bytes")
    res = score.score_image(str(invalid_path))
    assert res["status"] in ("error","partial")

def test_score_image_normal_case(test_image, monkeypatch):
    def fake_aesthetic(path):
        return 7.5, 72.22
    monkeypatch.setattr(score, "calculate_aesthetic", fake_aesthetic)
    comp_info = {"subject_coverage":0.8, "saliency_retention":0.75}
    result = score.score_image(
        str(test_image),
        image_id="test01",
        composition_info=comp_info
    )
    assert result["schema_version"] == "1.0"
    data = result["data"]
    assert data is not None
    assert data["image_id"] == "test01"
    assert 0 <= data["sharpness_score"] <= 100
    assert 0 <= data["exposure_score"] <=100
    assert 0 <= data["color_score"] <=100
    assert data["aesthetic_score"] == pytest.approx(72.22)
    assert data["total_score"] is not None
    assert set(data["raw_scores"].keys()) == {"sharpness","exposure","color","aesthetic","composition"}

def test_crop_candidate_data_adapt():
    """单元测试：校验crop输出字段送入score构图计算逻辑，不调用真实crop IO"""
    mock_candidate_from_crop = {
        "group_id": "unit_test_group",
        "image_id": "unit_test_001",
        "image_path": "img.jpg",
        "crop_id": 1,
        "box":[10,20,300,240],
        "image_width":400,
        "image_height":300,
        "crop_path": "outputs/xxx/crop.png",
        "is_original": False,
        "subject_coverage":0.92,
        "saliency_retention":0.82
    }
    sub_cov = mock_candidate_from_crop["subject_coverage"]
    sal_ret = mock_candidate_from_crop["saliency_retention"]

    raw_comp, comp_score = score.calculate_composition(sub_cov, sal_ret)
    assert raw_comp["subject_coverage"] == 0.92
    assert raw_comp["saliency_retention"] == 0.82
    assert comp_score == pytest.approx(87.0)

    raw_none, score_none = score.calculate_composition(None, None)
    assert raw_none is None
    assert score_none is None

    five_dim_keys = {"sharpness", "exposure", "color", "aesthetic", "composition"}
    assert set(score.WEIGHTS.keys()) == five_dim_keys


def test_composition_offset_penalty():
    """测试升级构图模块：主体偏移带来失衡扣分逻辑"""
    # 主体完全居中，几乎不扣分
    raw1, score1 = score.calculate_composition(
        subject_coverage=0.9,
        saliency_retention=0.9,
        crop_box=[0,0,200,200],
        subject_box=[80,80,120,120]
    )
    assert raw1["offset_penalty"] is not None
    assert score1 == pytest.approx(90.0)

    # 主体严重偏向边缘，触发较大失衡惩罚
    raw2, score2 = score.calculate_composition(
        subject_coverage=0.9,
        saliency_retention=0.9,
        crop_box=[0,0,200,200],
        subject_box=[160,160,190,190]
    )
    assert raw2["offset_penalty"] > 20
    assert score2 < 75

    # 无subject_box，退化成旧逻辑，offset_penalty=None
    raw3, score3 = score.calculate_composition(0.9,0.9, crop_box=[0,0,200,200], subject_box=None)
    assert raw3["offset_penalty"] is None
    assert score3 == pytest.approx(90.0)


def run_testA_scoring():
    """
    业务链路：
    1. 在测试脚本内部做路径转换，把Windows反斜杠 \ → / 正斜杠，不修改crop、不修改score
    2. 调用crop.generate_candidates拿到candidate，内部携带subject_coverage,saliency_retention,box,metadata["subject_box"]
    3. candidate直接传入score.score_candidate，完整5维度打分（含新增主体偏移失衡扣分的构图分）
    输出：test_output/score_testA_result.json
    """
    import json
    print("\n开始处理 testA 数据集真实图片")
    testA_root = Path(__file__).resolve().parents[1] / "testA"
    output_file = OUTPUT_DIR / "score_testA_result.json"
    out_records = []
    if not testA_root.exists():
        print(f"警告：testA目录不存在 {testA_root}")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(out_records, f, ensure_ascii=False, indent=2)
        return

    sub_dirs = sorted([d for d in testA_root.glob("A*") if d.is_dir()])
    print(f"检测组别数量：{len(sub_dirs)}")

    crop_config = {
        "mode":"best_overall",
        "runtime":{"run_id":"testA_crop_run"}
    }
    score_config = {
        "score":{
            "weights": score.WEIGHTS,
            "normalization_id": score.NORMALIZATION_ID,
            "scoring_profile_id": score.SCORING_PROFILE_ID
        }
    }

    for subdir in sub_dirs:
        print(f"\n>> 处理组别：{subdir.name}")
        img_paths = list(subdir.glob("*.jpg")) + list(subdir.glob("*.jpeg")) + list(subdir.glob("*.png"))
        img_paths = sorted(img_paths)
        if len(img_paths) == 0:
            print(f"组别 {subdir.name} 没有图片，跳过")
            continue
        for img_p in img_paths:
            print(f"  处理图片：{img_p.name}")
            # 脚本内本地转换，把Windows \替换为 /，满足crop入参校验
            rel_path_obj = img_p.relative_to(Path(__file__).resolve().parents[1])
            rel_posix_path = str(rel_path_obj).replace("\\", "/")

            image_id = f"{subdir.name}_{img_p.stem}"
            group_id = subdir.name
            crop_ret = crop.generate_candidates(rel_posix_path, image_id, crop_config, group_id=group_id)

            record_item = {
                "group_tag":subdir.name,
                "image_id":image_id,
                "image_rel_path_posix": rel_posix_path,
                "crop_output":crop_ret,
                "candidates_scored":[]
            }
            # crop返回ok/partial都处理，即使人脸模型缺失，data依然携带candidates
            if crop_ret["status"] in ("ok","partial") and crop_ret["data"] is not None:
                candidate_list = crop_ret["data"]["candidates"]
                for cand in candidate_list:
                    # cand自带box、metadata["subject_box"]，score内部自动计算主体偏移失衡扣分
                    score_res = score.score_candidate(cand, score_config)
                    record_item["candidates_scored"].append(score_res)
            out_records.append(record_item)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(out_records, f, ensure_ascii=False, indent=2)
    print(f"\n全部处理完成，图片总数 {len(out_records)}")
    print(f"输出文件路径：{output_file}")


if __name__ == "__main__":
    ret = subprocess.run([sys.executable, "-m", "pytest", __file__, "-v"])
    print(f"\npytest单元测试返回码 {ret.returncode}")
    if ret.returncode == 0:
        run_testA_scoring()
    else:
        print("单元测试失败，跳过testA数据集打分")
