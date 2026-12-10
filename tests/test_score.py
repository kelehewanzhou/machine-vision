
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# =========================
# 路径配置
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

import src.score as score



# =========================
# 测试图片
# =========================

@pytest.fixture
def test_image(tmp_path):
    """生成一张随机测试图片。"""

    image = np.random.randint(
        0,
        256,
        (300, 400, 3),
        dtype=np.uint8
    )

    path = tmp_path / "test.jpg"

    success, encoded = cv2.imencode(
        ".jpg",
        image
    )

    assert success

    path.write_bytes(encoded.tobytes())

    return path


def read_test_image(path):
    """读取测试图片。"""

    data = np.fromfile(
        str(path),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )

    assert image is not None

    return image


# =========================
# 一、清晰度评分测试
# =========================

def test_sharpness_score(test_image):

    image = read_test_image(test_image)

    raw, result = score.calculate_sharpness(image)

    assert raw >= 0
    assert 0 <= result <= 100


# =========================
# 二、曝光评分测试
# =========================

def test_exposure_score(test_image):

    image = read_test_image(test_image)

    raw, result = score.calculate_exposure(image)

    assert "mean_brightness" in raw
    assert "dark_ratio" in raw
    assert "bright_ratio" in raw

    assert 0 <= result <= 100


# =========================
# 三、色彩评分测试
# =========================

def test_color_score(test_image):

    image = read_test_image(test_image)

    raw, result = score.calculate_color(image)

    assert 0 <= raw <= 1
    assert 0 <= result <= 100


def test_color_low_saturation_black_white():
    """测试新版色彩评分对黑白、低饱和度图片的保护。"""

    img_gray = np.zeros(
        (200, 200, 3),
        dtype=np.uint8
    )

    img_gray[:] = 120

    raw_sat, color_score = score.calculate_color(
        img_gray
    )

    assert raw_sat == pytest.approx(0.0)
    assert color_score == pytest.approx(90.0)


def test_color_over_saturation():
    """测试高饱和度图片的评分结果。"""

    img = np.zeros(
        (200, 200, 3),
        dtype=np.uint8
    )

    # 构造高饱和度红色图片
    img[:, :] = [0, 0, 255]

    raw_sat, color_score = score.calculate_color(
        img
    )

    assert raw_sat == pytest.approx(1.0)
    assert 0 <= color_score <= 100


# =========================
# 四、综合权重计算测试
# =========================

def test_total_score_full_dim():

    scores = {
        "sharpness": 80,
        "exposure": 90,
        "color": 70,
        "aesthetic": 85,
        "composition": 75
    }

    total, eff_w = score.calculate_total_score(
        scores
    )

    assert total == pytest.approx(80.50)

    assert sum(eff_w.values()) == pytest.approx(1.0)


def test_total_score_missing_aesthetic():

    scores = {
        "sharpness": 80,
        "exposure": 90,
        "color": 70,
        "aesthetic": None,
        "composition": 75
    }

    total, eff_w = score.calculate_total_score(
        scores
    )

    assert total == pytest.approx(79.375)

    assert eff_w["aesthetic"] == 0.0

    assert sum(eff_w.values()) == pytest.approx(1.0)


def test_total_score_all_none():

    scores = {
        "sharpness": None,
        "exposure": None,
        "color": None,
        "aesthetic": None,
        "composition": None
    }

    total, eff_w = score.calculate_total_score(
        scores
    )

    assert total is None


def test_total_score_invalid_weight():

    scores = {
        "sharpness": 80,
        "exposure": 90,
        "color": 70,
        "aesthetic": 85,
        "composition": 75
    }

    invalid_weights = {
        "sharpness": 0.25,
        "exposure": 0.20,
        "color": 0.15,
        "aesthetic": 0.20,
        "composition": True
    }

    with pytest.raises(ValueError):
        score.calculate_total_score(
            scores,
            invalid_weights
        )


# =========================
# 五、NIMA异常处理测试
# =========================

def test_nima_failure(monkeypatch):

    def fake_load():
        raise RuntimeError(
            "模拟NIMA加载失败"
        )

    monkeypatch.setattr(
        score,
        "load_nima_model",
        fake_load
    )

    raw, result = score.calculate_aesthetic(
        "fake.jpg"
    )

    assert raw is None
    assert result is None


# =========================
# 六、图片输入异常测试
# =========================

def test_score_image_missing_file():

    res = score.score_image(
        "not_exist_image.jpg"
    )

    assert res["status"] == "error"


def test_invalid_image(tmp_path):

    invalid_path = tmp_path / "bad.jpg"

    invalid_path.write_bytes(
        b"this is not image bytes"
    )

    res = score.score_image(
        str(invalid_path)
    )

    assert res["status"] == "error"


# =========================
# 七、正常评分流程测试
# =========================

def test_score_image_normal_case(
    test_image,
    monkeypatch
):

    def fake_aesthetic(path):
        return 7.5, 72.22

    monkeypatch.setattr(
        score,
        "calculate_aesthetic",
        fake_aesthetic
    )

    comp_info = {
        "subject_coverage": 0.8,
        "saliency_retention": 0.75,

        "box": [
            0,
            0,
            400,
            300
        ],

        "metadata": {
            "subject_box": [
                50,
                50,
                200,
                150
            ],
            "subject_method": "face"
        }
    }

    result = score.score_image(
        str(test_image),
        image_id="test01",
        composition_info=comp_info
    )

    assert result["schema_version"] == "1.0"

    assert result["status"] in (
        "ok",
        "partial"
    )

    data = result["data"]

    assert data is not None

    assert data["image_id"] == "test01"

    assert 0 <= data["sharpness_score"] <= 100
    assert 0 <= data["exposure_score"] <= 100
    assert 0 <= data["color_score"] <= 100

    assert data["aesthetic_score"] == pytest.approx(72.22)

    assert data["composition_score"] is not None

    assert data["total_score"] is not None

    assert set(data["raw_scores"].keys()) == {
        "sharpness",
        "exposure",
        "color",
        "aesthetic",
        "composition"
    }


# =========================
# 八、crop接口适配测试
# =========================

def test_crop_candidate_data_adapt():
    """
    测试crop输出字段能否正确传入构图评分模块。
    不执行真实图片裁剪。
    """

    mock_candidate_from_crop = {
        "group_id": "unit_test_group",
        "image_id": "unit_test_001",
        "crop_id": 1,

        "image_path": "img.jpg",

        "box": [
            10,
            20,
            300,
            240
        ],

        "image_width": 400,
        "image_height": 300,

        "crop_path": "outputs/xxx/crop.png",

        "is_original": False,

        "subject_coverage": 0.92,
        "saliency_retention": 0.82,

        "metadata": {
            "subject_box": [
                50,
                60,
                180,
                200
            ],
            "subject_method": "face"
        }
    }

    raw_comp, comp_score = score.calculate_composition(
        subject_coverage=mock_candidate_from_crop["subject_coverage"],
        saliency_retention=mock_candidate_from_crop["saliency_retention"],
        crop_box=mock_candidate_from_crop["box"],
        subject_box=mock_candidate_from_crop["metadata"]["subject_box"],
        subject_method=mock_candidate_from_crop["metadata"]["subject_method"]
    )

    assert raw_comp["subject_coverage"] == pytest.approx(0.92)

    assert raw_comp["saliency_retention"] == pytest.approx(0.82)

    assert raw_comp["subject_method"] == "face"

    expect_base = (
        0.92 * 0.55
        + 0.82 * 0.45
    ) * 100

    assert raw_comp["base_score"] == pytest.approx(
        expect_base,
        abs=1e-4
    )

    assert raw_comp["position_score"] is not None

    assert 0 <= comp_score <= 100

    # 没有主体信息时，构图评分不可用
    raw_none, score_none = score.calculate_composition(
        None,
        None
    )

    assert raw_none is None
    assert score_none is None

    # 五维评分字段检查
    five_dim_keys = {
        "sharpness",
        "exposure",
        "color",
        "aesthetic",
        "composition"
    }

    assert set(score.WEIGHTS.keys()) == five_dim_keys


# =========================
# 九、新版构图位置评分测试
# =========================

def test_composition_anchor_position():
    """
    测试新版构图评分：
    1. 主体位于中心位置；
    2. 主体位于画面角落；
    3. 主体超出裁剪画面；
    4. 没有主体框。
    """

    # case1：主体位于画面中心
    raw1, score1 = score.calculate_composition(
        subject_coverage=0.9,
        saliency_retention=0.9,
        crop_box=[
            0,
            0,
            200,
            200
        ],
        subject_box=[
            80,
            80,
            120,
            120
        ],
        subject_method="face"
    )

    assert raw1["subject_method"] == "face"

    assert raw1["base_score"] == pytest.approx(90.0)

    assert raw1["position_score"] == pytest.approx(100.0)

    assert raw1["normalized_position"] is not None

    assert score1 == pytest.approx(92.0)


    # case2：主体位于画面右下角
    raw2, score2 = score.calculate_composition(
        subject_coverage=0.9,
        saliency_retention=0.9,
        crop_box=[
            0,
            0,
            200,
            200
        ],
        subject_box=[
            192,
            192,
            198,
            198
        ],
        subject_method="saliency"
    )

    assert raw2["subject_method"] == "saliency"

    assert raw2["position_score"] < 75

    # 角落主体的最终得分低于中心主体
    assert score2 < score1

    assert 0 <= score2 <= 100


    # case3：主体中心位于裁剪画面外
    raw3, score3 = score.calculate_composition(
        subject_coverage=0.9,
        saliency_retention=0.9,
        crop_box=[
            0,
            0,
            200,
            200
        ],
        subject_box=[
            210,
            210,
            240,
            240
        ],
        subject_method="saliency"
    )

    assert raw3["position_score"] is None

    assert score3 == pytest.approx(90.0)


    # case4：没有主体框
    raw4, score4 = score.calculate_composition(
        subject_coverage=0.9,
        saliency_retention=0.9,
        crop_box=[
            0,
            0,
            200,
            200
        ],
        subject_box=None
    )

    assert raw4["position_score"] is None

    assert score4 == pytest.approx(90.0)


# =========================
# 十、构图输入异常测试
# =========================

def test_composition_invalid_coverage():

    with pytest.raises(ValueError):
        score.calculate_composition(
            subject_coverage=1.5,
            saliency_retention=0.8
        )


def test_composition_invalid_box():

    with pytest.raises(ValueError):
        score.calculate_composition(
            subject_coverage=0.9,
            saliency_retention=0.8,
            crop_box=[0, 0, 200],
            subject_box=[50, 50, 100, 100]
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
