import os
import time
import cv2
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# 默认五维权重，正式运行以 config 传入的 score.weights 为准
WEIGHTS = {
    "sharpness": 0.25,
    "exposure": 0.20,
    "color": 0.15,
    "aesthetic": 0.20,
    "composition": 0.20
}

NIMA_MODEL = "nima"
DEVICE = None

NORMALIZATION_ID = "score_norm_v2"
SCORING_PROFILE_ID = "score_profile_v2"

nima_model = None


def make_result(status, reason, data=None, errors=None):
    return {
        "schema_version": "1.0",
        "status": status,
        "reason": reason,
        "errors": errors or [],
        "data": data
    }


def make_error(code, message, context=None, retryable=False):
    return {
        "code": code,
        "module": "score",
        "message": message,
        "retryable": retryable,
        "context": context or {}
    }


def load_nima_model():
    global nima_model, DEVICE

    if nima_model is None:
        import torch
        import pyiqa

        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

        nima_model = pyiqa.create_metric(
            NIMA_MODEL,
            device=DEVICE
        )

        params = sum(
            p.numel() for p in nima_model.parameters()
        )

        print(
            f"NIMA模型加载成功，参数量：{params / 1e6:.2f}M，"
            f"运行设备：{DEVICE}"
        )

    return nima_model


def read_rgb(image_path, max_pixels=40_000_000):
    with Image.open(image_path) as source:

        if source.format not in {"JPEG", "PNG"}:
            raise ValueError("仅支持 JPEG / PNG")

        if source.width * source.height > max_pixels:
            raise ValueError("图片超过像素上限")

        oriented = ImageOps.exif_transpose(source)

        if (
            "A" in oriented.getbands()
            or "transparency" in oriented.info
        ):
            rgba = oriented.convert("RGBA")

            return Image.alpha_composite(
                Image.new("RGBA", rgba.size, "white"),
                rgba
            ).convert("RGB")

        return oriented.convert("RGB")


# =========================
# 一、清晰度评分
# =========================

def calculate_sharpness(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    raw_score = float(laplacian.var())

    # 当前版本仍采用原有归一化方式
    score = min(
        100.0,
        raw_score / 8.0
    )

    return raw_score, float(score)


# =========================
# 二、曝光评分
# =========================

def calculate_exposure(image):
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    mean_brightness = float(
        np.mean(gray)
    )

    dark_ratio = float(
        np.mean(gray < 30)
    )

    bright_ratio = float(
        np.mean(gray > 245)
    )

    brightness_score = max(
        0.0,
        100.0
        - abs(mean_brightness - 127.5) / 127.5 * 100
    )

    clipping_ratio = dark_ratio + bright_ratio

    clipping_score = max(
        0.0,
        100.0 - clipping_ratio * 250
    )

    exposure_score = (
        brightness_score * 0.5
        + clipping_score * 0.5
    )

    raw = {
        "mean_brightness": mean_brightness,
        "dark_ratio": dark_ratio,
        "bright_ratio": bright_ratio
    }

    return raw, float(exposure_score)


# =========================
# 三、色彩评分（优化版）
# =========================

def calculate_color(image):
    """
    色彩评分优化版。

    评价内容：
    1. 平均饱和度：评价整体色彩表现；
    2. 饱和度高分位数：辅助判断局部高饱和情况；
    3. 过度饱和比例：对明显过饱和的区域进行适度惩罚；
    4. 低饱和度保护：避免黑白照片、低饱和度风格照片被直接判低分。

    返回：
        raw_score：平均饱和度，保持原有接口兼容；
        color_score：0-100分。
    """

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    saturation = (
        hsv[:, :, 1].astype(np.float32) / 255.0
    )

    mean_saturation = float(
        np.mean(saturation)
    )

    # 饱和度的90%分位数，用于观察局部色彩强度
    saturation_p90 = float(
        np.percentile(saturation, 90)
    )

    # 饱和度大于等于0.95的像素比例
    over_saturation_ratio = float(
        np.mean(saturation >= 0.95)
    )

    # 近似黑白或低饱和度照片保护
    if (
        mean_saturation <= 0.08
        and saturation_p90 <= 0.15
    ):
        color_score = 90.0

    else:
        # 以0.38作为适中饱和度的参考目标
        # 相比原来的线性惩罚，降低对低饱和度照片的惩罚幅度
        saturation_score = max(
            0.0,
            100.0
            - abs(mean_saturation - 0.38) / 0.38 * 65.0
        )

        # 对局部明显过饱和的情况进行适度扣分
        over_saturation_penalty = min(
            25.0,
            over_saturation_ratio * 50.0
        )

        color_score = max(
            0.0,
            saturation_score - over_saturation_penalty
        )

    color_score = float(
        np.clip(color_score, 0.0, 100.0)
    )

    return mean_saturation, color_score


# =========================
# 四、美学评分
# =========================

def calculate_aesthetic(image_path):
    try:
        import torch

        model = load_nima_model()

        rgb = read_rgb(image_path)

        tensor = torch.from_numpy(
            np.asarray(rgb).copy()
        ).permute(2, 0, 1).unsqueeze(0)

        tensor = tensor.to(
            DEVICE or "cpu",
            dtype=torch.float32
        ) / 255.0

        with torch.no_grad():
            output = model(tensor)

        nima_raw = float(
            output.item()
        )

        if not np.isfinite(nima_raw):
            raise ValueError("NIMA输出不是有效数值")

        aesthetic_score = (
            (nima_raw - 1.0) / 9.0 * 100.0
        )

        aesthetic_score = float(
            np.clip(aesthetic_score, 0, 100)
        )

        return nima_raw, aesthetic_score

    except Exception as e:
        print(
            f"NIMA评价失败：{image_path}，原因：{e}"
        )

        return None, None


# =========================
# 五、构图评分（对接 crop 优化版）
# =========================

def calculate_composition(
    subject_coverage=None,
    saliency_retention=None,
    crop_box=None,
    subject_box=None,
    subject_method=None
):
    """
    构图评分优化版。

    直接使用 crop 模块提供的信息，不重复运行人脸识别。

    参数：
        subject_coverage：
            crop 输出的主体覆盖率。

        saliency_retention：
            crop 输出的显著性保留率。

        crop_box：
            当前候选图的裁剪框，原图坐标系：
            [x1, y1, x2, y2]

        subject_box：
            crop 输出的主体框，原图坐标系：
            [x1, y1, x2, y2]

        subject_method：
            crop 使用的主体识别方式，例如人脸检测或显著性检测。

    评价逻辑：
        1. 主体完整性；
        2. 显著性内容保留；
        3. 主体在裁剪画面中的相对位置。

    返回：
        raw_dict：构图原始诊断信息；
        composition_score：0-100分。
    """

    values = []

    # 检查主体覆盖率
    if subject_coverage is not None:

        subject_coverage = float(subject_coverage)

        if (
            not np.isfinite(subject_coverage)
            or not 0 <= subject_coverage <= 1
        ):
            raise ValueError(
                "subject_coverage必须是0到1之间的有限数值"
            )

        values.append(subject_coverage)

    # 检查显著性保留率
    if saliency_retention is not None:

        saliency_retention = float(saliency_retention)

        if (
            not np.isfinite(saliency_retention)
            or not 0 <= saliency_retention <= 1
        ):
            raise ValueError(
                "saliency_retention必须是0到1之间的有限数值"
            )

        values.append(saliency_retention)

    if not values:
        return None, None

    # 主体完整性和显著性保留情况构成基础分
    if (
        subject_coverage is not None
        and saliency_retention is not None
    ):
        base_score = (
            subject_coverage * 0.55
            + saliency_retention * 0.45
        ) * 100.0

    else:
        base_score = float(
            np.mean(values) * 100.0
        )

    position_score = None
    subject_center = None
    normalized_position = None

    raw = {
        "subject_coverage": subject_coverage,
        "saliency_retention": saliency_retention,
        "crop_box": crop_box,
        "subject_box": subject_box,
        "subject_method": subject_method,
        "base_score": float(base_score),
        "position_score": None,
        "normalized_position": None
    }

    # 有效裁剪框和主体框时，计算主体在当前画面中的位置
    if (
        crop_box is not None
        and subject_box is not None
    ):

        if (
            not isinstance(crop_box, (list, tuple))
            or not isinstance(subject_box, (list, tuple))
            or len(crop_box) != 4
            or len(subject_box) != 4
        ):
            raise ValueError(
                "crop_box和subject_box必须是包含四个坐标的列表或元组"
            )

        x1c, y1c, x2c, y2c = map(
            float,
            crop_box
        )

        x1s, y1s, x2s, y2s = map(
            float,
            subject_box
        )

        crop_w = x2c - x1c
        crop_h = y2c - y1c

        subject_w = x2s - x1s
        subject_h = y2s - y1s

        if (
            crop_w > 0
            and crop_h > 0
            and subject_w > 0
            and subject_h > 0
        ):

            # 计算主体中心在原图中的坐标
            subject_cx = (
                x1s + x2s
            ) / 2.0

            subject_cy = (
                y1s + y2s
            ) / 2.0

            # 转换为主体中心在当前裁剪画面中的相对位置
            # 坐标范围通常为0到1
            relative_x = (
                subject_cx - x1c
            ) / crop_w

            relative_y = (
                subject_cy - y1c
            ) / crop_h

            subject_center = [
                float(subject_cx),
                float(subject_cy)
            ]

            normalized_position = [
                float(relative_x),
                float(relative_y)
            ]

            # 主体中心超出当前裁剪画面时，不进行位置评分
            if (
                0.0 <= relative_x <= 1.0
                and 0.0 <= relative_y <= 1.0
            ):

                # 同时考虑中心构图和三分法构图位置
                # 避免简单地将主体偏离中心视为构图较差
                anchors = [
                    (1 / 3, 1 / 3),
                    (1 / 3, 0.5),
                    (1 / 3, 2 / 3),
                    (0.5, 1 / 3),
                    (0.5, 0.5),
                    (0.5, 2 / 3),
                    (2 / 3, 1 / 3),
                    (2 / 3, 0.5),
                    (2 / 3, 2 / 3)
                ]

                distances = [
                    np.sqrt(
                        (relative_x - ax) ** 2
                        + (relative_y - ay) ** 2
                    )
                    for ax, ay in anchors
                ]

                nearest_distance = float(
                    min(distances)
                )

                # 位置分：越接近合理构图参考位置，得分越高
                # 位置评价只占构图总分的一小部分
                position_score = max(
                    0.0,
                    100.0
                    - nearest_distance / 0.47 * 35.0
                )

                position_score = float(
                    np.clip(position_score, 0.0, 100.0)
                )

    raw["subject_center"] = subject_center
    raw["normalized_position"] = normalized_position
    raw["position_score"] = position_score

    # 有有效主体位置时，综合基础分和位置分
    if position_score is not None:

        composition_score = (
            base_score * 0.80
            + position_score * 0.20
        )

    else:
        # 没有有效主体框时，仍然可以依据主体保留情况评分
        composition_score = base_score

    composition_score = float(
        np.clip(
            composition_score,
            0.0,
            100.0
        )
    )

    return raw, composition_score


# =========================
# 六、综合评分
# =========================

def calculate_total_score(scores, weight_cfg=None):

    if weight_cfg is None:
        weight_cfg = WEIGHTS

    if set(weight_cfg) != set(WEIGHTS):
        raise ValueError(
            "评分权重必须包含五个维度"
        )

    weights = {}

    for key, value in weight_cfg.items():

        if isinstance(value, bool):
            raise ValueError(
                f"{key}权重类型错误"
            )

        value = float(value)

        if (
            not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"{key}权重必须是有限非负数"
            )

        weights[key] = value

    if not np.isclose(
        sum(weights.values()),
        1.0,
        atol=1e-6
    ):
        raise ValueError(
            "五维初始权重之和必须为1"
        )

    available = {
        key: float(value)
        for key, value in scores.items()
        if (
            key in weights
            and value is not None
            and weights[key] > 0
        )
    }

    for value in available.values():

        if (
            not np.isfinite(value)
            or not 0 <= value <= 100
        ):
            raise ValueError(
                "评分必须是0到100之间的有限数值"
            )

    if not available:
        return None, {
            key: 0.0
            for key in WEIGHTS
        }

    weight_sum = sum(
        weights[key]
        for key in available
    )

    effective_weights = {
        key: (
            weights[key] / weight_sum
            if key in available
            else 0.0
        )
        for key in WEIGHTS
    }

    total_score = sum(
        available[key] * effective_weights[key]
        for key in available
    )

    return float(total_score), effective_weights


# =========================
# 七、单张候选图评分
# =========================

def score_candidate(candidate, config):

    required_fields = [
        "group_id",
        "image_id",
        "image_path",
        "crop_id",
        "box",
        "image_width",
        "image_height",
        "crop_path",
        "is_original",
        "subject_coverage",
        "saliency_retention"
    ]

    if not isinstance(candidate, dict):

        return make_result(
            "error",
            "候选图像信息格式错误",
            errors=[
                make_error(
                    "INVALID_INPUT",
                    "candidate必须是字典"
                )
            ]
        )

    missing = [
        key
        for key in required_fields
        if key not in candidate
    ]

    if missing:

        return make_result(
            "error",
            "候选图像缺少必要字段",
            errors=[
                make_error(
                    "INVALID_INPUT",
                    f"缺少字段：{missing}"
                )
            ]
        )

    if not isinstance(config, dict):

        return make_result(
            "error",
            "评分配置格式错误",
            errors=[
                make_error(
                    "INVALID_CONFIG",
                    "config必须是字典"
                )
            ]
        )

    score_config = config.get(
        "score",
        config
    )

    if not isinstance(score_config, dict):

        return make_result(
            "error",
            "评分配置格式错误",
            errors=[
                make_error(
                    "INVALID_CONFIG",
                    "score配置必须是字典"
                )
            ]
        )

    weights = score_config.get(
        "weights",
        WEIGHTS
    )

    normalization_id = score_config.get(
        "normalization_id",
        NORMALIZATION_ID
    )

    scoring_profile_id = score_config.get(
        "scoring_profile_id",
        SCORING_PROFILE_ID
    )

    if (
        normalization_id == "pending"
        or scoring_profile_id == "pending"
        or not normalization_id
        or not scoring_profile_id
    ):

        return make_result(
            "error",
            "评分配置尚未完成",
            errors=[
                make_error(
                    "INVALID_CONFIG",
                    "normalization_id和scoring_profile_id不能为pending"
                )
            ]
        )

    try:

        if not isinstance(weights, dict):
            raise ValueError(
                "评分权重必须是字典"
            )

        if set(weights) != set(WEIGHTS):
            raise ValueError(
                "必须提供五个维度的权重"
            )

        weight_values = {}

        for key, value in weights.items():

            if isinstance(value, bool):
                raise ValueError(
                    f"{key}权重类型错误"
                )

            value = float(value)

            if (
                not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    "权重必须为有限非负数"
                )

            weight_values[key] = value

        if not np.isclose(
            sum(weight_values.values()),
            1.0,
            atol=1e-6
        ):
            raise ValueError(
                "五维权重之和必须为1"
            )

    except (TypeError, ValueError) as e:

        return make_result(
            "error",
            "评分权重配置错误",
            errors=[
                make_error(
                    "INVALID_CONFIG",
                    str(e)
                )
            ]
        )

    # 解析候选图片路径
    image_path = Path(
        candidate["crop_path"]
    )

    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    if not image_path.is_file():

        return make_result(
            "error",
            "候选图像文件不存在",
            errors=[
                make_error(
                    "IMAGE_NOT_FOUND",
                    str(candidate["crop_path"])
                )
            ]
        )

    suffix = image_path.suffix.lower()

    if suffix not in [
        ".jpg",
        ".jpeg",
        ".png"
    ]:

        return make_result(
            "error",
            "不支持的图像格式",
            errors=[
                make_error(
                    "UNSUPPORTED_FORMAT",
                    suffix
                )
            ]
        )

    try:

        max_pixels = config.get(
            "image",
            {}
        ).get(
            "max_image_pixels",
            40_000_000
        )

        rgb = read_rgb(
            image_path,
            max_pixels
        )

        image = cv2.cvtColor(
            np.asarray(rgb),
            cv2.COLOR_RGB2BGR
        )

    except (
        OSError,
        ValueError,
        Image.DecompressionBombError
    ):

        return make_result(
            "error",
            "图像解码失败",
            errors=[
                make_error(
                    "IMAGE_DECODE_FAILED",
                    str(candidate["crop_path"])
                )
            ]
        )

    height, width = image.shape[:2]

    if width <= 0 or height <= 0:

        return make_result(
            "error",
            "图像尺寸无效",
            errors=[
                make_error(
                    "INVALID_IMAGE_SIZE",
                    "图像宽高必须大于0"
                )
            ]
        )

    start_time = time.perf_counter()

    raw_scores = {
        "sharpness": None,
        "exposure": None,
        "color": None,
        "aesthetic": None,
        "composition": None
    }

    scores = {
        "sharpness": None,
        "exposure": None,
        "color": None,
        "aesthetic": None,
        "composition": None
    }

    errors = []
    raw_details = {}

    def run_metric(name, function):

        try:

            raw, score = function()

            if score is not None:

                score = float(score)

                if (
                    not np.isfinite(score)
                    or not 0 <= score <= 100
                ):
                    raise ValueError(
                        "指标得分超出有效范围"
                    )

                scores[name] = score

                # 复合原始信息放入raw_details
                if isinstance(raw, dict):

                    raw_details[name] = raw

                    if name == "exposure":
                        raw_value = raw.get(
                            "mean_brightness"
                        )

                    elif name == "composition":
                        raw_value = raw.get(
                            "base_score"
                        )

                    else:
                        raw_value = None

                    raw_scores[name] = (
                        float(raw_value)
                        if raw_value is not None
                        else None
                    )

                else:
                    raw_scores[name] = float(raw)

            else:

                errors.append(
                    make_error(
                        "MODEL_UNAVAILABLE"
                        if name == "aesthetic"
                        else "INFERENCE_FAILED",
                        f"{name}维度不可用，已重分配有效权重",
                        {
                            "group_id": candidate["group_id"],
                            "image_id": candidate["image_id"],
                            "crop_id": candidate["crop_id"],
                            "dimension": name
                        }
                    )
                )

        except Exception as e:

            errors.append(
                make_error(
                    "INFERENCE_FAILED",
                    f"{name}评分失败：{str(e)}",
                    {
                        "group_id": candidate["group_id"],
                        "image_id": candidate["image_id"],
                        "crop_id": candidate["crop_id"],
                        "dimension": name
                    }
                )
            )

    # 清晰度
    run_metric(
        "sharpness",
        lambda: calculate_sharpness(image)
    )

    # 曝光
    run_metric(
        "exposure",
        lambda: calculate_exposure(image)
    )

    # 色彩
    run_metric(
        "color",
        lambda: calculate_color(image)
    )

    # 美学
    if score_config.get(
        "aesthetic_enabled",
        True
    ):

        run_metric(
            "aesthetic",
            lambda: calculate_aesthetic(image_path)
        )

    else:

        errors.append(
            make_error(
                "MODEL_UNAVAILABLE",
                "NIMA美学评分未启用，已重分配有效权重",
                {
                    "group_id": candidate["group_id"],
                    "image_id": candidate["image_id"],
                    "crop_id": candidate["crop_id"],
                    "dimension": "aesthetic"
                }
            )
        )

    # 构图
    # 直接使用crop模块提供的主体框和裁剪框
    def composition_wrapper():

        crop_box = candidate.get(
            "box"
        )

        metadata = candidate.get(
            "metadata",
            {}
        )

        if not isinstance(metadata, dict):
            metadata = {}

        subject_box = metadata.get(
            "subject_box"
        )

        subject_method = metadata.get(
            "subject_method"
        )

        return calculate_composition(
            subject_coverage=candidate.get(
                "subject_coverage"
            ),
            saliency_retention=candidate.get(
                "saliency_retention"
            ),
            crop_box=crop_box,
            subject_box=subject_box,
            subject_method=subject_method
        )

    run_metric(
        "composition",
        composition_wrapper
    )

    # 综合评分
    try:

        total_score, effective_weights = calculate_total_score(
            scores,
            weight_values
        )

    except ValueError as e:

        return make_result(
            "error",
            "综合评分计算失败",
            errors=[
                make_error(
                    "INVALID_CONFIG",
                    str(e)
                )
            ]
        )

    if total_score is None:

        return make_result(
            "error",
            "没有可用的评分维度",
            errors=errors or [
                make_error(
                    "INFERENCE_FAILED",
                    "所有评分维度均不可用"
                )
            ]
        )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    complete = all(
        scores[key] is not None
        for key in WEIGHTS
    )

    data = dict(candidate)

    data.update({

        "raw_scores": raw_scores,

        "sharpness_score": scores["sharpness"],
        "exposure_score": scores["exposure"],
        "color_score": scores["color"],
        "aesthetic_score": scores["aesthetic"],
        "composition_score": scores["composition"],

        "effective_weights": effective_weights,

        "total_score": total_score,

        "score_status": (
            "ok"
            if complete
            else "partial"
        ),

        "normalization_id": normalization_id,
        "scoring_profile_id": scoring_profile_id,

        "metadata": {
            **candidate.get("metadata", {}),
            "infer_time_s": elapsed_time,
            "raw_details": raw_details
        }

    })

    return make_result(
        "ok" if complete else "partial",

        "五维评分完成"
        if complete
        else "部分评分维度不可用，已重新分配权重",

        data=data,
        errors=errors
    )


# =========================
# 八、个人测试接口
# =========================

def score_image(
    image_path,
    image_id="test_image",
    composition_info=None,
    weight_cfg=None
):
    """
    个人测试用接口。

    image_path使用项目根目录相对路径。

    composition_info可传入crop输出的：
        subject_coverage
        saliency_retention
        box
        metadata
    """

    composition_info = (
        composition_info or {}
    )

    candidate = {
        "group_id": "test_group",
        "image_id": image_id,
        "crop_id": 0,
        "image_path": image_path,

        "box": composition_info.get(
            "box",
            [0, 0, 1, 1]
        ),

        "image_width": 1,
        "image_height": 1,

        "crop_path": image_path,
        "is_original": True,

        "subject_coverage": composition_info.get(
            "subject_coverage"
        ),

        "saliency_retention": composition_info.get(
            "saliency_retention"
        ),

        "metadata": composition_info.get(
            "metadata",
            {}
        )
    }

    config = {
        "score": {
            "weights": weight_cfg or WEIGHTS,
            "normalization_id": NORMALIZATION_ID,
            "scoring_profile_id": SCORING_PROFILE_ID
        }
    }

    return score_candidate(
        candidate,
        config
    )


# =========================
# 九、批量评分
# =========================

def batch_score(candidates, config):

    results = []

    for index, candidate in enumerate(candidates):

        print(
            f"正在评分：{index + 1}/{len(candidates)}"
        )

        result = score_candidate(
            candidate,
            config
        )

        results.append(result)

    return results
