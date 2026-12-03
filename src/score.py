import os
import time
import cv2
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
# 默认五维权重，正式运行以config传入的score.weights为准
WEIGHTS = {
    "sharpness": 0.25,
    "exposure": 0.20,
    "color": 0.15,
    "aesthetic": 0.20,
    "composition": 0.20
}
NIMA_MODEL = "nima"
DEVICE = None
NORMALIZATION_ID = "score_norm_v1"
SCORING_PROFILE_ID = "score_profile_v1"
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
def calculate_sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    raw_score = float(laplacian.var())
    # 注意：当前归一化缩放系数8.0硬编码；后续版本应从config读取L/U上下界
    # normalization_id:score_norm_v1记录该套归一化映射
    score = min(100.0, raw_score / 8.0)
    return raw_score, float(score)
def calculate_exposure(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    dark_ratio = float(np.mean(gray < 30))
    bright_ratio = float(np.mean(gray > 245))
    brightness_score = max(
        0.0,
        100.0 - abs(mean_brightness - 127.5) / 127.5 * 100
    )
    clipping_ratio = dark_ratio + bright_ratio
    clipping_score = max(
        0.0,
        100.0 - clipping_ratio * 250
    )
    exposure_score = (
        brightness_score * 0.5 +
        clipping_score * 0.5
    )
    # 注意：明暗阈值、截断惩罚系数为硬编码；后续版本迁移至配置
    raw = {
        "mean_brightness": mean_brightness,
        "dark_ratio": dark_ratio,
        "bright_ratio": bright_ratio
    }
    return raw, float(exposure_score)
def calculate_color(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1] / 255.0
    mean_saturation = float(np.mean(saturation))
    # 注意：目标饱和度0.4硬编码；后续版本迁移至config配置
    color_score = max(
        0.0,
        100.0 - abs(mean_saturation - 0.4) / 0.4 * 100
    )
    return mean_saturation, float(color_score)
def calculate_aesthetic(image_path):
    try:
        import torch
        model = load_nima_model()
        # 与 crop / GUI 使用相同的 EXIF 校正、透明白底和 RGB 输入。
        rgb = read_rgb(image_path)
        tensor = torch.from_numpy(np.asarray(rgb).copy()).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(DEVICE or "cpu", dtype=torch.float32) / 255.0
        with torch.no_grad():
            output = model(tensor)
        nima_raw = float(output.item())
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
        print(f"NIMA评价失败：{image_path}，原因：{e}")
        return None, None


def read_rgb(image_path, max_pixels=40_000_000):
    with Image.open(image_path) as source:
        if source.format not in {"JPEG", "PNG"}:
            raise ValueError("仅支持 JPEG / PNG")
        if source.width * source.height > max_pixels:
            raise ValueError("图片超过像素上限")
        oriented = ImageOps.exif_transpose(source)
        if "A" in oriented.getbands() or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
        return oriented.convert("RGB")

def calculate_composition(
    subject_coverage=None,
    saliency_retention=None,
    crop_box=None,
    subject_box=None
):
    """
    构图评分升级版本
    :param subject_coverage: 主体保留比例 0‑1
    :param saliency_retention: 显著性保留比例 0‑1
    :param crop_box: 裁剪框 [x1,y1,x2,y2] 来自candidate["box"]
    :param subject_box: 主体框 [x1,y1,x2,y2] 来自candidate["metadata"]["subject_box"]
    返回 (raw_dict, composition_score)
    逻辑：
        1. 基础分 = subject_coverage、saliency_retention均值 ×100
        2. 如果存在有效主体框，计算主体相对裁剪画面中心偏移，做失衡惩罚，最大扣30分
        3. 得分限制在0‑100
    """
    values = []
    if subject_coverage is not None:
        if not 0 <= subject_coverage <= 1:
            raise ValueError("subject_coverage必须在0到1之间")
        values.append(float(subject_coverage))
    if saliency_retention is not None:
        if not 0 <= saliency_retention <= 1:
            raise ValueError("saliency_retention必须在0到1之间")
        values.append(float(saliency_retention))
    if not values:
        return None, None

    base_score = float(np.mean(values) * 100)
    offset_penalty = 0.0
    raw = {
        "subject_coverage": subject_coverage,
        "saliency_retention": saliency_retention,
        "crop_box": crop_box,
        "subject_box": subject_box,
        "offset_penalty": None
    }

    # 有合法主体框+裁剪框，计算画面失衡（主体偏移）扣分
    if crop_box is not None and subject_box is not None:
        x1c, y1c, x2c, y2c = crop_box
        x1s, y1s, x2s, y2s = subject_box
        crop_w = x2c - x1c
        crop_h = y2c - y1c
        if crop_w > 0 and crop_h > 0:
            # 裁剪画面中心
            crop_cx = (x1c + x2c) / 2.0
            crop_cy = (y1c + y2c) / 2.0
            # 主体框中心
            subj_cx = (x1s + x2s) / 2.0
            subj_cy = (y1s + y2s) / 2.0
            # 归一化偏移：除以裁剪画面半宽半高，0~1代表偏移到画面边缘
            dx = abs(subj_cx - crop_cx) / (crop_w / 2.0)
            dy = abs(subj_cy - crop_cy) / (crop_h / 2.0)
            norm_offset = np.clip(np.sqrt(dx*dx + dy*dy), 0.0, 1.0)
            # 最大惩罚30分：偏移越大扣得越多
            offset_penalty = float(norm_offset * 30.0)
            raw["offset_penalty"] = offset_penalty

    composition_score = np.clip(base_score - offset_penalty, 0.0, 100.0)
    return raw, float(composition_score)

def calculate_total_score(scores, weight_cfg=None):
    if weight_cfg is None:
        weight_cfg = WEIGHTS
    if set(weight_cfg) != set(WEIGHTS):
        raise ValueError("评分权重必须包含五个维度")
    weights = {}
    for key, value in weight_cfg.items():
        if isinstance(value, bool):
            raise ValueError(f"{key}权重类型错误")
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{key}权重必须是有限非负数")
        weights[key] = value
    if not np.isclose(sum(weights.values()), 1.0, atol=1e-6):
        raise ValueError("五维初始权重之和必须为1")
    available = {
        key: float(value)
        for key, value in scores.items()
        if value is not None and weights[key] > 0
    }
    for value in available.values():
        if not np.isfinite(value) or not 0 <= value <= 100:
            raise ValueError("评分必须是0到100之间的有限数值")
    if not available:
        return None, {key: 0.0 for key in WEIGHTS}
    weight_sum = sum(weights[key] for key in available)
    effective_weights = {
        key: (
            weights[key] / weight_sum
            if key in available else 0.0
        )
        for key in WEIGHTS
    }
    total_score = sum(
        available[key] * effective_weights[key]
        for key in available
    )
    return float(total_score), effective_weights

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
            errors=[make_error("INVALID_INPUT", "candidate必须是字典")]
        )
    missing = [
        key for key in required_fields
        if key not in candidate
    ]
    if missing:
        return make_result(
            "error",
            "候选图像缺少必要字段",
            errors=[make_error(
                "INVALID_INPUT",
                f"缺少字段：{missing}"
            )]
        )
    if not isinstance(config, dict):
        return make_result(
            "error",
            "评分配置格式错误",
            errors=[make_error("INVALID_CONFIG", "config必须是字典")]
        )
    score_config = config.get("score", config)
    weights = score_config.get("weights", WEIGHTS)
    normalization_id = score_config.get(
        "normalization_id", NORMALIZATION_ID
    )
    scoring_profile_id = score_config.get(
        "scoring_profile_id", SCORING_PROFILE_ID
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
            errors=[make_error(
                "INVALID_CONFIG",
                "normalization_id和scoring_profile_id不能为pending"
            )]
        )
    try:
        if set(weights) != set(WEIGHTS):
            raise ValueError("必须提供五个维度的权重")
        weight_values = {
            key: float(value)
            for key, value in weights.items()
        }
        if any(
            not np.isfinite(v) or v < 0
            for v in weight_values.values()
        ):
            raise ValueError("权重必须为有限非负数")
        if not np.isclose(
            sum(weight_values.values()), 1.0, atol=1e-6
        ):
            raise ValueError("五维权重之和必须为1")
    except (TypeError, ValueError) as e:
        return make_result(
            "error",
            "评分权重配置错误",
            errors=[make_error("INVALID_CONFIG", str(e))]
        )
    image_path = PROJECT_ROOT / candidate["crop_path"]
    if not image_path.is_file():
        return make_result(
            "error",
            "候选图像文件不存在",
            errors=[make_error(
                "IMAGE_NOT_FOUND",
                str(candidate["crop_path"])
            )]
        )
    suffix = image_path.suffix.lower()
    if suffix not in [".jpg", ".jpeg", ".png"]:
        return make_result(
            "error",
            "不支持的图像格式",
            errors=[make_error(
                "UNSUPPORTED_FORMAT",
                suffix
            )]
        )
    try:
        rgb = read_rgb(image_path, config.get("image", {}).get("max_image_pixels", 40_000_000))
        image = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (OSError, ValueError, Image.DecompressionBombError):
        return make_result(
            "error",
            "图像解码失败",
            errors=[make_error(
                "IMAGE_DECODE_FAILED",
                str(candidate["crop_path"])
            )]
        )
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return make_result(
            "error",
            "图像尺寸无效",
            errors=[make_error(
                "INVALID_IMAGE_SIZE",
                "图像宽高必须大于0"
            )]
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
                if not np.isfinite(score) or not 0 <= score <= 100:
                    raise ValueError("指标得分超出有效范围")
                scores[name] = score
                # 公共契约要求 raw_scores 为数值；复合诊断信息移入 metadata。
                if isinstance(raw, dict):
                    raw_details[name] = raw
                    raw = (raw["mean_brightness"] if name == "exposure" else
                           float(np.mean([v for v in (raw["subject_coverage"],
                                                     raw["saliency_retention"]) if v is not None]) * 100))
                raw_scores[name] = raw
            else:
                errors.append(make_error(
                    "MODEL_UNAVAILABLE" if name == "aesthetic" else "INFERENCE_FAILED",
                    f"{name}维度不可用，已重分配有效权重",
                    {"group_id": candidate["group_id"], "image_id": candidate["image_id"],
                     "crop_id": candidate["crop_id"], "dimension": name}))
        except Exception as e:
            errors.append(make_error(
                "INFERENCE_FAILED",
                f"{name}评分失败：{str(e)}",
                {
                    "group_id": candidate["group_id"],
                    "image_id": candidate["image_id"],
                    "crop_id": candidate["crop_id"],
                    "dimension": name
                }
            ))
    run_metric(
        "sharpness",
        lambda: calculate_sharpness(image)
    )
    run_metric(
        "exposure",
        lambda: calculate_exposure(image)
    )
    run_metric(
        "color",
        lambda: calculate_color(image)
    )
    if score_config.get("aesthetic_enabled", True):
        run_metric("aesthetic", lambda: calculate_aesthetic(image_path))
    else:
        errors.append(make_error("MODEL_UNAVAILABLE", "NIMA 美学评分未启用，已重分配有效权重",
                                 {"group_id": candidate["group_id"], "image_id": candidate["image_id"],
                                  "crop_id": candidate["crop_id"], "dimension": "aesthetic"}))
    # ========== 升级：传入裁剪框box、主体框subject_box，用于失衡扣分 ==========
    def composition_wrapper():
        crop_box = candidate.get("box")
        meta = candidate.get("metadata", {})
        subject_box = meta.get("subject_box")
        return calculate_composition(
            candidate["subject_coverage"],
            candidate["saliency_retention"],
            crop_box=crop_box,
            subject_box=subject_box
        )
    run_metric(
        "composition",
        composition_wrapper
    )

    try:
        total_score, effective_weights = calculate_total_score(
            scores,
            weight_values
        )
    except ValueError as e:
        return make_result(
            "error",
            "综合评分计算失败",
            errors=[make_error("INVALID_CONFIG", str(e))]
        )
    if total_score is None:
        return make_result(
            "error",
            "没有可用的评分维度",
            errors=errors or [
                make_error("INFERENCE_FAILED", "所有评分维度均不可用")
            ]
        )
    elapsed_time = time.perf_counter() - start_time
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
        "score_status": "ok" if complete else "partial",
        "normalization_id": normalization_id,
        "scoring_profile_id": scoring_profile_id,
        "metadata": {**candidate.get("metadata", {}), "infer_time_s": elapsed_time,
                     "raw_details": raw_details}
    })
    return make_result(
        "ok" if complete else "partial",
        "五维评分完成" if complete else "部分评分维度不可用，已重新分配权重",
        data=data,
        errors=errors
    )

def score_image(
    image_path,
    image_id="test_image",
    composition_info=None,
    weight_cfg=None
):
    """
    【和crop模块对接版本】个人测试用接口。
    image_path使用项目根目录相对路径。
    composition_info:直接接收crop.generate_candidates输出candidate里面的subject_coverage,saliency_retention字典
    """
    composition_info = composition_info or {}
    candidate = {
        "group_id": "test_group",
        "image_id": image_id,
        "image_path": image_path,
        "crop_id": 0,
        "box": [0, 0, 1, 1],
        "image_width": 1,
        "image_height": 1,
        "crop_path": image_path,
        "is_original": True,
        # 完全兼容crop输出Candidate字段，允许传入null/None
        "subject_coverage": composition_info.get("subject_coverage"),
        "saliency_retention": composition_info.get("saliency_retention"),
        "metadata":{"subject_box":None}
    }
    config = {
        "score": {
            "weights": weight_cfg or WEIGHTS,
            "normalization_id": NORMALIZATION_ID,
            "scoring_profile_id": SCORING_PROFILE_ID
        }
    }
    return score_candidate(candidate, config)

def batch_score(candidates, config):
    results = []
    for index, candidate in enumerate(candidates):
        print(
            f"正在评分：{index + 1}/{len(candidates)}"
        )
        result = score_candidate(candidate, config)
        results.append(result)
    return results
