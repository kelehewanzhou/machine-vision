"""排序使用的 v1.0 契约；后续 crop/score/VLM 可复用这些校验。

这里只校验数据，不读取图像或路径，不改变调用方对象。
"""

from __future__ import annotations

import math
from pathlib import PurePosixPath, PureWindowsPath

SCHEMA_VERSION = "1.0"
DIMENSIONS = ("sharpness", "exposure", "color", "aesthetic", "composition")
KEY_FIELDS = {"group_id", "image_id", "crop_id"}
ERROR_CODES = {
    "INVALID_INPUT", "INVALID_CONFIG", "DUPLICATE_ID", "IMAGE_NOT_FOUND",
    "IMAGE_DECODE_FAILED", "UNSUPPORTED_FORMAT", "INVALID_IMAGE_SIZE",
    "CROP_WRITE_FAILED", "MODEL_UNAVAILABLE", "INFERENCE_FAILED", "MODEL_TIMEOUT",
    "RATE_LIMITED", "SERVICE_UNAVAILABLE", "INVALID_MODEL_RESPONSE",
    "NO_VALID_CANDIDATES", "INSUFFICIENT_IMAGES", "OUTPUT_WRITE_FAILED", "INTERNAL_ERROR",
}


class ContractError(ValueError):
    """可转换成统一错误信封的预期输入错误。"""

    def __init__(self, message, code="INVALID_INPUT", context=None):
        super().__init__(message)
        self.code = code
        self.context = {} if context is None else context


def require(condition, message, code="INVALID_INPUT", context=None):
    if not condition:
        raise ContractError(message, code, context)


def fields(value, required, optional=()):
    require(type(value) is dict, "记录必须是 dict")
    require(all(type(key) is str for key in value), "字段名必须为字符串")
    require(required <= value.keys(), f"缺少必填字段：{sorted(required - value.keys())}")
    require(value.keys() <= required | set(optional),
            f"未知字段：{sorted(value.keys() - required - set(optional))}")


def text(value):
    return type(value) is str and bool(value.strip())


def number(value, low=None, high=None):
    return (type(value) in (int, float)
            and (type(value) is int or math.isfinite(value))
            and (low is None or value >= low) and (high is None or value <= high))


def json_value(value):
    """严格的 JSON 数据树：拒绝 tuple、Path、非字符串键及非有限浮点数。"""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        require(math.isfinite(value), "JSON 数值必须有限")
    elif type(value) is list:
        for item in value:
            json_value(item)
    elif type(value) is dict:
        require(all(type(key) is str for key in value), "JSON 对象键必须为字符串")
        for item in value.values():
            json_value(item)
    else:
        raise ContractError("仅接受可直接 JSON 序列化的 dict/list 和标量")


def metadata(value):
    if "metadata" in value:
        require(type(value["metadata"]) is dict, "metadata 必须是对象")
        json_value(value["metadata"])


def relative_path(value):
    require(text(value), "路径必须是非空字符串")
    require("\\" not in value and "\x00" not in value, "路径须使用 / 分隔")
    require(not PurePosixPath(value).is_absolute() and not PureWindowsPath(value).drive
            and ".." not in value.split("/"), "路径须为项目内相对路径")


def candidate_key(value):
    return value["group_id"], value["image_id"], value["crop_id"]


def candidate_ref(value):
    return {key: value[key] for key in ("group_id", "image_id", "crop_id")}


def validate_ref(value, group_id):
    fields(value, KEY_FIELDS)
    require(value["group_id"] == group_id and text(value["image_id"]), "比较主键场景或图片 ID 非法")
    require(type(value["crop_id"]) is int and value["crop_id"] >= 0, "crop_id 必须是非负整数")


def validate_weights(weights):
    fields(weights, set(DIMENSIONS))
    require(all(number(value, 0, 1.000001) for value in weights.values()),
            "五维权重必须为有限非负数", "INVALID_CONFIG")
    require(abs(math.fsum(weights.values()) - 1) <= 1e-6,
            "五维权重之和必须为 1±1e-6", "INVALID_CONFIG")


def validate_rank_config(config):
    """校验排序所需配置；其余模块仍须校验自己的后端配置。

    配置合并和文件读取属于入口；本函数不加载默认值。pending 校准配置
    不用于这里的排序，候选自身必须带已落实且一致的校准/profile 标识。
    """
    try:
        fields(config, {"schema_version", "mode", "score", "rank", "vlm"},
               {"image", "crop", "runtime", "metadata"})
        json_value(config)
        metadata(config)
        require(config["schema_version"] == SCHEMA_VERSION, "schema_version 必须为 1.0")
        require(config["mode"] in ("best_original", "best_overall"), "未知排序模式")
        fields(config["score"], {"weights"}, {"normalization_id", "scoring_profile_id",
               "aesthetic_enabled", "model_id", "backend_options"})
        validate_weights(config["score"]["weights"])
        options = config["rank"]
        fields(options, {"top_k", "score_gap_threshold", "vlm_confidence_threshold",
                         "prefer_original_threshold"})
        require(type(options["top_k"]) is int and options["top_k"] >= 2, "top_k 必须是 >=2 的整数")
        for name, upper in (("score_gap_threshold", 100), ("prefer_original_threshold", 100),
                            ("vlm_confidence_threshold", 1)):
            require(number(options[name], 0, upper), f"{name} 超出有效范围")
        vlm = config["vlm"]
        fields(vlm, {"enabled"}, {"model_id", "prompt_id", "timeout_seconds", "max_retries",
                                 "backend_options"})
        require(type(vlm["enabled"]) is bool, "vlm.enabled 必须是布尔值")
        if vlm["enabled"]:
            require(text(vlm.get("model_id")) and vlm["model_id"] != "pending",
                    "启用 VLM 时须提供实际 model_id")
            require(text(vlm.get("prompt_id")), "启用 VLM 时须提供 prompt_id")
        for section, allowed in (
            ("image", {"max_image_pixels"}),
            ("crop", {"aspect_ratios", "scales", "positions", "iou_threshold", "backend_options"}),
            ("runtime", {"run_id"}),
        ):
            if section in config:
                fields(config[section], set(), allowed)
    except ContractError as exc:
        raise ContractError(str(exc), "INVALID_CONFIG", exc.context) from exc


def validate_scored_candidate(value, group_id):
    required = {"group_id", "image_id", "image_path", "crop_id", "box", "image_width",
                "image_height", "crop_path", "is_original", "subject_coverage",
                "saliency_retention", "raw_scores", "effective_weights", "total_score",
                "score_status", "normalization_id", "scoring_profile_id"}
    required.update(f"{dimension}_score" for dimension in DIMENSIONS)
    fields(value, required, {"metadata"})
    json_value(value)
    metadata(value)
    require(value["group_id"] == group_id and text(value["image_id"]), "候选场景或原图 ID 非法")
    crop_id = value["crop_id"]
    require(type(crop_id) is int and crop_id >= 0, "crop_id 必须是非负整数")
    width, height, box = value["image_width"], value["image_height"], value["box"]
    require(type(width) is int and width > 0 and type(height) is int and height > 0,
            "图片尺寸必须是正整数")
    require(type(box) is list and len(box) == 4 and all(type(n) is int for n in box),
            "box 必须是四个整数的列表")
    x1, y1, x2, y2 = box
    require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, "box 为空或越界")
    require(value["is_original"] is (crop_id == 0), "is_original 与 crop_id 不一致")
    relative_path(value["image_path"])
    relative_path(value["crop_path"])
    if crop_id == 0:
        require(box == [0, 0, width, height] and value["crop_path"] == value["image_path"],
                "原图候选必须使用全图框和原图路径")
    else:
        require(box != [0, 0, width, height], "全图重复裁剪应仅保留 crop_id=0")
    for name in ("subject_coverage", "saliency_retention"):
        require(value[name] is None or number(value[name], 0, 1), f"{name} 必须是 null 或 [0,1]")
    fields(value["raw_scores"], set(DIMENSIONS))
    validate_weights(value["effective_weights"])
    missing = []
    for dimension in DIMENSIONS:
        score, raw = value[f"{dimension}_score"], value["raw_scores"][dimension]
        require(score is None or number(score, 0, 100), f"{dimension} 标准分非法")
        require(raw is None or number(raw), f"{dimension} 原始分非法")
        require((score is None) == (raw is None), f"{dimension} 原始值和标准分的缺失状态不一致")
        if score is None:
            missing.append(dimension)
            require(value["effective_weights"][dimension] == 0, "缺失维度有效权重必须为0")
    require(len(missing) < len(DIMENSIONS), "全部评分维度缺失")
    require(number(value["total_score"], 0, 100), "total_score 必须为 [0,100] 有限数")
    require(value["score_status"] in ("ok", "partial"), "未知 score_status")
    require(not missing or value["score_status"] == "partial", "评分缺失时必须标记 partial")
    for name in ("normalization_id", "scoring_profile_id"):
        require(text(value[name]) and value[name] != "pending", f"{name} 必须是实际版本标识")


def validate_error(value):
    fields(value, {"code", "module", "message", "retryable", "context"})
    require(type(value["code"]) is str and value["code"] in ERROR_CODES, "未知错误码")
    require(value["module"] in ("crop", "score", "vlm_eval", "rank", "pipeline"), "未知错误模块")
    require(text(value["message"]) and type(value["retryable"]) is bool
            and type(value["context"]) is dict, "错误对象格式非法")


def validate_comparison(value, group_id):
    fields(value, {"schema_version", "status", "reason", "errors", "data", "request"}, {"metadata"})
    json_value(value)
    metadata(value)
    require(value["schema_version"] == SCHEMA_VERSION, "比较 schema_version 必须为 1.0")
    require(value["status"] in ("ok", "partial", "error") and text(value["reason"]), "比较状态或理由非法")
    require(type(value["errors"]) is list, "比较 errors 必须是列表")
    for error in value["errors"]:
        validate_error(error)
    require(value["status"] == "ok" or bool(value["errors"]), "失败或降级比较必须包含错误")
    request = value["request"]
    fields(request, {"group_id", "image_a", "image_b"})
    require(request["group_id"] == group_id, "比较 request 场景不一致")
    for side in ("image_a", "image_b"):
        validate_ref(request[side], group_id)
    require(request["image_a"]["image_id"] != request["image_b"]["image_id"], "不允许同图自比较")
    if value["status"] == "error":
        require(value["data"] is None, "失败比较 data 必须为 null")
        return
    data = value["data"]
    fields(data, {"group_id", "image_a", "image_b", "preferred", "confidence", "reason",
                  "model_id", "prompt_id", "attempts"}, {"metadata"})
    metadata(data)
    for side in ("image_a", "image_b"):
        validate_ref(data[side], group_id)
    require(all(data[name] == request[name] for name in ("group_id", "image_a", "image_b")),
            "比较 data 与 request 身份或顺序冲突")
    require(data["preferred"] in ("a", "b", "tie"), "preferred 仅允许 a/b/tie")
    require(number(data["confidence"], 0, 1), "比较 confidence 必须为 [0,1] 有限数")
    require(all(text(data[name]) for name in ("reason", "model_id", "prompt_id")), "比较理由或版本缺失")
    require(type(data["attempts"]) is int and 1 <= data["attempts"] <= 3, "attempts 必须为1～3")
