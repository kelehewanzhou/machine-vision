from __future__ import annotations

import json
import math
import base64
import io
import os
import socket
import time
from pathlib import Path
from typing import Any
from urllib import error, request

from PIL import Image, ImageOps

from .contracts import (
    SCHEMA_VERSION,
    ContractError,
    candidate_ref,
    fields,
    relative_path,
    require,
    text,
    validate_comparison,
)

__all__ = ["compare_images", "SYSTEM_PROMPT", "DEFAULT_PAIR_PROMPT"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SYSTEM_PROMPT = (
    "你是一名负责同场景照片选片的视觉评价助手。请依据实际可见的图像内容，"
    "比较照片A和照片B的构图、主体完整性、主体表现、视觉协调性和保留价值。"
    "不要臆测看不到的内容，不要仅凭单一曝光/锐度指标决定结果。"
    "两者各有优点且难以判断时允许平局。"
    "严格只返回一个JSON对象，恰好包含三个字段："
    '{"preferred":"a或b或tie","confidence":0.0,"reason":"简短中文理由"}。'
    "preferred仅允许小写a、b、tie；confidence必须是0到1之间的数字，"
    "表示模型的主观判断把握程度，不视为经过校准的统计概率；reason必须非空。"
    "不要输出Markdown代码块、图片编号、额外键或任何其他文字。"
)

DEFAULT_PAIR_PROMPT = (
    "以下是同一场景的两张候选照片。请综合比较构图、主体是否完整清晰、"
    "视觉吸引力和整体保留价值，判断更值得保留的是照片A还是照片B。"
    "如果没有明确优势请选择tie，并用一句中文解释可观察到的依据。"
)


class ModelUnavailable(RuntimeError):
    """未配置或无法连接真实视觉模型，不可用模拟偏好替代。"""


class ModelTimeout(TimeoutError):
    """模型服务超时；后端需按 config['vlm']['timeout_seconds'] 执行超时限制。"""


class RateLimited(RuntimeError):
    """调用频率被限制。"""


class ServiceUnavailable(ConnectionError):
    """模型服务暂时不可用。"""


class InferenceFailed(RuntimeError):
    """已经调用模型，但推理失败（不可重试）。"""


def _invoke_model(image_a_path: Path, image_b_path: Path,
                  system_prompt: str, user_prompt: str, config: dict) -> str | dict:
    """通过环境变量配置的 Chat Completions 兼容视觉服务发送真实图像。

    两张图片路径均为通过校验的本地绝对路径；调用时要真正发送两张图片给视觉模型。
    返回值应为模型原样返回的 JSON 字符串，或具有三个键的字典：
      {'preferred': 'a'|'b'|'tie', 'confidence': 0.0~1.0, 'reason': '文字'}

    从 config['vlm'] 读取 model_id、timeout_seconds、backend_options；
    服务完整 URL 和密钥默认取 PHOTO_VLM_ENDPOINT / PHOTO_VLM_API_KEY。
    backend_options 可通过 endpoint_env / api_key_env 指定其他环境变量名。
    发生超时/限流/暂时不可用时分别抛 ModelTimeout / RateLimited /
    ServiceUnavailable；权重或客户端不可用时抛 ModelUnavailable。

    注意：纯语言模型不能看到本地路径本身，后端必须真正传输图片内容。
    """
    options = config["vlm"].get("backend_options", {})
    endpoint = os.environ.get(options.get("endpoint_env", "PHOTO_VLM_ENDPOINT"), "")
    api_key = os.environ.get(options.get("api_key_env", "PHOTO_VLM_API_KEY"), "")
    if not endpoint:
        raise ModelUnavailable("未配置视觉服务：请设置 PHOTO_VLM_ENDPOINT（Chat Completions 兼容接口完整 URL）")
    if not endpoint.startswith(("https://", "http://")):
        raise ModelUnavailable("视觉服务 URL 须使用 http:// 或 https://")

    def image_url(path):
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
            else:
                rgb = oriented.convert("RGB")
            rgb.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            rgb.save(buffer, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    payload = {"model": config["vlm"]["model_id"], "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [
            {"type": "text", "text": user_prompt + "\n第一张是照片A，第二张是照片B。"},
            {"type": "image_url", "image_url": {"url": image_url(image_a_path)}},
            {"type": "image_url", "image_url": {"url": image_url(image_b_path)}}]}]}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=config["vlm"].get("timeout_seconds", 30)) as response:
            body = response.read(2_000_001)
        if len(body) > 2_000_000:
            raise ValueError("视觉服务响应过大")
        data = json.loads(body)
        return data["choices"][0]["message"]["content"]
    except error.HTTPError as exc:
        # 错误正文可能包含请求或授权数据，不写入日志。
        if exc.code == 429:
            raise RateLimited("视觉服务限流") from None
        if exc.code in (408, 504):
            raise ModelTimeout("视觉服务超时") from None
        if exc.code >= 500:
            raise ServiceUnavailable(f"视觉服务 HTTP {exc.code}") from None
        if exc.code in (401, 403, 404):
            raise ModelUnavailable(f"视觉服务不可用或未获授权：HTTP {exc.code}") from None
        raise InferenceFailed(f"视觉服务 HTTP {exc.code}") from None
    except (socket.timeout, TimeoutError):
        raise ModelTimeout("视觉服务请求超时") from None
    except error.URLError:
        raise ServiceUnavailable("无法连接视觉服务") from None
    except (KeyError, IndexError, TypeError):
        raise ValueError("视觉服务响应缺少 choices[0].message.content") from None


def _error(code: str, message: str, context: dict | None = None, *,
           retryable: bool = False) -> dict:
    return {"code": code, "module": "vlm_eval", "message": message,
            "retryable": bool(retryable), "context": context or {}}


def _result(request: dict, data: dict | None, *,
            reason: str, errors: list[dict] | None = None) -> dict:
    errors = errors or []
    return {"schema_version": SCHEMA_VERSION,
            "status": "ok" if data is not None else "error",
            "reason": reason,
            "errors": errors,
            "data": data,
            "request": request}


def _safe_request(image_a: Any, image_b: Any) -> dict:
    """即使传入记录不合格，也保留可定位的 request，不猜测图片路径。"""
    a = image_a if type(image_a) is dict else {}
    b = image_b if type(image_b) is dict else {}
    group = a.get("group_id") if text(a.get("group_id")) else b.get("group_id")
    if not text(group):
        group = "__invalid_group__"  # 仅错误结果定位用途

    def ref(candidate: dict, fallback: str) -> dict:
        return {"group_id": group,
                "image_id": candidate.get("image_id") if text(candidate.get("image_id")) else fallback,
                "crop_id": candidate.get("crop_id")
                if type(candidate.get("crop_id")) is int and candidate["crop_id"] >= 0 else 0}

    return {"group_id": group,
            "image_a": ref(a, "__invalid_a__"),
            "image_b": ref(b, "__invalid_b__")}


def _validate_candidate(value: dict) -> None:
    required = {"group_id", "image_id", "image_path", "crop_id", "box",
                "image_width", "image_height", "crop_path", "is_original",
                "subject_coverage", "saliency_retention"}
    fields(value, required, {"metadata"})
    require(text(value["group_id"]) and text(value["image_id"]), "group_id / image_id 不能为空")
    require(type(value["crop_id"]) is int and value["crop_id"] >= 0,
            "crop_id 必须是非负整数")
    w, h, b = value["image_width"], value["image_height"], value["box"]
    require(type(w) is int and w > 0 and type(h) is int and h > 0, "原图尺寸非法")
    require(type(b) is list and len(b) == 4 and all(type(x) is int for x in b),
            "box 必须是四个整数的列表")
    require(0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h, "候选取景框越界")
    require(value["is_original"] is (value["crop_id"] == 0), "原图标记与 crop_id 不一致")
    relative_path(value["image_path"])
    relative_path(value["crop_path"])
    if value["crop_id"] == 0:
        require(value["crop_path"] == value["image_path"] and b == [0, 0, w, h],
                "原图候选必须使用完整原图及原路径")
    else:
        require(b != [0, 0, w, h], "不允许重复的完整原图裁剪")
    for key in ("subject_coverage", "saliency_retention"):
        x = value[key]
        require(x is None or (type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1),
                f"{key} 必须是 null 或 [0,1] 数值")


def _resolve_image(candidate: dict) -> Path:
    p = (PROJECT_ROOT / candidate["crop_path"]).resolve()
    require(p.is_relative_to(PROJECT_ROOT), "候选路径逃逸项目根目录")
    require(p.suffix.lower() in {".jpg", ".jpeg", ".png"}, "模型输入只能是JPEG/PNG")
    if not p.is_file():
        raise ContractError("图片不存在：" + candidate["crop_path"], "IMAGE_NOT_FOUND")
    return p


def _validate_vlm_config(config: dict) -> tuple[str, str, int]:
    require(type(config) is dict, "config 必须是字典", "INVALID_CONFIG")
    require(config.get("schema_version") == SCHEMA_VERSION, "schema_version 必须为1.0", "INVALID_CONFIG")
    v = config.get("vlm")
    require(type(v) is dict, "缺少 vlm 配置", "INVALID_CONFIG")
    require(v.get("enabled") is True, "VLM未启用，不应调用本函数", "INVALID_CONFIG")
    require(text(v.get("model_id")) and v["model_id"] != "pending", "需要实际 model_id", "INVALID_CONFIG")
    require(text(v.get("prompt_id")), "需要有效 prompt_id", "INVALID_CONFIG")
    timeout = v.get("timeout_seconds", 30)
    retries = v.get("max_retries", 2)
    require(type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0,
            "timeout_seconds 必须是正数", "INVALID_CONFIG")
    require(type(retries) is int and 0 <= retries <= 2, "max_retries 必须是0～2", "INVALID_CONFIG")
    if "backend_options" in v:
        require(type(v["backend_options"]) is dict, "backend_options 必须是字典", "INVALID_CONFIG")
    return v["model_id"], v["prompt_id"], retries


def _parse_model_response(raw: str | dict) -> dict:
    if type(raw) is str:
        try:
            decoded = json.loads(raw, parse_constant=lambda val: (_ for _ in ()).throw(ValueError(val)))
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("模型没有返回合法JSON对象") from exc
    else:
        decoded = raw
    if type(decoded) is not dict or set(decoded) != {"preferred", "confidence", "reason"}:
        raise ValueError("模型输出必须恰好包含 preferred、confidence、reason")
    preferred, confidence, reason = decoded["preferred"], decoded["confidence"], decoded["reason"]
    if preferred not in ("a", "b", "tie") or type(preferred) is not str:
        raise ValueError("preferred 只能是小写 a、b 或 tie")
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence 必须是0～1之间的有限数字")
    if not text(reason):
        raise ValueError("reason 必须是非空字符串")
    return {"preferred": preferred, "confidence": float(confidence), "reason": reason}


def compare_images(image_a: dict, image_b: dict, prompt: str, config: dict) -> dict:
    """比较同场景两个不同原始照片的代表候选，返回接口v1.0结果信封。

    本函数不决定最终排序，置信度 > 0.7 是否采纳由组长的 rank.py 处理。
    模型未接入时，明确返回 MODEL_UNAVAILABLE，而不是编造 a/b 偏好。
    """
    request = _safe_request(image_a, image_b)
    context = {"group_id": request["group_id"],
               "image_a": request["image_a"], "image_b": request["image_b"]}
    try:
        _validate_candidate(image_a)
        _validate_candidate(image_b)
        require(image_a["group_id"] == image_b["group_id"], "只能比较同组图片")
        require(image_a["image_id"] != image_b["image_id"], "不能比较同一原图的两个候选")
        request = {"group_id": image_a["group_id"],
                   "image_a": candidate_ref(image_a), "image_b": candidate_ref(image_b)}
        context = {"group_id": request["group_id"],
                   "image_a": request["image_a"], "image_b": request["image_b"]}
        require(text(prompt), "prompt 必须非空")
        model_id, prompt_id, max_retries = _validate_vlm_config(config)
        path_a, path_b = _resolve_image(image_a), _resolve_image(image_b)
    except ContractError as exc:
        return _result(request, None, reason=str(exc),
                       errors=[_error(exc.code, str(exc), context)])

    for attempt in range(1, max_retries + 2):
        try:
            raw = _invoke_model(path_a, path_b, SYSTEM_PROMPT, prompt, config)
            parsed = _parse_model_response(raw)
            data = {"group_id": request["group_id"],
                    "image_a": request["image_a"],
                    "image_b": request["image_b"],
                    **parsed, "model_id": model_id, "prompt_id": prompt_id,
                    "attempts": attempt}
            result = _result(request, data, reason="VLM成对比较完成")
            validate_comparison(result, request["group_id"])
            return result
        except ModelUnavailable as exc:
            return _result(request, None, reason="真实视觉模型尚不可用",
                           errors=[_error("MODEL_UNAVAILABLE", str(exc), context)])
        except (ModelTimeout, TimeoutError, RateLimited, ServiceUnavailable, ConnectionError) as exc:
            if isinstance(exc, (ModelTimeout, TimeoutError)):
                code = "MODEL_TIMEOUT"
            elif isinstance(exc, RateLimited):
                code = "RATE_LIMITED"
            else:
                code = "SERVICE_UNAVAILABLE"
            if attempt <= max_retries:
                time.sleep(attempt)  # 依照接口约定依次等待1秒和2秒
                continue
            return _result(request, None, reason=f"VLM调用失败（尝试{attempt}次）",
                           errors=[_error(code, str(exc) or "模型服务暂不可用", context, retryable=True)])
        except InferenceFailed as exc:
            return _result(request, None, reason="模型推理失败",
                           errors=[_error("INFERENCE_FAILED", str(exc), context)])
        except (ValueError, ContractError) as exc:
            # 严格拒绝非法模型输出，不补造分数、置信度，也不把未知字符串猜为图片ID。
            return _result(request, None, reason="模型输出格式无效",
                           errors=[_error("INVALID_MODEL_RESPONSE", str(exc), context)])

    raise AssertionError("不应到达的重试循环出口")
