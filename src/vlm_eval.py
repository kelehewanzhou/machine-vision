"""成员4：VLM 双图偏好比较模块（接口 v1.0，真实在线 API）。

适用项目：基于图像质量评价与多模态视觉理解的智能选片系统。
公共接口：compare_images(image_a, image_b, prompt, config) -> ComparisonResult

当前版本：使用 OpenAI 兼容的 Chat Completions 视觉接口传输双图。
不含 API Key、不生成假的偏好结果；未配置时返回 MODEL_UNAVAILABLE。
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
import math
import os
import socket
import time
from urllib import error as urlerror, request as urlrequest
from urllib.parse import urlsplit
from pathlib import Path
from typing import Any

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

__all__ = ["compare_images", "understand_image", "SYSTEM_PROMPT", "DEFAULT_PAIR_PROMPT", "SINGLE_IMAGE_PROMPT", "DEFAULT_SINGLE_PROMPT"]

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


def _image_as_data_url(path: Path) -> str:
    """压缩单张本地图片为 JPEG，减少视觉 token 与请求体积。"""
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise ModelUnavailable("缺少 Pillow，请安装：py -3.11 -m pip install pillow") from exc
    try:
        with Image.open(path) as original:
            picture = ImageOps.exif_transpose(original)
            picture.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            if picture.mode in ("RGBA", "LA") or "transparency" in picture.info:
                rgba = picture.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, "white")
                canvas.paste(rgba, mask=rgba.getchannel("A"))
                picture = canvas
            else:
                picture = picture.convert("RGB")
            buffer = BytesIO()
            picture.save(buffer, format="JPEG", quality=86, optimize=True)
    except (OSError, ValueError) as exc:
        raise InferenceFailed("本地图片无法读取或压缩") from exc
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _invoke_model(image_a_path: Path, image_b_path: Path,
                  system_prompt: str, user_prompt: str, config: dict) -> str | dict:
    """调用兼容 OpenAI Chat Completions 的在线 VLM，发送图片而非本地路径。"""
    vlm = config["vlm"]
    options = vlm.get("backend_options") or {}
    key_env = options.get("api_key_env", "PHOTO_VLM_API_KEY")
    endpoint_env = options.get("endpoint_env", "PHOTO_VLM_ENDPOINT")
    if not isinstance(key_env, str) or not isinstance(endpoint_env, str):
        raise ModelUnavailable("VLM 环境变量名称配置有误")
    api_key = os.environ.get(key_env, "").strip()
    endpoint = os.environ.get(endpoint_env, "").strip()
    if not api_key:
        raise ModelUnavailable(f"没有检测到 API Key，请设置环境变量 {key_env}")
    if not endpoint:
        raise ModelUnavailable(f"没有检测到 API 地址，请设置环境变量 {endpoint_env}")
    parts = urlsplit(endpoint)
    if parts.scheme != "https" or not parts.netloc or parts.username or parts.password:
        raise ModelUnavailable("API 地址必须是正规的 HTTPS 端点")

    payload = {
        "model": vlm["model_id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": user_prompt + "\n以下按顺序提供照片A、照片B："},
                {"type": "text", "text": "照片A："},
                {"type": "image_url", "image_url": {"url": _image_as_data_url(image_a_path)}},
                {"type": "text", "text": "照片B："},
                {"type": "image_url", "image_url": {"url": _image_as_data_url(image_b_path)}},
            ]},
        ],
        "max_tokens": 350,
        "stream": False,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urlrequest.Request(
        endpoint, data=body, method="POST",
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urlrequest.urlopen(req, timeout=vlm["timeout_seconds"]) as resp:
            data = json.loads(resp.read(1024 * 1024).decode("utf-8"))
    except urlerror.HTTPError as exc:
        # 仅抽取服务端错误码与简短错误说明，不打印请求、图片或认证头。
        # 某些模型不支持 response_format=json_object，因此上方不强制传入该选项。
        provider_code, provider_message = "", ""
        if exc.code == 400:
            try:
                raw_error = json.loads(exc.read(4096).decode("utf-8", errors="replace"))
                error_info = raw_error.get("error", {}) if isinstance(raw_error, dict) else {}
                if isinstance(error_info, dict):
                    provider_code = str(error_info.get("code", ""))[:80]
                    provider_message = str(error_info.get("message", ""))[:350]
                # 防止服务端错误文本意外回显密钥。
                if api_key:
                    provider_code = provider_code.replace(api_key, "[REDACTED]")
                    provider_message = provider_message.replace(api_key, "[REDACTED]")
            except (ValueError, OSError):
                pass
        if exc.code == 429:
            raise RateLimited("API 已达到免费额度或频率限制（HTTP 429）") from exc
        if exc.code in (401, 402, 403, 404):
            raise ModelUnavailable(f"API 无权限、额度不足或模型不存在（HTTP {exc.code}）") from exc
        if exc.code in (408, 504):
            raise ModelTimeout(f"视觉模型请求超时（HTTP {exc.code}）") from exc
        if 500 <= exc.code <= 599:
            raise ServiceUnavailable(f"视觉模型服务暂时故障（HTTP {exc.code}）") from exc
        if exc.code == 400:
            detail = ": ".join(part for part in (provider_code, provider_message) if part)
            raise InferenceFailed("API 拒绝本次请求（HTTP 400）" + ("：" + detail if detail else "，请检查图片、模型ID及参数")) from exc
        raise InferenceFailed(f"API 拒绝本次请求（HTTP {exc.code}），请检查图片、模型ID及参数") from exc
    except (socket.timeout, TimeoutError) as exc:
        raise ModelTimeout("API 请求超时") from exc
    except (urlerror.URLError, ConnectionError) as exc:
        raise ServiceUnavailable("无法连接视觉模型服务，请检查网络或端点地址") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InferenceFailed("API 没有返回合法的 JSON 响应") from exc

    try:
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content
                              if isinstance(p, dict) and p.get("type") == "text")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型没有生成可解析的正文")
        return content
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise InferenceFailed("API 返回结构缺少 choices[0].message.content") from exc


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


# -------------------- 成员4补充：单图视觉理解 --------------------
# 此功能独立于组长的 compare_images / Top-K 排序，不改变现有接口。
SINGLE_IMAGE_PROMPT = (
    "请客观描述这张照片的可见内容，并分析其选片价值。只根据画面判断，"
    "不要根据文件名推断GT或猜测未出现的人物、地点和故事。"
    "返回且只返回一个合法JSON对象，键必须恰好为："
    '{"subject":"可见主体描述","composition":"构图分析",'
    '"lighting_color":"光线和色彩分析","strengths":["优点1"],'
    '"weaknesses":["不足1"],"suggestion":"改进或保留建议",'
    '"confidence":0.75}。'
    "优缺点各0到4条；没有依据时使用空列表，不要编造。"
    "confidence为本次描述的主观把握程度，范围0到1，不是照片质量分数，"
    "也不是经过校准的统计概率。请用简洁中文，不要输出Markdown代码块或额外内容。"
)


DEFAULT_SINGLE_PROMPT = "请分析本张照片，严格按预先约定的JSON字段返回结果。"


def _invoke_single_model(image_path: Path, system_prompt: str,
                         user_prompt: str, config: dict) -> str:
    """通过现有OpenAI兼容的聊天API发送【一张】图；不会传递密钥到日志。"""
    vlm = config["vlm"]
    options = vlm.get("backend_options") or {}
    key_env = options.get("api_key_env", "PHOTO_VLM_API_KEY")
    endpoint_env = options.get("endpoint_env", "PHOTO_VLM_ENDPOINT")
    if not isinstance(key_env, str) or not isinstance(endpoint_env, str):
        raise ModelUnavailable("环境变量配置无效")
    api_key = os.environ.get(key_env, "").strip()
    endpoint = os.environ.get(endpoint_env, "").strip()
    if not api_key or not endpoint:
        raise ModelUnavailable("没有检测到API Key或API地址，请先配置环境变量")
    parts = urlsplit(endpoint)
    if parts.scheme != "https" or not parts.netloc or parts.username or parts.password:
        raise ModelUnavailable("API地址必须为合法的HTTPS地址")

    payload = {
        "model": vlm["model_id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": _image_as_data_url(image_path)}},
            ]},
        ],
        "max_tokens": 700,
        "stream": False,
    }
    req = urlrequest.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urlrequest.urlopen(req, timeout=vlm["timeout_seconds"]) as response:
            data = json.loads(response.read(1024 * 1024).decode("utf-8"))
    except urlerror.HTTPError as exc:
        if exc.code == 429:
            raise RateLimited("API调用频率或额度限制（HTTP 429）") from exc
        if exc.code in (401, 402, 403, 404):
            raise ModelUnavailable(f"API权限、额度或模型不可用（HTTP {exc.code}）") from exc
        if exc.code in (408, 504):
            raise ModelTimeout(f"API请求超时（HTTP {exc.code}）") from exc
        if 500 <= exc.code < 600:
            raise ServiceUnavailable(f"API服务器暂时不可用（HTTP {exc.code}）") from exc
        raise InferenceFailed(f"单图理解请求被拒绝（HTTP {exc.code}），检查模型和图片格式") from exc
    except (socket.timeout, TimeoutError) as exc:
        raise ModelTimeout("API请求超时") from exc
    except (urlerror.URLError, ConnectionError) as exc:
        raise ServiceUnavailable("无法连接视觉模型API") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InferenceFailed("API返回内容不是合法JSON响应") from exc
    try:
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(x.get("text", "") for x in content
                              if isinstance(x, dict) and x.get("type") == "text")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型返回了空内容")
        return content
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise InferenceFailed("API缺少有效的模型回复正文") from exc


def _parse_single_response(raw: str | dict) -> dict:
    if type(raw) is str:
        try:
            decoded = json.loads(raw, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        except (ValueError, TypeError) as exc:
            raise ValueError("单图输出不是合法JSON对象") from exc
    else:
        decoded = raw
    required = {"subject", "composition", "lighting_color", "strengths",
                "weaknesses", "suggestion", "confidence"}
    if type(decoded) is not dict or set(decoded) != required:
        raise ValueError("单图输出字段不完整或包含未知字段")
    for key in ("subject", "composition", "lighting_color", "suggestion"):
        if not text(decoded[key]):
            raise ValueError(f"{key} 必须为非空文本")
    for key in ("strengths", "weaknesses"):
        arr = decoded[key]
        if type(arr) is not list or len(arr) > 4 or not all(text(s) for s in arr):
            raise ValueError(f"{key} 必须为0到4条非空文本列表")
    c = decoded["confidence"]
    if type(c) not in (int, float) or not math.isfinite(c) or not 0 <= c <= 1:
        raise ValueError("confidence 必须是0至1之间的有限数值")
    decoded["confidence"] = float(c)
    return decoded


def understand_image(image: dict, prompt: str, config: dict) -> dict:
    """单图理解：一个候选图 -> 主体/构图/色彩/优缺点/建议，不参与排名。

    与双图compare_images同样支持超时、重试和完整Result信封。
    """
    request = {"group_id": image.get("group_id") if type(image) is dict else None,
               "image": (candidate_ref(image) if type(image) is dict
                         and all(k in image for k in ("group_id", "image_id", "crop_id"))
                         else None)}
    context = {"group_id": request["group_id"], "image": request["image"]}
    try:
        _validate_candidate(image)
        require(text(prompt), "prompt 必须非空")
        model_id, _, max_retries = _validate_vlm_config(config)
        path = _resolve_image(image)
    except (ContractError, KeyError, TypeError, ValueError) as exc:
        code = exc.code if isinstance(exc, ContractError) else "INVALID_INPUT"
        return _result(request, None, reason="单图输入无效", errors=[_error(code, str(exc), context)])

    for attempt in range(1, max_retries + 2):
        try:
            raw = _invoke_single_model(path, SINGLE_IMAGE_PROMPT, prompt, config)
            fields_out = _parse_single_response(raw)
            data = {"group_id": image["group_id"], "image": candidate_ref(image),
                    **fields_out, "model_id": model_id, "prompt_id": "single_image_v1",
                    "attempts": attempt}
            return _result(request, data, reason="VLM单图理解完成")
        except ModelUnavailable as exc:
            return _result(request, None, reason="VLM不可用",
                           errors=[_error("MODEL_UNAVAILABLE", str(exc), context)])
        except (ModelTimeout, TimeoutError, RateLimited, ServiceUnavailable, ConnectionError) as exc:
            code = ("MODEL_TIMEOUT" if isinstance(exc, (ModelTimeout, TimeoutError))
                    else "RATE_LIMITED" if isinstance(exc, RateLimited)
                    else "SERVICE_UNAVAILABLE")
            if attempt <= max_retries:
                time.sleep(attempt)
                continue
            return _result(request, None, reason="单图API调用失败",
                           errors=[_error(code, str(exc), context, retryable=True)])
        except InferenceFailed as exc:
            return _result(request, None, reason="单图推理失败",
                           errors=[_error("INFERENCE_FAILED", str(exc), context)])
        except (ValueError, ContractError) as exc:
            return _result(request, None, reason="单图输出格式不符合要求",
                           errors=[_error("INVALID_MODEL_RESPONSE", str(exc), context)])

    raise AssertionError("不可达的重试出口")
