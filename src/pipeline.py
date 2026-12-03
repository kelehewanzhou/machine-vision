"""正式选片流程：crop → score → 粗排 → 可选 VLM → 最终排名 → 原子落盘。

路径始终相对项目根目录。默认禁用 NIMA/VLM，基础评分无需网络和模型下载。
select_scene 保留 v1.0 接口，并可选接收 GUI 的 progress/cancel 回调。
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback
from uuid import uuid4

from .contracts import (ContractError, SCHEMA_VERSION, candidate_key, fields,
                        json_value, number, relative_path, require, text,
                        validate_rank_config, validate_scored_candidate)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
__all__ = ["select_scene", "load_config", "PipelineCancelled"]


class PipelineCancelled(Exception):
    """调用方设置 cancel 后，在当前算法调用结束时协作退出。"""


def _path(relative):
    relative_path(relative)
    target = (PROJECT_ROOT / relative).resolve()
    require(target.is_relative_to(PROJECT_ROOT), "路径超出项目根目录")
    return target


def _safe_id(value, name):
    require(type(value) is str and re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None,
            f"{name} 只能包含字母、数字、下划线和连字符")


def _merge(base, overrides):
    require(type(overrides) is dict, "配置覆盖项必须为 dict", "INVALID_CONFIG")
    for key, value in overrides.items():
        require(key in base, f"未知配置项：{key}", "INVALID_CONFIG")
        if key == "backend_options":
            require(type(value) is dict, "backend_options 必须为 dict", "INVALID_CONFIG")
            base[key] = deepcopy(value)
        elif isinstance(base[key], dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def load_config(overrides=None):
    """递归合并默认配置，校验所有模块需要的类型和范围，不修改调用方。"""
    config = json.loads((PROJECT_ROOT / "configs/default.json").read_text(encoding="utf-8"))
    if overrides is not None:
        _merge(config, overrides)
    validate_rank_config(config)
    try:
        from .crop import CropConfig
        CropConfig.from_dict(config["crop"])
        require(type(config["image"]["max_image_pixels"]) is int
                and config["image"]["max_image_pixels"] > 0, "max_image_pixels 必须为正整数")
        score = config["score"]
        for name in ("normalization_id", "scoring_profile_id"):
            require(text(score[name]) and score[name] != "pending", f"{name} 必须为实际版本标识")
        require(type(score["aesthetic_enabled"]) is bool, "aesthetic_enabled 必须为布尔值")
        require(score["model_id"] in (None, "nima"), "当前仅支持 nima 美学模型")
        if score["aesthetic_enabled"]:
            require(score["model_id"] == "nima", "启用美学评分时 model_id 须为 nima")
        require(score["backend_options"] == {}, "当前评分模块不接受额外 backend_options")
        vlm = config["vlm"]
        require(number(vlm["timeout_seconds"]) and vlm["timeout_seconds"] > 0,
                "timeout_seconds 必须为正数")
        require(type(vlm["max_retries"]) is int and 0 <= vlm["max_retries"] <= 2,
                "max_retries 必须为 0～2")
        require(vlm["model_id"] is None or text(vlm["model_id"]), "vlm.model_id 非法")
        require(text(vlm["prompt_id"]), "prompt_id 不能为空")
        require(type(vlm["backend_options"]) is dict, "vlm.backend_options 必须为 dict")
        require(set(vlm["backend_options"]) <= {"endpoint_env", "api_key_env"},
                "VLM backend_options 仅支持 endpoint_env / api_key_env")
        require(all(text(value) for value in vlm["backend_options"].values()),
                "VLM 环境变量名必须为非空字符串")
        if config["runtime"]["run_id"] is not None:
            _safe_id(config["runtime"]["run_id"], "runtime.run_id")
    except (ContractError, ValueError) as exc:
        raise ContractError(str(exc), "INVALID_CONFIG") from exc
    return config


def _error(code, message, context=None, module="pipeline"):
    return {"code": code, "module": module, "message": message,
            "retryable": False, "context": context or {}}


def _result(data, reason, errors):
    # 保留具体模块错误，同时去掉粗排/终排重复报告的同一错误。
    errors = list({json.dumps(e, sort_keys=True, ensure_ascii=False): e for e in errors}.values())
    return {"schema_version": SCHEMA_VERSION,
            "status": "error" if data is None else "partial" if errors else "ok",
            "reason": reason, "errors": errors, "data": data}


def _atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(value)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def select_scene(group_id, images, config=None, *, run_id=None, progress=None, cancel=None):
    """返回 Result[PipelineOutput]。单图/候选失败隔离；全部失败返回 error。

    images 为至少两项 {group_id, image_id, image_path}，外部图片请先由 GUI 导入。
    同一个 run_id 不允许覆盖已有运行。cancel 为 threading.Event 兼容对象。
    """
    try:
        _safe_id(group_id, "group_id")
        config = load_config(config)
        images = deepcopy(images)
        require(type(images) is list, "images 必须为列表")
        require(len(images) >= 2, "请提供同一场景的至少两张照片", "INSUFFICIENT_IMAGES")
        seen = set()
        for image in images:
            fields(image, {"group_id", "image_id", "image_path"})
            require(image["group_id"] == group_id, "输入照片不属于当前场景")
            _safe_id(image["image_id"], "image_id")
            require(image["image_id"] not in seen, "原图 ID 重复", "DUPLICATE_ID")
            seen.add(image["image_id"])
            _path(image["image_path"])
        if run_id is None:
            run_id = config["runtime"]["run_id"] or ("run_" + uuid4().hex)
        _safe_id(run_id, "run_id")
        config["runtime"]["run_id"] = run_id
        run_dir = _path(f"outputs/{run_id}")
        require(not run_dir.exists(), "run_id 已存在，请使用新的运行 ID", "DUPLICATE_ID")
    except ContractError as exc:
        return _result(None, str(exc), [_error(exc.code, str(exc), exc.context)])
    except ImportError as exc:
        command = f'"{sys.executable}" -m pip install -r "{PROJECT_ROOT / "requirements-gui.txt"}"'
        return _result(None, "当前 Python 环境缺少算法依赖，详情见日志中的安装命令",
                       [_error("MODEL_UNAVAILABLE", f"缺少依赖：{exc.name}；请在当前环境安装：{command}",
                               {"python_executable": sys.executable, "missing_module": exc.name})])

    base = f"outputs/{run_id}"
    scene_base = f"{base}/scenes/{group_id}"
    artifacts = {"result_path": f"{scene_base}/result.json",
                 "candidates_path": f"{scene_base}/candidates.jsonl",
                 "comparisons_path": f"{scene_base}/comparisons.jsonl",
                 "log_path": f"{base}/logs/events.jsonl"}
    events, outcomes, comparisons, errors, scored = [], [], [], [], []

    def log(module, code, message, context=None, **extra):
        events.append({"time": datetime.now(timezone.utc).isoformat(), "run_id": run_id,
                       "module": module, "level": "INFO" if code == "OK" else "WARNING",
                       "group_id": group_id, "code": code, "message": message,
                       "context": context or {}, **extra})

    def checkpoint(current, total, message):
        if cancel is not None and cancel.is_set():
            raise PipelineCancelled("选片已取消；已完成的中间文件保留在运行目录。")
        if progress is not None:
            progress(current, total, message)

    def invoke(module, context, function):
        try:
            outcome = function()
            json_value(outcome)
        except Exception as exc:
            # 不记录完整配置/授权头。异常堆栈记录调用位置和类型。
            stack = "".join(traceback.format_tb(exc.__traceback__))
            log(module, "INTERNAL_ERROR", type(exc).__name__, context, traceback=stack)
            outcome = _result(None, f"{module} 运行异常",
                              [_error("INTERNAL_ERROR", f"{module}: {type(exc).__name__}", context, module)])
        for error in outcome["errors"]:
            log(error["module"], error["code"], error["message"], error["context"])
        errors.extend(outcome["errors"])
        return outcome

    def persist(result):
        try:
            log("pipeline", "OK" if result["status"] == "ok" else result["status"].upper(),
                result["reason"])
            for name, rows in (("candidates_path", outcomes), ("comparisons_path", comparisons),
                               ("log_path", events)):
                _atomic(_path(artifacts[name]), "".join(_json(row) + "\n" for row in rows))
            _atomic(_path(artifacts["result_path"]), _json(result))
            return result
        except OSError:
            failure = _result(None, "结果写出失败，请检查磁盘空间和目录权限",
                              [*result["errors"], _error("OUTPUT_WRITE_FAILED", "必要产物无法完整写出",
                                                         {"group_id": group_id, "run_id": run_id})])
            try:
                log("pipeline", "OUTPUT_WRITE_FAILED", failure["reason"])
                _atomic(_path(artifacts["log_path"]), "".join(_json(row) + "\n" for row in events))
            except OSError:
                pass  # 已返回 OUTPUT_WRITE_FAILED，无法落盘不再掩盖业务错误。
            return failure

    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except OSError:
        return _result(None, "无法创建运行目录", [_error("OUTPUT_WRITE_FAILED", "运行目录不可写")])

    # 快照仅保存公开算法参数，后端私有选项不进入日志。
    snapshot = deepcopy(config)
    for section in ("crop", "score", "vlm"):
        snapshot[section]["backend_options"] = {}
    log("pipeline", "OK", "开始正式算法流程", config=snapshot)
    try:
        from . import crop, score, rank, vlm_eval
        total = len(images)
        for index, image in enumerate(images):
            context = {"group_id": group_id, "image_id": image["image_id"]}
            checkpoint(index, total, f"生成候选 {index + 1}/{total}：{image['image_id']}")
            generated = invoke("crop", context, lambda: crop.generate_candidates(
                image["image_path"], image["image_id"], config, group_id=group_id))
            outcomes.append({**generated, "metadata": {"module": "crop", "context": context}})
            if generated["data"] is None:
                continue
            candidates = generated["data"]["candidates"]
            for position, candidate in enumerate(candidates, 1):
                checkpoint(index, total, f"评分照片 {index + 1}/{total} · 候选 {position}/{len(candidates)}")

                def evaluate():
                    outcome = score.score_candidate(candidate, config)
                    if outcome["data"] is not None:
                        validate_scored_candidate(outcome["data"], group_id)
                    return outcome

                outcome = invoke("score", {**context, "crop_id": candidate["crop_id"]}, evaluate)
                outcomes.append({**outcome, "metadata": {"module": "score",
                                                        "context": {**context, "crop_id": candidate["crop_id"]}}})
                if outcome["data"] is not None:
                    scored.append(outcome["data"])
            checkpoint(index + 1, total, f"照片 {index + 1}/{total} 评分完成")

        checkpoint(total, total, "生成照片排名…")
        coarse = rank.rank_scene(group_id, scored, config)
        if coarse["data"] is None:
            return persist(_result(None, coarse["reason"], [*errors, *coarse["errors"]]))
        plan = rank.build_comparison_plan(group_id, scored, config)
        if plan["data"] is None:
            return persist(_result(None, plan["reason"], [*errors, *plan["errors"]]))
        by_key = {candidate_key(c): c for c in scored}
        candidate_fields = {"group_id", "image_id", "image_path", "crop_id", "box", "image_width",
                            "image_height", "crop_path", "is_original", "subject_coverage",
                            "saliency_retention", "metadata"}
        for index, request in enumerate(plan["data"], 1):
            checkpoint(total, total, f"VLM 复核 {index}/{len(plan['data'])}…")
            a, b = [{k: v for k, v in by_key[candidate_key(request[side])].items()
                     if k in candidate_fields} for side in ("image_a", "image_b")]
            comparison = invoke("vlm_eval", request, lambda: vlm_eval.compare_images(
                a, b, vlm_eval.DEFAULT_PAIR_PROMPT, config))
            if "request" not in comparison:
                comparison["request"] = request
            comparisons.append(comparison)
        checkpoint(total, total, "保存最终排名和评分结果…")
        final = rank.rank_scene(group_id, scored, config, vlm_results=comparisons)
        if final["data"] is None:
            return persist(_result(None, final["reason"], [*errors, *final["errors"]]))
        errors.extend(final["errors"])
        scene = final["data"]
        skipped = total - len(scene["ranking"])
        if errors:
            scene["reason"] += f" 本次含评分缺失或功能降级，跳过 {skipped} 张照片；详情见运行日志。"
        result = _result({"run_id": run_id, "scene": scene, "artifacts": artifacts}, scene["reason"], errors)
        return persist(result)
    except PipelineCancelled:
        log("pipeline", "CANCELLED", "用户取消选片")
        _atomic(_path(artifacts["log_path"]), "".join(_json(row) + "\n" for row in events))
        raise
    except Exception as exc:
        log("pipeline", "INTERNAL_ERROR", type(exc).__name__,
            traceback="".join(traceback.format_tb(exc.__traceback__)))
        return persist(_result(None, "选片流程异常，详情见运行日志",
                               [*errors, _error("INTERNAL_ERROR", type(exc).__name__)]))
