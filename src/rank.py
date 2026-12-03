"""综合排序，遵循 docs/interfaces.md v1.0；仅依赖 Python 标准库。

rank_scene 不读取图像、不调用模型，也不重算/覆盖 score 的 total_score。
后续 pipeline 的接入顺序：
    coarse = rank_scene(group_id, scored_candidates, config)
    plan = build_comparison_plan(group_id, scored_candidates, config)
    # 按 plan['data'] 顺序调用 vlm_eval.compare_images，保留完整结果信封。
    final = rank_scene(group_id, scored_candidates, config, vlm_results=results)
两个阶段使用同一份已评分候选；crop/score/VLM 的调用与持久化属于 pipeline。
calculate_total_score 提供独立的五维加权工具，供评分模块接入时使用；
rank_scene 本身不会调用它。原始指标的固定校准仍由 score 负责。
"""

from __future__ import annotations

from copy import deepcopy
import math

from .contracts import (
    ContractError, DIMENSIONS, SCHEMA_VERSION, candidate_key, candidate_ref, fields,
    number, require, text, validate_comparison, validate_rank_config,
    validate_scored_candidate, validate_weights,
)

__all__ = ["rank_scene", "rank_scene_with_vlm", "build_comparison_plan",
           "calculate_total_score"]


def _error(code, message, context=None, module="rank"):
    return {"code": code, "module": module, "message": message,
            "retryable": False, "context": {} if context is None else context}


def _result(data, reason, errors=()):
    return {"schema_version": SCHEMA_VERSION,
            "status": "error" if data is None else ("partial" if errors else "ok"),
            "reason": reason, "errors": deepcopy(list(errors)), "data": data}


def _invalid(exc):
    return _result(None, str(exc), [_error(exc.code, str(exc), exc.context)])


def calculate_total_score(scores: dict, weights: dict) -> dict:
    """对五维标准分加权，返回统一信封，不进行组内校准。

    scores/weights 均使用 sharpness/exposure/color/aesthetic/composition 五个键。
    标准分为 [0,100] 或 None；缺失维度权重重分配。data 含 total_score、
    effective_weights、score_status。此工具不生成或冒充完整 ScoredCandidate。
    """
    try:
        try:
            validate_weights(weights)
        except ContractError as exc:
            raise ContractError(str(exc), "INVALID_CONFIG") from exc
        fields(scores, set(DIMENSIONS))
        require(all(value is None or number(value, 0, 100) for value in scores.values()),
                "五维标准分必须是 null 或 [0,100] 有限数")
        available_weight = math.fsum(weights[d] for d in DIMENSIONS if scores[d] is not None)
        require(available_weight > 0, "可用维度没有正权重，无法计算综合分", "NO_VALID_CANDIDATES")
        effective = {d: weights[d] / available_weight if scores[d] is not None else 0.0
                     for d in DIMENSIONS}
        total = math.fsum(effective[d] * scores[d] for d in DIMENSIONS if scores[d] is not None)
        # 只修正加权求和在端点处的机器浮点误差，不截断非法输入。
        total = min(100.0, max(0.0, total))
        missing = [d for d in DIMENSIONS if scores[d] is None]
        errors = [_error("INFERENCE_FAILED", "缺失评分维度，已重分配有效权重",
                         {"dimensions": missing}, module="score")] if missing else []
        reason = "五维综合分计算完成" if not missing else "部分维度缺失，已采用其余维度计算综合分"
        return _result({"total_score": total, "effective_weights": effective,
                        "score_status": "partial" if missing else "ok"}, reason, errors)
    except ContractError as exc:
        return _invalid(exc)


def _prepare(group_id, scored_candidates, config):
    validate_rank_config(config)
    require(text(group_id), "group_id 必须为非空字符串")
    require(type(scored_candidates) is list, "scored_candidates 必须是列表")
    require(bool(scored_candidates), "没有有效评分候选", "NO_VALID_CANDIDATES", {"group_id": group_id})
    seen, grouped, profiles, errors = set(), {}, set(), []
    for candidate in scored_candidates:
        try:
            validate_scored_candidate(candidate, group_id)
        except ContractError as exc:
            # effective_weights 是输入记录；其非法属于 INVALID_INPUT，而非系统配置错误。
            context = {"group_id": group_id}
            if type(candidate) is dict:
                if text(candidate.get("image_id")):
                    context["image_id"] = candidate["image_id"]
                if type(candidate.get("crop_id")) is int and candidate["crop_id"] >= 0:
                    context["crop_id"] = candidate["crop_id"]
            raise ContractError(str(exc), "INVALID_INPUT", context) from exc
        key = candidate_key(candidate)
        context = candidate_ref(candidate)
        require(key not in seen, "候选主键重复", "DUPLICATE_ID", context)
        seen.add(key)
        require(config["mode"] != "best_original" or candidate["crop_id"] == 0,
                "best_original 不接受裁剪候选", context=context)
        profiles.add((candidate["normalization_id"], candidate["scoring_profile_id"]))
        siblings = grouped.setdefault(candidate["image_id"], [])
        if siblings:
            require(all(candidate[name] == siblings[0][name]
                        for name in ("image_path", "image_width", "image_height")),
                    "同一原图的路径或尺寸不一致", context=context)
        siblings.append(candidate)
        if candidate["score_status"] == "partial":
            missing = [d for d in DIMENSIONS if candidate[f"{d}_score"] is None]
            errors.append(_error("INFERENCE_FAILED", "候选评分存在降级，保留可用综合分",
                                 {**context, "dimensions": missing}, module="score"))
    require(len(profiles) == 1, "同组候选的 normalization_id 或 scoring_profile_id 不一致")

    representatives = []
    for image_id, siblings in grouped.items():
        best = min(siblings, key=lambda c: (-c["total_score"], not c["is_original"], c["crop_id"]))
        original = next((c for c in siblings if c["crop_id"] == 0), None)
        if original is None:
            errors.append(_error("INFERENCE_FAILED", "原图评分缺失，使用有效裁剪代表该原图",
                                 {"group_id": group_id, "image_id": image_id, "crop_id": 0}, module="score"))
        elif best["total_score"] - original["total_score"] < config["rank"]["prefer_original_threshold"]:
            best = original
        representatives.append(best)
    representatives.sort(key=lambda c: (-c["total_score"], c["image_id"], c["crop_id"]))
    if len(representatives) == 1:
        errors.append(_error("INSUFFICIENT_IMAGES", "仅剩一张有效原图，仍返回推荐",
                             {"group_id": group_id}))
    return representatives, errors


def _comparison_plan(representatives, config):
    if not config["vlm"]["enabled"]:
        return []
    top = representatives[:config["rank"]["top_k"]]
    return [{"group_id": a["group_id"], "image_a": candidate_ref(a), "image_b": candidate_ref(b)}
            for a, b in zip(top, top[1:])
            if abs(a["total_score"] - b["total_score"]) < config["rank"]["score_gap_threshold"]]


def build_comparison_plan(group_id: str, scored_candidates: list[dict], config: dict) -> dict:
    """返回 Result[list[request]]，供 pipeline 按冻结顺序调用 VLM。

    计划仅使用粗排 Top-K 的原始相邻对；VLM 关闭时 data=[]。
    缺省比较结果不视为模型失败，失败状态必须由实际 ComparisonResult 传入。
    """
    try:
        representatives, errors = _prepare(group_id, scored_candidates, config)
        return _result(_comparison_plan(representatives, config), "已生成冻结的 Top-K 相邻比较计划", errors)
    except ContractError as exc:
        return _invalid(exc)


def rank_scene_with_vlm(
    group_id: str, scored_candidates: list[dict], config: dict, *, prompt: str | None = None,
) -> dict:
    """Run the frozen Top-K VLM comparisons, then return the final ranking.

    Cropping and scoring stay upstream. This orchestration helper only connects
    the scored candidates to ``vlm_eval.compare_images`` and passes every full
    ComparisonResult to ``rank_scene`` for validation and preference reranking.
    """
    plan_result = build_comparison_plan(group_id, scored_candidates, config)
    if plan_result["data"] is None:
        return plan_result

    requests = plan_result["data"]
    candidates_by_key = {candidate_key(c): c for c in scored_candidates
                         if type(c) is dict and {"group_id", "image_id", "crop_id"} <= c.keys()}
    comparisons = []
    if requests:
        # Import lazily so callers of the pure ranking API need no VLM runtime.
        from . import vlm_eval

        pair_prompt = vlm_eval.DEFAULT_PAIR_PROMPT if prompt is None else prompt
        for request in requests:
            image_a = candidates_by_key[candidate_key(request["image_a"])]
            image_b = candidates_by_key[candidate_key(request["image_b"])]
            comparisons.append(vlm_eval.compare_images(image_a, image_b, pair_prompt, config))

    return rank_scene(group_id, scored_candidates, config, vlm_results=comparisons)


def _pair(request):
    return frozenset((candidate_key(request["image_a"]), candidate_key(request["image_b"])))


def rank_scene(
    group_id: str, scored_candidates: list[dict], config: dict,
    *, vlm_results: list[dict] | None = None,
) -> dict:
    """返回 Result[SceneRanking]，支持 best_original / best_overall。

    只采纳冻结计划中 status=ok、confidence 严格大于阈值的 a/b 偏好，
    依计划顺序交换两候选当前位置，并写回完整排名。未计划比较/身份冲突
    拒绝，失败比较保留错误并降级。所有输出都与输入解除可变对象引用。
    """
    try:
        representatives, errors = _prepare(group_id, scored_candidates, config)
        require(vlm_results is None or type(vlm_results) is list, "vlm_results 必须是列表或 None")
        comparisons = [] if vlm_results is None else vlm_results
        plan = _comparison_plan(representatives, config)
        planned_pairs = {_pair(request) for request in plan}
        by_pair = {}
        for comparison in comparisons:
            validate_comparison(comparison, group_id)
            pair = _pair(comparison["request"])
            require(pair not in by_pair, "同一比较对重复（包括逆序）", "DUPLICATE_ID",
                    comparison["request"])
            require(pair in planned_pairs, "比较不属于冻结 Top-K 计划或不是代表候选",
                    context=comparison["request"])
            by_pair[pair] = comparison
            errors.extend(comparison["errors"])

        ordered = list(representatives)
        positions = {candidate_key(c): i for i, c in enumerate(ordered)}
        accepted = []
        for request in plan:
            comparison = by_pair.get(_pair(request))
            if comparison is None or comparison["status"] != "ok":
                continue
            data = comparison["data"]
            if (data["preferred"] == "tie"
                    or data["confidence"] <= config["rank"]["vlm_confidence_threshold"]):
                continue
            winner = candidate_key(data["image_a"] if data["preferred"] == "a" else data["image_b"])
            loser = candidate_key(data["image_b"] if data["preferred"] == "a" else data["image_a"])
            wi, li = positions[winner], positions[loser]
            if wi > li:
                ordered[wi], ordered[li] = ordered[li], ordered[wi]
                positions[winner], positions[loser] = li, wi
                accepted.append(data)

        applied = [candidate_key(c) for c in ordered] != [candidate_key(c) for c in representatives]
        low = min(c["total_score"] for c in representatives)
        high = max(c["total_score"] for c in representatives)
        ranked_fields = ("group_id", "image_id", "crop_id", "box", "crop_path", "is_original",
                         "total_score", "score_status")
        ranking = [{**{name: c[name] for name in ranked_fields}, "rank": index,
                    "group_normalized_score": 50.0 if high == low else
                    100 * (c["total_score"] - low) / (high - low)}
                   for index, c in enumerate(ordered, 1)]
        best = ordered[0]
        prefix = "依据可信 VLM 成对偏好调整后的排序" if applied else "依据五维加权综合分及确定性规则排序"
        reason = (f"{prefix}，选择原图 {best['image_id']} 的"
                  f"{'原图候选' if best['is_original'] else '裁剪候选 ' + str(best['crop_id'])}"
                  f"（综合分 {best['total_score']:.2f}）。")
        evidence = [d["reason"] for d in accepted
                    if best["image_id"] in (d["image_a"]["image_id"], d["image_b"]["image_id"])]
        if evidence:
            reason += " 已采纳的 VLM 证据：" + "；".join(evidence)
        if any(e["module"] == "score" for e in errors):
            reason += " 部分评分或原图候选缺失，已使用可用评分结果。"
        if any(c["status"] != "ok" for c in comparisons):
            reason += " 失败或降级的 VLM 比较未参与改序。"
        if len(ordered) == 1:
            reason += " 仅一张有效原图，无法进行图间比较。"
        scene = {"group_id": group_id, "mode": config["mode"],
                 "selected_image_id": best["image_id"], "selected_crop_id": best["crop_id"],
                 "selected_box": best["box"], "selected_crop_path": best["crop_path"],
                 "ranking": ranking, "candidates": scored_candidates, "comparisons": comparisons,
                 "vlm_applied": applied, "reason": reason}
        return _result(deepcopy(scene), reason, errors)
    except ContractError as exc:
        return _invalid(exc)
