"""使用固定分数核验排序契约；不依赖图像、crop 或 VLM 后端。"""

from copy import deepcopy
import itertools
import json
from pathlib import Path

import pytest

from src.contracts import DIMENSIONS, candidate_ref
from src.rank import build_comparison_plan, calculate_total_score, rank_scene, rank_scene_with_vlm


@pytest.fixture
def config():
    value = json.loads((Path(__file__).resolve().parents[1] / "configs/default.json").read_text(encoding="utf-8"))
    value["vlm"].update(enabled=True, model_id="test_fixture_v1")
    return value


def candidate(image_id, score=80, crop_id=0):
    image_path = f"data/raw/scene/{image_id}.jpg"
    return {
        "group_id": "scene", "image_id": image_id, "image_path": image_path,
        "crop_id": crop_id, "box": [0, 0, 100, 80] if not crop_id else [10, 10, 90, 70],
        "image_width": 100, "image_height": 80, "is_original": crop_id == 0,
        "crop_path": image_path if not crop_id else f"outputs/test/crops/scene/{image_id}/{crop_id}.png",
        "subject_coverage": None, "saliency_retention": None,
        "raw_scores": dict.fromkeys(DIMENSIONS, score),
        **{f"{d}_score": score for d in DIMENSIONS},
        "effective_weights": dict(zip(DIMENSIONS, (0.25, 0.2, 0.15, 0.2, 0.2))),
        "total_score": score, "score_status": "ok",
        "normalization_id": "fixture_norm_v1", "scoring_profile_id": "fixture_profile_v1",
    }


def comparison(a, b, preferred="b", confidence=0.9, failed=False):
    request = {"group_id": "scene", "image_a": candidate_ref(a), "image_b": candidate_ref(b)}
    return {
        "schema_version": "1.0", "status": "error" if failed else "ok",
        "reason": "比较失败" if failed else "比较完成", "request": request,
        "errors": [{"code": "MODEL_TIMEOUT", "module": "vlm_eval", "message": "超时",
                    "retryable": True, "context": deepcopy(request)}] if failed else [],
        "data": None if failed else {
            **deepcopy(request), "preferred": preferred, "confidence": confidence,
            "reason": "B 的主体细节更清楚", "model_id": "fixture_model", "prompt_id": "pairwise_v1", "attempts": 1,
        },
    }


def ids(result):
    return [c["image_id"] for c in result["data"]["ranking"]]


def assert_error(result, code="INVALID_INPUT"):
    assert result["status"] == "error" and result["data"] is None
    assert result["errors"][0]["code"] == code
    json.dumps(result, allow_nan=False)


def test_weighted_sum_and_missing_redistribution(config):
    weights = config["score"]["weights"]
    scores = dict(zip(DIMENSIONS, [80, 90, 70, 85, 75]))
    original = deepcopy((scores, weights))
    result = calculate_total_score(scores, weights)
    assert result["status"] == "ok" and result["data"]["total_score"] == pytest.approx(80.5)
    assert (scores, weights) == original
    scores["aesthetic"] = None
    result = calculate_total_score(scores, weights)
    assert result["status"] == "partial" and result["errors"]
    assert result["data"]["total_score"] == pytest.approx(79.375)
    assert result["data"]["effective_weights"] == pytest.approx(
        dict(zip(DIMENSIONS, [0.3125, 0.25, 0.1875, 0, 0.25])))


def test_unavailable_or_zero_weight_dimensions(config):
    scores = dict.fromkeys(DIMENSIONS)
    assert_error(calculate_total_score(scores, config["score"]["weights"]), "NO_VALID_CANDIDATES")
    weights = dict.fromkeys(DIMENSIONS, 0)
    weights["aesthetic"] = 1
    scores["sharpness"] = 100
    assert_error(calculate_total_score(scores, weights), "NO_VALID_CANDIDATES")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 101, True, "80"])
def test_weighted_sum_rejects_illegal_scores(config, bad):
    scores = dict.fromkeys(DIMENSIONS, 80)
    scores["color"] = bad
    assert_error(calculate_total_score(scores, config["score"]["weights"]))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, True, 0.8])
def test_invalid_weights(config, bad):
    weights = deepcopy(config["score"]["weights"])
    weights["sharpness"] = bad
    assert_error(calculate_total_score(dict.fromkeys(DIMENSIONS, 80), weights), "INVALID_CONFIG")


def test_original_mapping_full_ranking_and_no_mutation(config):
    candidates = [candidate("b", 78), candidate("a", 80), candidate("c", 60)]
    comparisons = [comparison(candidates[1], candidates[0])]
    original = deepcopy((candidates, comparisons, config))
    result = rank_scene("scene", candidates, config, vlm_results=comparisons)
    assert result["status"] == "ok" and ids(result) == ["b", "a", "c"]
    data = result["data"]
    assert data["selected_image_id"] == "b" and data["selected_crop_id"] == 0
    assert data["selected_box"] == [0, 0, 100, 80]
    assert data["vlm_applied"] and "最高" not in data["reason"]
    assert data["reason"] == result["reason"]
    assert [r["rank"] for r in data["ranking"]] == [1, 2, 3]
    assert (candidates, comparisons, config) == original
    data["ranking"][0]["box"][0] = 9
    data["comparisons"][0]["request"]["image_a"]["crop_id"] = 99
    data["candidates"][0]["raw_scores"]["color"] = 1
    assert (candidates, comparisons, config) == original


@pytest.mark.parametrize("gap,expected", [(2.999999, 0), (3, 1), (3.000001, 1)])
def test_original_preference_boundary(config, gap, expected):
    config["mode"] = "best_overall"
    result = rank_scene("scene", [candidate("a", 80), candidate("a", 80 + gap, 1), candidate("b", 70)], config)
    assert result["status"] == "ok"
    assert result["data"]["selected_image_id"] == "a"
    assert result["data"]["selected_crop_id"] == expected
    assert len(result["data"]["ranking"]) == 2


def test_representative_ties_and_original_mode_guard(config):
    originals = [candidate("a", 80), candidate("b", 70)]
    crops = [candidate("a", 80, 2), candidate("a", 80, 1)]
    assert_error(rank_scene("scene", originals + crops, config))
    config["mode"] = "best_overall"
    config["rank"]["prefer_original_threshold"] = 0
    assert rank_scene("scene", originals + crops, config)["data"]["selected_crop_id"] == 0
    result = rank_scene("scene", [originals[1], *crops], config)
    assert result["status"] == "partial" and result["data"]["selected_crop_id"] == 1
    assert result["data"]["selected_image_id"] == "a"


def test_many_crops_do_not_fill_top_k(config):
    config["mode"] = "best_overall"
    candidates = [candidate("a", 70), candidate("a", 90, 1), candidate("a", 89, 2),
                  candidate("a", 88, 3), candidate("b", 89), candidate("c", 88), candidate("d", 87)]
    plan = build_comparison_plan("scene", candidates, config)["data"]
    assert [(p["image_a"]["image_id"], p["image_b"]["image_id"]) for p in plan] == [("a", "b"), ("b", "c")]
    result = rank_scene("scene", candidates, config)
    assert ids(result) == ["a", "b", "c", "d"]
    assert [c["group_normalized_score"] for c in result["data"]["ranking"]] == pytest.approx([100, 200 / 3, 100 / 3, 0])


@pytest.mark.parametrize("gap,planned", [(4.999999, True), (5, False), (5.000001, False)])
def test_gap_threshold_uses_total_not_group_normalization(config, gap, planned):
    candidates = [candidate("a", 80), candidate("b", 80 - gap)]
    plan = build_comparison_plan("scene", candidates, config)
    assert bool(plan["data"]) == planned
    result = rank_scene("scene", candidates, config)
    assert [r["group_normalized_score"] for r in result["data"]["ranking"]] == [100, 0]
    assert result["data"]["ranking"][1]["total_score"] == 80 - gap


@pytest.mark.parametrize("confidence,swapped", [(0, False), (0.7, False), (0.700001, True), (1, True)])
def test_confidence_boundary(config, confidence, swapped):
    a, b = candidate("a", 80), candidate("b", 79)
    result = rank_scene("scene", [a, b], config, vlm_results=[comparison(a, b, confidence=confidence)])
    assert result["status"] == "ok"
    assert ids(result) == (["b", "a"] if swapped else ["a", "b"])
    assert result["data"]["vlm_applied"] == swapped


def test_tie_and_agreement_do_not_mark_applied(config):
    a, b = candidate("a", 80), candidate("b", 79)
    for preference in ("a", "tie"):
        result = rank_scene("scene", [a, b], config, vlm_results=[comparison(a, b, preference)])
        assert ids(result) == ["a", "b"] and not result["data"]["vlm_applied"]
        assert result["status"] == "ok"


def test_frozen_plan_processing_order_and_top_k_writeback(config):
    candidates = [candidate(name, 90 - i) for i, name in enumerate("abcd")]
    a, b, c, d = candidates
    results = [comparison(b, c), comparison(a, b)]  # 输入响应次序不决定处理次序。
    result = rank_scene("scene", candidates, config, vlm_results=results)
    assert ids(result) == ["c", "a", "b", "d"]
    # 逆序 request 有相同完整主键对，偏好仍以 request 中 a/b 的位置解释。
    reverse = comparison(b, a, preferred="a")
    assert ids(rank_scene("scene", candidates, config, vlm_results=[reverse])) == ["b", "a", "c", "d"]
    assert_error(rank_scene("scene", candidates, config, vlm_results=[comparison(a, c)]))
    assert_error(rank_scene("scene", candidates, config, vlm_results=[comparison(c, d)]))


def test_determinism_for_input_permutations(config):
    candidates = [candidate("中", 80), candidate("b", 80), candidate("a", 80)]
    for permutation in itertools.permutations(candidates):
        result = rank_scene("scene", list(permutation), config)
        assert ids(result) == ["a", "b", "中"]
        assert all(r["group_normalized_score"] == 50 for r in result["data"]["ranking"])


def test_failed_comparison_fallback_and_missing_result(config):
    a, b = candidate("a", 80), candidate("b", 79)
    failed = comparison(a, b, failed=True)
    result = rank_scene("scene", [a, b], config, vlm_results=[failed])
    assert result["status"] == "partial" and ids(result) == ["a", "b"]
    assert result["errors"] == failed["errors"]
    assert result["data"]["comparisons"] == [failed]
    for absent in (None, []):
        assert rank_scene("scene", [a, b], config, vlm_results=absent)["status"] == "ok"
    partial = comparison(a, b)
    partial.update(status="partial", errors=failed["errors"])
    result = rank_scene("scene", [a, b], config, vlm_results=[partial])
    assert result["status"] == "partial" and ids(result) == ["a", "b"]


def test_disabled_vlm_plan(config):
    config["vlm"]["enabled"] = False
    candidates = [candidate("a"), candidate("b", 79)]
    assert build_comparison_plan("scene", candidates, config)["data"] == []
    assert rank_scene("scene", candidates, config)["status"] == "ok"


def test_rank_scene_with_vlm_runs_frozen_plan_in_order(config, monkeypatch):
    from src import vlm_eval

    candidates = [candidate(name, score) for name, score in (("a", 80), ("b", 79), ("c", 78))]
    calls = []

    def compare(a, b, prompt, received_config):
        calls.append((a["image_id"], b["image_id"], prompt, received_config is config))
        return comparison(a, b)

    monkeypatch.setattr(vlm_eval, "compare_images", compare)
    result = rank_scene_with_vlm("scene", candidates, config)

    assert [(a, b) for a, b, _, _ in calls] == [("a", "b"), ("b", "c")]
    assert all(prompt == vlm_eval.DEFAULT_PAIR_PROMPT and same_config
               for _, _, prompt, same_config in calls)
    assert result["data"]["comparisons"] == [comparison(candidates[0], candidates[1]),
                                               comparison(candidates[1], candidates[2])]
    assert ids(result) == ["c", "a", "b"]


def test_single_image_partial_and_empty_error(config):
    result = rank_scene("scene", [candidate("a")], config)
    assert result["status"] == "partial"
    assert result["errors"][0]["code"] == "INSUFFICIENT_IMAGES"
    assert result["data"]["ranking"][0]["group_normalized_score"] == 50
    assert_error(rank_scene("scene", [], config), "NO_VALID_CANDIDATES")


def test_partial_score_propagation_even_for_nonrepresentative(config):
    config["mode"] = "best_overall"
    a, b, crop = candidate("a", 80), candidate("b", 75), candidate("a", 70, 1)
    crop.update(aesthetic_score=None, score_status="partial")
    crop["raw_scores"]["aesthetic"] = None
    crop["effective_weights"] = calculate_total_score(
        {d: crop[f"{d}_score"] for d in DIMENSIONS}, config["score"]["weights"])["data"]["effective_weights"]
    result = rank_scene("scene", [a, crop, b], config)
    assert result["status"] == "partial" and result["errors"][0]["module"] == "score"
    assert result["data"]["selected_crop_id"] == 0


@pytest.mark.parametrize("field,value", [
    ("group_id", "other"), ("crop_id", True), ("box", [0, 0, 101, 80]),
    ("image_width", True), ("is_original", False), ("total_score", float("nan")),
    ("sharpness_score", float("inf")), ("color_score", True), ("raw_scores", {}),
    ("score_status", "error"), ("normalization_id", "pending"),
    ("subject_coverage", 1.01), ("crop_path", "../bad.jpg"), ("image_path", "C:/bad.jpg"),
    ("metadata", {"invalid": Path("x")}), ("unknown", 1),
])
def test_rejects_malformed_candidates(config, field, value):
    a = candidate("a")
    a[field] = value
    assert_error(rank_scene("scene", [a, candidate("b", 79)], config))


def test_missing_fields_profiles_and_duplicates(config):
    a, b = candidate("a"), candidate("b", 79)
    for name in ("scoring_profile_id", "normalization_id"):
        bad = deepcopy(b)
        bad[name] += "_different"
        assert_error(rank_scene("scene", [a, bad], config))
    missing = deepcopy(a)
    del missing["raw_scores"]
    assert_error(rank_scene("scene", [missing, b], config))
    assert_error(rank_scene("scene", [a, deepcopy(a)], config), "DUPLICATE_ID")
    config["mode"] = "best_overall"
    crop = candidate("a", 85, 1)
    crop["image_path"] = "data/other.jpg"
    assert_error(rank_scene("scene", [a, crop, b], config))


@pytest.mark.parametrize("fault", ["confidence", "identity", "boolean_identity", "self", "missing", "preferred", "attempts", "status", "unknown"])
def test_rejects_malformed_comparisons(config, fault):
    a, b = candidate("a"), candidate("b", 79)
    bad = comparison(a, b)
    if fault == "confidence":
        bad["data"]["confidence"] = float("nan")
    elif fault == "identity":
        bad["data"]["image_a"]["crop_id"] = 1
    elif fault == "boolean_identity":
        bad["data"]["image_a"]["crop_id"] = False
    elif fault == "self":
        bad["request"]["image_b"] = deepcopy(bad["request"]["image_a"])
    elif fault == "missing":
        del bad["request"]
    elif fault == "preferred":
        bad["data"]["preferred"] = "b_id"
    elif fault == "attempts":
        bad["data"]["attempts"] = True
    elif fault == "status":
        bad["status"] = "partial"
    else:
        bad["extra"] = "unexpected"
    assert_error(rank_scene("scene", [a, b], config, vlm_results=[bad]))


def test_duplicate_comparisons_and_wrong_crop_identity(config):
    a, b = candidate("a"), candidate("b", 79)
    assert_error(rank_scene("scene", [a, b], config,
                            vlm_results=[comparison(a, b), comparison(b, a)]), "DUPLICATE_ID")
    config["mode"] = "best_overall"
    crop = candidate("a", 84, 1)
    assert_error(rank_scene("scene", [a, crop, b], config, vlm_results=[comparison(a, b)]))


@pytest.mark.parametrize("section,name,value", [
    ("rank", "top_k", True), ("rank", "top_k", 1),
    ("rank", "score_gap_threshold", float("nan")),
    ("rank", "vlm_confidence_threshold", 1.01),
    ("rank", "prefer_original_threshold", -1), ("rank", "unknown", 1),
    ("vlm", "enabled", "yes"), ("vlm", "model_id", None),
])
def test_rejects_invalid_config(config, section, name, value):
    config[section][name] = value
    assert_error(rank_scene("scene", [candidate("a"), candidate("b")], config), "INVALID_CONFIG")


def test_json_serializable_outputs(config):
    candidates = [candidate("a"), candidate("b", 79)]
    result = rank_scene("scene", candidates, config, vlm_results=[comparison(*candidates)])
    assert json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False)) == result


def test_rank_preserves_upstream_scores_and_precision(config):
    # 排序不重新校准或重算上游综合分，也不因单维低分删除原图。
    a, b = candidate("a", 80.00000001), candidate("b", 80.00000002)
    a["sharpness_score"] = a["raw_scores"]["sharpness"] = 10
    result = rank_scene("scene", [a, b], config)
    assert ids(result) == ["b", "a"]
    assert [c["total_score"] for c in result["data"]["ranking"]] == [b["total_score"], a["total_score"]]


def test_configurable_thresholds_and_top_k(config):
    config["rank"].update(top_k=2, score_gap_threshold=2, vlm_confidence_threshold=0.9)
    a, b, c = candidate("a", 80), candidate("b", 79), candidate("c", 78)
    plan = build_comparison_plan("scene", [a, b, c], config)
    assert len(plan["data"]) == 1
    result = rank_scene("scene", [a, b, c], config, vlm_results=[comparison(a, b, confidence=0.9)])
    assert ids(result) == ["a", "b", "c"]
    assert_error(rank_scene("scene", [a, b, c], config, vlm_results=[comparison(b, c)]))
