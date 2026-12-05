"""成员4：TestA 五维权重联合网格搜索（离线、复用真实五维评分）。

用法（从项目根目录执行）：
    py -3.11 experiments/search_weight_grid.py --check-only
    py -3.11 experiments/search_weight_grid.py --tag weight_grid_v1

读取 outputs/five_dim_baseline_{A01..A20}/scenes/{group_id}/result.json 内已计算的
五维标准分，使用原 src.rank.rank_scene 按新权重重排；不重新运行图像模型，不使用VLM。
读取GT仅用于评价权重，不传入排名函数。拒绝缺失/混用缓存或无法复现基线的情况。
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import evaluate as evaluator  # noqa: E402
from src import rank  # noqa: E402
from src.pipeline import load_config  # noqa: E402

DIMS = ("sharpness", "exposure", "color", "aesthetic", "composition")
DEFAULT = (0.25, 0.20, 0.15, 0.20, 0.20)
MANIFEST = ROOT / "data/testA/manifest.json"
LABELS = ROOT / "data/annotations/testA_gt_labels.json"
BATCH_ROOT = ROOT / "experiments/results/batch"
BASELINE_TAG = "five_dim_baseline"


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as f:
        return json.load(f)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_source_summary(tag: str) -> dict:
    path = BATCH_ROOT / tag / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"找不到完整五维基线汇总：{path}")
    summary = read_json(path)
    checks = {
        "run_complete": summary.get("run_complete") is True,
        "mode": summary.get("mode") == "best_original",
        "nima_enabled": summary.get("nima_enabled") is True,
        "vlm_enabled": summary.get("vlm_enabled") is False,
        "group_count_executed": summary.get("group_count_executed") == 20,
    }
    for key, good in checks.items():
        if not good:
            raise ValueError(f"缓存来源不符合完整五维实验要求：{key}。请检查 {path}")
    source_weights = summary.get("weights")
    if not isinstance(source_weights, dict) or set(source_weights) != set(DIMS):
        raise ValueError("基线汇总没有合法的五维 weights")
    return summary


def load_scored_groups(source_tag: str) -> tuple[list[str], dict, dict, dict, dict]:
    """原图候选顺序、字段、路径须与 manifest 一致；从未用GT推断任何评分。"""
    known = evaluator.read_manifest(MANIFEST)
    manifest = read_json(MANIFEST)
    source = validate_source_summary(source_tag)
    source_weights = source["weights"]
    if set(source_weights) != set(DIMS):
        raise ValueError("基线缺少五维权重")
    if not math.isclose(sum(float(v) for v in source_weights.values()), 1.0, abs_tol=1e-8):
        raise ValueError("基线五维权重之和不为1")

    ids = [g["group_id"] for g in manifest["groups"]]
    if len(ids) != 20 or len(set(ids)) != 20 or set(ids) != set(known):
        raise ValueError("需要完整且唯一的TestA 20组；请重新核查 manifest")
    base_predictions_path = BATCH_ROOT / source_tag / "predictions.csv"
    base_preds = evaluator.load_predictions(base_predictions_path)
    if set(base_preds) != set(ids):
        raise ValueError("基线 predictions.csv 中的组号不完整或与 manifest 不一致")

    cached = {}
    for group in manifest["groups"]:
        gid = group["group_id"]
        path = ROOT / "outputs" / f"{source_tag}_{gid}" / "scenes" / gid / "result.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"缺少五维评分缓存：{path}\n"
                "需要使用同一份prepared数据重新运行五维无VLM基线，不能用其他实验的评分冒充。"
            )
        record = read_json(path)
        if record.get("status") not in ("ok", "partial"):
            raise ValueError(f"{gid} 缓存状态不可用：{record.get('status')}")
        scene = (record.get("data") or {}).get("scene") or {}
        if scene.get("group_id") != gid or scene.get("mode") != "best_original":
            raise ValueError(f"{gid} 缓存场景或选片模式不匹配")
        candidates = scene.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError(f"{gid} 缓存缺少 scored candidates")
        originals = {r["image_id"]: r["image_path"] for r in group["images"]}
        if len(candidates) != len(originals):
            raise ValueError(f"{gid} 缓存候选数量={len(candidates)}，原始候选数量={len(originals)}，不一致")
        seen = set()
        for c in candidates:
            img_id = c.get("image_id")
            if (c.get("group_id") != gid or img_id not in originals or img_id in seen
                    or c.get("image_path") != originals[img_id]
                    or c.get("crop_id") != 0 or c.get("is_original") is not True
                    or c.get("score_status") != "ok"):
                raise ValueError(f"{gid} 缓存候选身份、路径或完整五维状态异常：{img_id}")
            if "prepared" not in Path(c["image_path"]).parts:
                raise ValueError(f"{gid} 缓存输入不是中性命名的prepared图片")
            seen.add(img_id)
            if not (ROOT / c["image_path"]).is_file():
                raise FileNotFoundError(f"{gid} 缓存对应图片不存在：{c['image_path']}")
            scores = []
            for d in DIMS:
                value = c.get(d + "_score")
                if type(value) not in (float, int) or not math.isfinite(value) or not (0 <= value <= 100):
                    raise ValueError(f"{gid}/{img_id} 五维分数缺失或不合法：{d}={value}")
                scores.append(float(value))
            expected = math.fsum(float(source_weights[d]) * float(c[d + "_score"]) for d in DIMS)
            if abs(expected - c["total_score"]) > 1e-4:
                raise ValueError(f"{gid}/{img_id} 原基线综合分与五维分数不一致，请先检查缓存")
        cached[gid] = candidates
        if scene.get("selected_image_id") != base_preds[gid]["selected_image_id"]:
            raise ValueError(f"{gid} 基线 result.json 与 predictions.csv 不一致")
    return ids, cached, known, base_preds, source


def weights_grid() -> list[tuple[str, tuple[float, ...]]]:
    """每维至少0.1，步长0.1，总和1；共 C(9,4)=126，另加默认方案。"""
    options = [("default", DEFAULT)]
    for parts in itertools.product(range(1, 7), repeat=5):
        if sum(parts) == 10:
            options.append(("grid_" + "".join(map(str, parts)), tuple(x / 10.0 for x in parts)))
    if len(options) != 127 or len({w for _, w in options}) != 127:
        raise AssertionError("网格参数生成异常，应为126组+默认1组")
    return options


def reweight(candidates: list[dict], values: tuple[float, ...]) -> list[dict]:
    weights = dict(zip(DIMS, values))
    updated = []
    for c in candidates:
        row = copy.deepcopy(c)
        row["effective_weights"] = weights.copy()
        row["total_score"] = math.fsum(float(row[d + "_score"]) * weights[d] for d in DIMS)
        row["score_status"] = "ok"
        updated.append(row)
    return updated


def rank_group(gid: str, candidates: list[dict], values: tuple[float, ...], base_config: dict) -> str:
    config = copy.deepcopy(base_config)
    config["score"]["weights"] = dict(zip(DIMS, values))
    new_candidates = reweight(candidates, values)
    result = rank.rank_scene(gid, new_candidates, config)
    if result.get("data") is None:
        raise ValueError(f"{gid} 排序失败：{result.get('reason')} / {result.get('errors')}")
    return result["data"]["selected_image_id"]


def select_tie_key(row: dict) -> tuple:
    # 同分数时，优先选择最接近原默认权重的组合，随后按ID固定顺序，避免随机选择。
    distance = math.fsum(abs(row[d] - DEFAULT[i]) for i, d in enumerate(DIMS))
    return (-row["hits"], round(distance, 10), row["id"])


def analyze(ids: list[str], cached: dict, source: dict, baseline_preds: dict, known: dict):
    weights0 = dict(source["weights"])
    config = load_config({"mode": "best_original", "vlm": {"enabled": False},
                          "score": {"aesthetic_enabled": True, "model_id": "nima", "weights": weights0},
                          "runtime": {"run_id": None}})
    options = weights_grid()
    preds_by_setting = {}
    for setting, values in options:
        output = {}
        for gid in ids:
            selected = rank_group(gid, cached[gid], values, config)
            if selected not in known[gid]:
                raise ValueError(f"{gid} 得到不属于manifest的图片ID：{selected}")
            output[gid] = selected
        preds_by_setting[setting] = output

    # 基线复现是可信搜索的前提；这里必须与真实流水线20组逐一相同。
    default_pred = preds_by_setting["default"]
    mismatches = [(gid, baseline_preds[gid]["selected_image_id"], default_pred[gid])
                  for gid in ids if default_pred[gid] != baseline_preds[gid]["selected_image_id"]]
    if mismatches:
        raise ValueError(f"默认权重无法复现真实五维基线，停止搜索。前5项差异：{mismatches[:5]}")

    # 选片预测全部算好后才读取GT标签；不传入模型或 rank_scene。
    labels = evaluator.read_labels(LABELS, known)
    correct_by_setting = {}
    rows = []
    for setting, values in options:
        predictions = preds_by_setting[setting]
        correct = {gid: int(predictions[gid] == labels[gid]) for gid in ids}
        correct_by_setting[setting] = correct
        improved = sum(correct[gid] == 1 and correct_by_setting.get("default", correct)[gid] == 0 for gid in ids)
        worsened = sum(correct[gid] == 0 and correct_by_setting.get("default", correct)[gid] == 1 for gid in ids)
        row = {"id": setting, **dict(zip(DIMS, values)), "hits": sum(correct.values()),
               "accuracy": sum(correct.values()) / len(ids),
               "changed_vs_default": sum(predictions[gid] != default_pred[gid] for gid in ids),
               "improved_vs_default": improved, "worsened_vs_default": worsened}
        rows.append(row)
    rows.sort(key=select_tie_key)

    cv_rows = []
    for heldout in ids:
        train = [gid for gid in ids if gid != heldout]
        def fold_key(row):
            return (-sum(correct_by_setting[row["id"]][gid] for gid in train),
                    round(math.fsum(abs(row[d] - DEFAULT[i]) for i, d in enumerate(DIMS)), 10), row["id"])
        picked = min(rows, key=fold_key)
        guess = preds_by_setting[picked["id"]][heldout]
        cv_rows.append({"heldout_group": heldout, "chosen_setting": picked["id"],
                        **{d: picked[d] for d in DIMS},
                        "train_hits_19": sum(correct_by_setting[picked["id"]][gid] for gid in train),
                        "predicted_image_id": guess, "gt_image_id": labels[heldout],
                        "correct": int(guess == labels[heldout])})

    top = rows[0]
    report_rows = [{"group_id": gid, "gt_image_id": labels[gid],
                    "default_image_id": default_pred[gid],
                    "selected_image_id": preds_by_setting[top["id"]][gid],
                    "default_correct": int(default_pred[gid] == labels[gid]),
                    "optimized_correct": int(preds_by_setting[top["id"]][gid] == labels[gid])}
                   for gid in ids]
    return rows, cv_rows, report_rows


def save_csv(path: Path, records: list[dict]) -> None:
    if not records:
        raise ValueError("没有可以保存的CSV记录")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_top10(rows: list[dict], out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("提示：未安装matplotlib，跳过PNG绘图（CSV和JSON已保存）。")
        return
    chosen = rows[:10]
    labels = [r["id"] for r in chosen][::-1]
    percents = [100 * r["accuracy"] for r in chosen][::-1]
    fig, ax = plt.subplots(figsize=(10, 5.8))
    bars = ax.barh(labels, percents)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Top-1 GT hit rate on TestA (%)")
    ax.set_title("Weight grid search: 10 highest-scoring settings (development data)")
    ax.bar_label(bars, fmt="%.0f%%", padding=3)
    fig.tight_layout()
    fig.savefig(out / "top10_weight_accuracy.png", dpi=170)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="完整五维评分缓存上的126组权重联合网格搜索，零API、零NIMA推理")
    p.add_argument("--source-tag", default=BASELINE_TAG,
                   help="真实完整五维、无VLM基线实验的tag（默认five_dim_baseline）")
    p.add_argument("--tag", default="weight_grid_v1", help="保存本次搜索的文件夹名；不能重复")
    p.add_argument("--check-only", action="store_true", help="只验证缓存、映射、基线复现；不运行全网格")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.tag.replace("_", "").replace("-", "").isalnum():
        raise ValueError("--tag只能包含字母、数字、下划线和连字符")
    ids, cached, known, base_preds, source = load_scored_groups(args.source_tag)
    base_config = load_config({"mode": "best_original", "vlm": {"enabled": False},
                               "score": {"aesthetic_enabled": True, "model_id": "nima",
                                         "weights": source["weights"]},
                               "runtime": {"run_id": None}})
    expected = {gid: base_preds[gid]["selected_image_id"] for gid in ids}
    reproduced = {gid: rank_group(gid, cached[gid], DEFAULT, base_config) for gid in ids}
    if reproduced != expected:
        different = [(gid, expected[gid], reproduced[gid]) for gid in ids if expected[gid] != reproduced[gid]]
        raise ValueError(f"无法复现原来五维默认权重选片结果：{different[:10]}")
    labels = evaluator.read_labels(LABELS, known)
    hits = sum(reproduced[gid] == labels[gid] for gid in ids)
    print(f"[检查通过] {len(ids)}组完整五维真实评分，所有候选都有NIMA分数，ID来自prepared且与manifest一致")
    print(f"[检查通过] 默认五维权重重排与原始pipeline的20组预测逐一一致；原GT命中率 {hits}/20 = {hits / 20:.0%}")
    if args.check_only:
        print("仅检查缓存；没有调用NIMA、VLM，也未生成新实验结果。")
        return
    if args.tag == args.source_tag:
        raise ValueError("输出tag不能与原始基线tag相同")
    out = BATCH_ROOT / args.tag
    if out.exists():
        raise FileExistsError(f"输出目录已存在：{out}。请换一个--tag，避免覆盖已有实验。")
    rows, cv_rows, report_rows = analyze(ids, cached, source, base_preds, known)
    out.mkdir(parents=True)
    save_csv(out / "all_weights.csv", rows)
    save_csv(out / "best_vs_default.csv", report_rows)
    save_csv(out / "leave_one_group_out.csv", cv_rows)
    top = rows[0]
    cv_hits = sum(row["correct"] for row in cv_rows)
    best = {"dataset": "TestA", "scope": "development_set_parameter_search",
            "mode": "best_original", "nima_enabled": True, "vlm_enabled": False,
            "source_tag": args.source_tag,
            "manifest_sha256": sha256(MANIFEST), "labels_sha256": sha256(LABELS),
            "search_space": "each weight >=0.1, step=0.1, sum=1; 126 grid + default (127)",
            "tie_break": "highest GT hits, then closest L1 distance to default weights, then ID",
            "top_setting": top["id"],
            "best_weights": {d: top[d] for d in DIMS},
            "best_hits_development": top["hits"],
            "best_accuracy_development": top["accuracy"],
            "default_hits": sum(r["default_correct"] for r in report_rows),
            "default_accuracy": sum(r["default_correct"] for r in report_rows) / 20,
            "loo_cv_hits": cv_hits, "loo_cv_accuracy": cv_hits / 20,
            "search_candidates": len(rows),
            "disclaimer": "测试集开发集已被用于选参；最佳命中率属于同集内最优，不是独立测试准确率。留一组验证也是探索性估计。"}
    (out / "best_weights.json").write_text(json.dumps(best, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot_top10(rows, out)
    print("\n===== 126组联合搜索 + 1组默认权重 =====")
    print(f"默认权重：{best['default_hits']}/20 = {best['default_accuracy']:.0%}")
    print(f"搜索范围内最高：{top['hits']}/20 = {top['accuracy']:.0%}；方案 {top['id']}")
    print("最优候选权重：" + ", ".join(f"{d}={top[d]:.2f}" for d in DIMS))
    print(f"留一组交叉验证：{cv_hits}/20 = {cv_hits / 20:.0%}（仅作探索性参考）")
    print("提示：这不是全局最优，也不代表TestB独立测试准确率。")
    print(f"结果已保存：{out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f"权重搜索停止：{exc}") from exc
