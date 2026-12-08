"""批量运行 TestA 的真实 pipeline，并保存可供 evaluate.py 直接读取的预测。

在项目根目录执行：
  py -3.11 experiments/run_testA_batch.py --dry-run
  py -3.11 experiments/run_testA_batch.py --vlm off --limit 1
  py -3.11 experiments/run_testA_batch.py --vlm off
  py -3.11 experiments/run_testA_batch.py --vlm on --limit 1
  py -3.11 experiments/run_testA_batch.py --vlm on --confirm-vlm-batch

GT 标签绝不会传入 select_scene；VLM 批量运行必须明确授权。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import evaluate as evaluator  # noqa: E402

MANIFEST = ROOT / "data/testA/manifest.json"
LABELS = ROOT / "data/annotations/testA_gt_labels.json"
COLUMNS = ["group_id", "selected_image_id", "status", "mode", "elapsed_seconds",
           "vlm_enabled", "top_k", "vlm_comparisons", "vlm_success", "vlm_applied",
           "run_id", "result_path"]


def read_input_groups(manifest_path: Path = MANIFEST) -> tuple[dict, list]:
    """核对身份，不从文件名推断 GT。传给 pipeline 的始终是 manifest 的原 ID。"""
    known = evaluator.read_manifest(manifest_path)
    manifest = evaluator.read_json(manifest_path)
    result = []
    for group in manifest["groups"]:
        gid = group["group_id"]
        records = group["images"]
        if {r["image_id"] for r in records} != known[gid]:
            raise ValueError(f"{gid}: 清单 ID 不一致")
        for rec in records:
            if set(rec) != {"group_id", "image_id", "image_path"}:
                raise ValueError(f"{gid}: 图片记录字段不符合 pipeline 接口")
            p = (ROOT / rec["image_path"]).resolve()
            if not p.is_relative_to(ROOT) or not p.is_file():
                raise FileNotFoundError(f"未找到已处理候选图片：{rec['image_path']}")
            if "prepared" not in p.parts:
                raise ValueError(f"{gid}: 请使用 prepared 中性编号图片，防止 GT 文件名泄露")
        result.append((gid, records))
    if set(known) != {gid for gid, _ in result}:
        raise ValueError("TestA 清单场景不一致")
    return known, result


def atomic_csv(path: Path, rows: list[dict], columns: list[str] = COLUMNS) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_json(path: Path, obj: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def argument_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TestA 批量选片：真实 pipeline / 不泄露 GT / 保存预测")
    p.add_argument("--vlm", choices=["on", "off"], default="off", help="是否启用真实在线 VLM")
    p.add_argument("--mode", choices=["best_original", "best_overall"], default="best_original")
    p.add_argument("--nima", choices=["on", "off"], default="off",
                   help="默认关闭 NIMA，与目前 GUI 降级评分实验保持一致")
    p.add_argument("--limit", type=int, help="只运行前 N 组（用来小规模测试）")
    p.add_argument("--group", help="只运行指定组，例如 A01")
    p.add_argument("--dry-run", action="store_true", help="仅核查图片与预览；不调用模型/不写入结果")
    p.add_argument("--tag", help="结果标识，例如 baseline_default；不填则自动生成")
    p.add_argument("--weights", type=float, nargs=5, metavar="W",
                   help="清晰度、曝光、色彩、美学、构图五个原始权重；总和必须为1")
    p.add_argument("--top-k-all", action="store_true",
                   help="每组 Top-K 自动设为本组全部图片数量；不修改 configs/default.json")
    p.add_argument("--confirm-vlm-batch", action="store_true",
                   help="明确同意一次运行多组、可能消耗在线 VLM 额度")
    return p


def run(args: argparse.Namespace) -> Path | None:
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit 必须大于0")
    known, all_groups = read_input_groups(ROOT / "data/testA/manifest.json")
    selected = [(gid, photos) for gid, photos in all_groups if not args.group or gid == args.group]
    if args.group and not selected:
        raise ValueError("未知场景：" + args.group)
    if args.limit:
        selected = selected[:args.limit]
    print(f"TestA 场景数：{len(all_groups)}；候选总数：{sum(len(x) for _, x in all_groups)}")
    print(f"本次准备运行：{len(selected)} 组；VLM={args.vlm}；模式={args.mode}；NIMA={args.nima}")
    for gid, photos in selected:
        print(f"  {gid}: {len(photos)} 张，ID示例={photos[0]['image_id']}")
    if args.top_k_all:
        print("复核范围：Top-K=每组照片张数（逐组动态设置；仍只比较分差<5的相邻照片）")
    if args.dry_run:
        print("仅预览，未调用模型、未消耗API、未写出结果。")
        return None

    if args.vlm == "on" and len(selected) > 1 and not args.confirm_vlm_batch:
        raise ValueError("批量VLM可能产生费用；请先 --vlm on --limit 1 验证，再明确添加 --confirm-vlm-batch")
    if args.weights is not None:
        if any(x < 0 for x in args.weights) or abs(sum(args.weights) - 1) > 1e-6:
            raise ValueError("五维权重必须非负，且总和为1")
    overrides = {"mode": args.mode,
                 "vlm": {"enabled": args.vlm == "on"},
                 "score": {"aesthetic_enabled": args.nima == "on"},
                 "runtime": {"run_id": None}}
    if args.weights:
        overrides["score"]["weights"] = dict(zip(
            ("sharpness", "exposure", "color", "aesthetic", "composition"), args.weights))

    from src.pipeline import load_config, select_scene
    config = load_config(overrides)
    if args.top_k_all:
        # 在开始计费前确认批量中的最大 K 能通过组长配置校验。
        load_config({**overrides, "rank": {"top_k": max(len(p) for _, p in selected)}})
    top_k_by_group = {
        gid: (len(photos) if args.top_k_all else min(len(photos), config["rank"]["top_k"]))
        for gid, photos in selected
    }
    max_possible_pairs = sum(k - 1 for k in top_k_by_group.values())
    if args.vlm == "on":
        backend = config["vlm"]["backend_options"]
        endpoint_name = backend.get("endpoint_env", "PHOTO_VLM_ENDPOINT")
        key_name = backend.get("api_key_env", "PHOTO_VLM_API_KEY")
        if not os.getenv(endpoint_name) or not os.getenv(key_name):
            raise ValueError("当前终端未设置 VLM endpoint / API key 环境变量；不要把密钥写到代码中")
        print(f"启用在线VLM，最多可触发 {max_possible_pairs} 次双图请求（实际可能更少）。")

    tag = args.tag or ("exp_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("--tag 只能包含字母数字、下划线和连字符")
    out = ROOT / "experiments/results/batch" / tag
    out.mkdir(parents=True, exist_ok=False)  # 防止覆盖旧实验
    print("保存目录：", out)
    print("提醒：每组输出的ID直接来自manifest，不使用GUI内部哈希ID。")
    rows: list[dict] = []
    pred_file = out / "predictions.csv"
    interrupted = False
    try:
        for idx, (gid, photos) in enumerate(selected, 1):
            run_id = f"{tag}_{gid}"
            print(f"\n[{idx}/{len(selected)}] 运行 {gid} ...", flush=True)
            group_overrides = deepcopy(overrides)
            if args.top_k_all:
                group_overrides["rank"] = {"top_k": len(photos)}
            group_top_k = top_k_by_group[gid]
            print(f"  Top-K={group_top_k}，本组最多 {group_top_k-1} 对相邻图片可能触发VLM", flush=True)
            started = time.perf_counter()
            try:
                result = select_scene(gid, photos, config=group_overrides, run_id=run_id)
            except Exception as exc:
                # 标明失败，继续下一组；不伪造预测。
                result = {"status": "error", "data": None, "errors": [], "reason": f"{type(exc).__name__}: {exc}"}
                print("  发生异常：", result["reason"])
            elapsed = round(time.perf_counter() - started, 3)
            data = result.get("data") or {}
            scene = data.get("scene") or {}
            comps = scene.get("comparisons") or []
            selected_id = scene.get("selected_image_id") or ""
            if selected_id and selected_id not in known[gid]:
                print("  警告：预测ID不属于manifest，请检查输入映射：", selected_id)
            row = {
                "group_id": gid,
                "selected_image_id": selected_id,
                "status": result.get("status", "error"),
                "mode": args.mode,
                "elapsed_seconds": elapsed,
                "vlm_enabled": int(args.vlm == "on"),
                "top_k": group_top_k,
                "vlm_comparisons": len(comps),
                "vlm_success": sum(c.get("status") == "ok" for c in comps),
                "vlm_applied": bool(scene.get("vlm_applied", False)),
                "run_id": run_id,
                "result_path": data.get("artifacts", {}).get("result_path", ""),
            }
            rows.append(row)
            atomic_csv(pred_file, rows)  # 每组立刻保存，便于失败后保留已有数据
            print(f"  {row['status']} | 推荐ID={selected_id or '无'} | "
                  f"VLM成功={row['vlm_success']}/{row['vlm_comparisons']} | "
                  f"耗时={elapsed:.1f}s", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\n用户中断。已有预测已保存，后续不会继续调用API。", file=sys.stderr)

    predictions = evaluator.load_predictions(pred_file) if rows else {}
    # GT 文件仅在所有推理后读取，绝不向模型/排序传入标签。
    labels = evaluator.read_labels(ROOT / "data/annotations/testA_gt_labels.json", known)
    metrics, evaluation_rows = evaluator.evaluate(known, labels, predictions, args.mode)
    full = len(rows) == len(all_groups) and not interrupted
    save_json(out / "summary.json", {
        "experiment_tag": tag,
        "run_complete": full,
        "mode": args.mode,
        "vlm_enabled": args.vlm == "on",
        "nima_enabled": args.nima == "on",
        "weights": config["score"]["weights"],
        "top_k_setting": "all_photos" if args.top_k_all else config["rank"]["top_k"],
        "top_k_by_group": top_k_by_group,
        "score_gap_threshold": config["rank"]["score_gap_threshold"],
        "vlm_confidence_threshold": config["rank"]["vlm_confidence_threshold"],
        "max_possible_vlm_pairs": max_possible_pairs,
        "group_count_executed": len(rows),
        "group_count_total": len(all_groups),
        "vlm_comparisons": sum(int(x["vlm_comparisons"]) for x in rows),
        "vlm_success": sum(int(x["vlm_success"]) for x in rows),
        "metrics": metrics,
        "warning": None if full else "本次不是完整20组实验，不得将全组准确率当成最终结果"
    })
    atomic_csv(out / "per_group_evaluation.csv", evaluation_rows, list(evaluation_rows[0]))
    print("\n已保存 predictions.csv / summary.json / per_group_evaluation.csv")
    if full:
        print(f"完整{len(all_groups)}组GT命中率：{metrics['correct_predictions']}/{metrics['evaluatable_groups']} "
              f"= {metrics['top1_accuracy_all_groups']:.2%}；有效预测覆盖率={metrics['prediction_coverage']:.2%}")
        if args.vlm == "on":
            total_calls = sum(int(x["vlm_comparisons"]) for x in rows)
            successful = sum(int(x["vlm_success"]) for x in rows)
            print(f"VLM真实比较结果：{successful}/{total_calls} 成功（若为0/0则没有触发比较）")
    else:
        print(f"本次只完成 {len(rows)}/{len(all_groups)} 组：这是试运行，不是正式准确率。")
    print("结果位置：", out)
    return out


def main() -> None:
    args = argument_parser().parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f"运行前检查/批量评价失败：{exc}") from exc


if __name__ == "__main__":
    main()
