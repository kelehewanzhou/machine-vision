"""使用 TestA 官方 GT 候选标签进行离线 Top-1 评估（无需 API）。

只校验数据：
  py -3.11 experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_gt_labels.json
真实系统产生预测后：
  py -3.11 experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_gt_labels.json --predictions outputs/<run_id>/scenes --mode best_original

支持 --predictions 指向 result.json 目录、CSV、JSON/JSONL。
不会自动生成预测、不使用人工投票，也不把答案传给 pipeline。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_json(path: Path):
    with path.open(encoding="utf-8-sig") as fh:
        return json.load(fh)


def read_manifest(path: Path):
    data = read_json(path)
    if data.get("schema_version") != "1.0" or data.get("dataset_id") != "testA":
        raise ValueError("清单必须是 testA，schema_version 1.0")
    groups, all_ids = {}, set()
    for item in data.get("groups", []):
        group_id = item["group_id"]
        if group_id in groups:
            raise ValueError(f"重复场景：{group_id}")
        ids = []
        for photo in item["images"]:
            image_id = photo["image_id"]
            path = photo["image_path"]
            if image_id in all_ids or photo["group_id"] != group_id:
                raise ValueError(f"重复图片ID或组ID不一致：{group_id} {image_id}")
            if "gt" in image_id.lower() or Path(path).stem.casefold() in {"gt", "ground_truth", "groundtruth"}:
                raise ValueError(f"清单存在暴露GT答案的候选文件名或ID：{image_id}")
            all_ids.add(image_id)
            ids.append(image_id)
        if len(ids) < 2:
            raise ValueError(f"场景 {group_id} 不足两张（含GT）")
        groups[group_id] = set(ids)
    if not groups:
        raise ValueError("TestA 没有场景")
    return groups


def read_labels(path: Path, groups: dict[str, set[str]]):
    data = read_json(path)
    if data.get("schema_version") != "1.0" or data.get("dataset_id") != "testA" or data.get("label_type") != "ground_truth_candidate":
        raise ValueError("期望 testA_gt_labels.json 的 ground_truth_candidate 标签；不再接收人工投票标签")
    labels = {}
    for record in data.get("groups", []):
        gid = record["group_id"]
        if gid not in groups or gid in labels:
            raise ValueError(f"标签组不存在或重复：{gid}")
        winner = record.get("best_image_ids")
        if not isinstance(winner, list) or len(winner) != 1 or winner[0] not in groups[gid]:
            raise ValueError(f"{gid} 的 GT 选项不在候选集或非唯一")
        if record.get("disputed") is not False:
            raise ValueError(f"{gid} 的正式GT不应标为人工投票争议")
        if "annotator_votes" in record:
            raise ValueError(f"{gid} 含旧人工投票字段，不是正式GT标签")
        labels[gid] = winner[0]
    if set(labels) != set(groups):
        raise ValueError(f"GT标签组不齐，缺少：{sorted(set(groups)-set(labels))}")
    return labels


def extract_result(record: dict):
    if not isinstance(record, dict):
        raise ValueError("预测记录必须为对象")
    if "data" in record and "status" in record:
        data = record.get("data")
        scene = data.get("scene", data) if isinstance(data, dict) else None
        if isinstance(scene, dict):
            return {"group_id": scene.get("group_id", ""),
                    "selected_image_id": scene.get("selected_image_id", ""),
                    "status": record.get("status"), "mode": scene.get("mode", ""),
                    "elapsed_seconds": record.get("elapsed_seconds")}
        return {"group_id": "", "selected_image_id": "", "status": record["status"],
                "mode": "", "elapsed_seconds": None}
    if isinstance(record.get("scene"), dict):
        nested = extract_result(record["scene"])
        nested["status"] = record.get("status", nested["status"])
        return nested
    return {"group_id": record.get("group_id", ""),
            "selected_image_id": record.get("selected_image_id", ""),
            "status": record.get("status", "ok"), "mode": record.get("mode", ""),
            "elapsed_seconds": record.get("elapsed_seconds")}


def load_predictions(path: Path):
    if path.is_dir():
        files = sorted(path.rglob("result.json"))
        if not files:
            raise ValueError("指定目录没有 result.json")
        records = []
        for file in files:
            record = extract_result(read_json(file))
            record["group_id"] = record["group_id"] or file.parent.name
            records.append(record)
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            records = [extract_result(x) for x in csv.DictReader(fh)]
    elif path.suffix.lower() in (".json", ".jsonl"):
        if path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8-sig") as fh:
                objects = [json.loads(line) for line in fh if line.strip()]
        else:
            content = read_json(path)
            objects = (content["predictions"] if isinstance(content, dict) and "predictions" in content
                       else content if isinstance(content, list) else [content])
        records = [extract_result(x) for x in objects]
    else:
        raise ValueError("预测应为CSV、JSON、JSONL或结果目录")
    out = {}
    for record in records:
        gid = record["group_id"]
        if not isinstance(gid, str) or not gid or gid in out:
            raise ValueError(f"空或重复 group_id：{gid!r}")
        if record["status"] not in ("ok", "partial", "error"):
            raise ValueError(f"{gid} 非法status：{record['status']}")
        value = record["elapsed_seconds"]
        if value not in (None, ""):
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{gid} 耗时非法")
            record["elapsed_seconds"] = value
        else:
            record["elapsed_seconds"] = None
        out[gid] = record
    return out


def evaluate(groups, labels, predictions, mode="best_original"):
    unknown = set(predictions) - set(groups)
    if unknown:
        raise ValueError(f"预测包含未知场景：{sorted(unknown)}")
    rows, correct, valid, durations = [], 0, 0, []
    for gid, candidates in groups.items():
        item = predictions.get(gid)
        selected = item["selected_image_id"] if item else ""
        status = item["status"] if item else "missing"
        predicted_mode = item["mode"] if item else ""
        if predicted_mode and predicted_mode != mode:
            raise ValueError(f"{gid} 模式 {predicted_mode} 与本次 {mode} 不一致")
        usable = bool(item and status in ("ok", "partial") and selected in candidates)
        hit = bool(usable and selected == labels[gid])
        correct += hit
        valid += usable
        if item and item["elapsed_seconds"] is not None:
            durations.append(item["elapsed_seconds"])
        rows.append({"group_id": gid, "candidate_count": len(candidates),
                     "gt_image_id": labels[gid], "selected_image_id": selected,
                     "prediction_status": status, "prediction_mode": predicted_mode,
                     "evaluation_status": "correct" if hit else "incorrect" if usable else "missing_or_invalid"})
    total = len(groups)
    metrics = {"evaluatable_groups": total, "correct_predictions": correct,
               "groups_with_valid_prediction": valid,
               "top1_accuracy_all_groups": correct / total if total else None,
               "top1_accuracy_on_valid_predictions": correct / valid if valid else None,
               "prediction_coverage": valid / total if total else None,
               "missing_or_invalid_predictions": total - valid,
               "average_elapsed_seconds_if_provided": sum(durations) / len(durations) if durations else None}
    return metrics, rows


def main():
    ap = argparse.ArgumentParser(description="TestA GT候选选片评价（不使用人工三人标注）")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--mode", choices=["best_original", "best_overall"], default="best_original")
    ap.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    args = ap.parse_args()
    groups = read_manifest(args.manifest)
    labels = read_labels(args.labels, groups)
    count = sum(map(len, groups.values()))
    print(f"[testA] GT候选及标签校验通过：{len(groups)}组、{count}张候选；全部可参与Top-1。")
    if args.predictions is None:
        print("当前没有真实系统预测，仅校验输入；不计算准确率。")
        return
    preds = load_predictions(args.predictions)
    metrics, rows = evaluate(groups, labels, preds, args.mode)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"testA_{args.mode}"
    summary = {"schema_version": "1.0", "dataset_id": "testA", "mode": args.mode,
               "manifest_source": str(args.manifest), "labels_source": str(args.labels),
               "predictions_source": str(args.predictions), "metrics": metrics,
               "note": "GT图片为候选之一；GT标签仅供离线评估。不使用人工三人投票。"}
    (args.out_dir / (prefix + "_summary.json")).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (args.out_dir / (prefix + "_per_group.csv")).open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Top-1（20组等全体场景）: {metrics['correct_predictions']}/{metrics['evaluatable_groups']} "
          f"= {metrics['top1_accuracy_all_groups']:.2%}；有效预测覆盖率：{metrics['prediction_coverage']:.2%}")
    print(f"结果已输出到 {args.out_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"评价失败：{exc}") from exc
