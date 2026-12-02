from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


def read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def read_manifest(path: Path) -> tuple[str, dict[str, set[str]]]:
    root = read_json(path)
    if root.get("schema_version") != "1.0":
        raise ValueError("manifest 的 schema_version 应为 1.0")
    dataset_id = root.get("dataset_id")
    groups = {}
    global_ids = set()
    for group in root.get("groups", []):
        gid = group["group_id"]
        if gid in groups:
            raise ValueError(f"manifest 存在重复 group_id：{gid}")
        ids = []
        for photo in group["images"]:
            if photo.get("group_id") != gid:
                raise ValueError(f"图片所属 group_id 与场景不符：{gid}")
            iid = photo["image_id"]
            if iid in global_ids:
                raise ValueError(f"manifest 存在重复 image_id：{iid}")
            if Path(photo["image_path"]).stem.casefold() in {"gt", "ground_truth", "groundtruth"}:
                raise ValueError(f"参考 GT 被混入候选集：{iid}")
            ids.append(iid)
            global_ids.add(iid)
        groups[gid] = set(ids)
    if not groups:
        raise ValueError("manifest 没有场景组")
    return dataset_id, groups


def read_and_check_labels(path: Path, dataset_id: str, groups: dict[str, set[str]]):
    doc = read_json(path)
    if doc.get("schema_version") != "1.0" or doc.get("dataset_id") != dataset_id:
        raise ValueError("labels 的 schema_version 或 dataset_id 与 manifest 不一致")
    entries = {}
    for record in doc.get("groups", []):
        gid = record["group_id"]
        if gid not in groups:
            raise ValueError(f"标注含清单中不存在的场景：{gid}")
        if gid in entries:
            raise ValueError(f"标注重复组：{gid}")
        candidates = groups[gid]
        best = record.get("best_image_ids", [])
        voters = record.get("annotator_votes", [])
        disputed = record.get("disputed")
        if type(best) is not list or type(voters) is not list or type(disputed) is not bool:
            raise ValueError(f"{gid} 标注字段类型不正确")
        if len(candidates) < 2:
            if best or voters:
                raise ValueError(f"{gid} 为单图场景，应留空投票和多数票")
        else:
            if len(voters) != 3:
                raise ValueError(f"{gid} 多图场景应有三位独立标注者的记录")
            ids = [vote["annotator_id"] for vote in voters]
            choices = [vote["best_image_id"] for vote in voters]
            if len(set(ids)) != 3:
                raise ValueError(f"{gid} 标注员 ID 重复")
            if any(x not in candidates for x in choices):
                raise ValueError(f"{gid} 存在不属于候选集的投票")
            maxvotes = Counter(choices).most_common(1)[0][1]
            winners = [image for image,count in Counter(choices).items() if count == maxvotes]
            expected = winners if maxvotes >= 2 else []
            if set(best) != set(expected) or disputed != (maxvotes < 2):
                raise ValueError(f"{gid} 多数票或争议标记与原始投票不一致")
        entries[gid] = record
    if set(entries) != set(groups):
        missing = set(groups) - set(entries)
        raise ValueError(f"标注缺少场景组：{sorted(missing)}")
    return entries


def annotation_summary(groups, labels):
    eligible = [g for g, ids in groups.items() if len(ids) >= 2 and labels[g]["best_image_ids"] and not labels[g]["disputed"]]
    singles = [g for g, ids in groups.items() if len(ids) == 1]
    disputed = [g for g, ids in groups.items() if len(ids) >= 2 and labels[g]["disputed"]]
    unanim = 0
    majority = 0
    for gid in eligible:
        n = Counter(v["best_image_id"] for v in labels[gid]["annotator_votes"]).most_common(1)[0][1]
        unanim += n == 3
        majority += n == 2
    return {"all_groups": len(groups), "single_candidate_groups": len(singles),
            "eligible_with_consensus": len(eligible), "disputed_groups": len(disputed),
            "unanimous_groups": unanim, "majority_2_to_1_groups": majority}


def extract_result(record):
    """只读取真实输入记录，不自行生成图片评价结果。"""
    if not isinstance(record, dict):
        raise ValueError("预测记录应为 JSON 对象")
    if "data" in record and "status" in record:
        data = record.get("data")
        scene = data.get("scene", data) if isinstance(data, dict) else None
        if not isinstance(scene, dict):
            req = record.get("request", {})
            return {"group_id": req.get("group_id", ""), "selected_image_id": "",
                    "status": record["status"], "mode": "", "elapsed_seconds": None}
        return {"group_id": scene.get("group_id", ""),
                "selected_image_id": scene.get("selected_image_id", ""),
                "status": record["status"], "mode": scene.get("mode", ""),
                "elapsed_seconds": record.get("elapsed_seconds")}
    scene = record.get("scene")
    if isinstance(scene, dict):
        rec = extract_result(scene)
        rec["status"] = record.get("status", rec["status"])
        return rec
    return {"group_id": record.get("group_id", ""),
            "selected_image_id": record.get("selected_image_id", record.get("recommended_image", "")),
            "status": record.get("status", "ok"),
            "mode": record.get("mode", ""),
            "elapsed_seconds": record.get("elapsed_seconds")}


def load_predictions(path: Path):
    if path.is_dir():
        files = sorted(path.rglob("result.json"))
        if not files:
            raise ValueError(f"目录没有找到 result.json：{path}")
        records = [extract_result(read_json(p)) for p in files]
        # 系统完全失败时某些信封不携带 group_id，通过其父目录 A01 补齐。
        for item, file in zip(records, files):
            if not item["group_id"]:
                item["group_id"] = file.parent.name
    elif path.suffix.lower() == ".csv":
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            records = [extract_result(row) for row in csv.DictReader(f)]
    elif path.suffix.lower() in (".json", ".jsonl"):
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8-sig") as f:
                objects = [json.loads(line) for line in f if line.strip()]
        else:
            doc = read_json(path)
            if isinstance(doc, dict) and "predictions" in doc:
                objects = doc["predictions"]
            elif isinstance(doc, list):
                objects = doc
            else:
                objects = [doc]
        records = [extract_result(obj) for obj in objects]
    else:
        raise ValueError("预测输入应为 CSV、JSON、JSONL 或包含 result.json 的目录")
    seen = set()
    for item in records:
        gid = item["group_id"]
        if not gid or gid in seen:
            raise ValueError(f"预测组 ID 为空或重复：{gid!r}。请每组只提交一条结果")
        seen.add(gid)
        if item["status"] not in ("ok", "partial", "error"):
            raise ValueError(f"{gid} status 不在 ok/partial/error 中")
        value = item["elapsed_seconds"]
        if value not in (None, ""):
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{gid} elapsed_seconds 无法解析") from exc
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{gid} elapsed_seconds 必须为非负有限数")
            item["elapsed_seconds"] = value
        else:
            item["elapsed_seconds"] = None
    return {item["group_id"]: item for item in records}


def evaluate(groups, labels, predictions, *, mode=None):
    extra = set(predictions) - set(groups)
    if extra:
        raise ValueError(f"预测含未知场景组：{sorted(extra)}")
    rows=[]
    success=0
    actual=0
    elapsed=[]
    for gid, candidates in groups.items():
        info=labels[gid]
        expected=info["best_image_ids"]
        applicable=len(candidates)>=2 and bool(expected) and not info["disputed"]
        pred=predictions.get(gid)
        chosen=pred["selected_image_id"] if pred else ""
        status=pred["status"] if pred else "missing"
        used_mode=pred.get("mode", "") if pred else ""
        is_valid=bool(pred and status in ("ok", "partial") and chosen in candidates)
        if pred and pred["selected_image_id"] and chosen not in candidates:
            is_valid=False
            status="invalid_image_id"
        if mode and used_mode and used_mode != mode:
            raise ValueError(f"{gid} 预测模式 {used_mode} 与 --mode {mode} 不符，禁止混合评估")
        verdict=("not_applicable" if not applicable else
                 "missing" if pred is None else
                 "invalid" if not is_valid else
                 "correct" if chosen in expected else "incorrect")
        if applicable and is_valid:
            actual+=1
            success+= chosen in expected
        if pred and pred["elapsed_seconds"] is not None:
            elapsed.append(pred["elapsed_seconds"])
        rows.append({"group_id":gid,"candidate_count":len(candidates),
                     "expected_image_ids":";".join(expected),"selected_image_id":chosen,
                     "prediction_status":status,"prediction_mode":used_mode,
                     "evaluation_status":verdict,"elapsed_seconds":
                         "" if pred is None or pred["elapsed_seconds"] is None else pred["elapsed_seconds"]})
    total=sum(len(v)>=2 and bool(labels[k]["best_image_ids"]) and not labels[k]["disputed"] for k,v in groups.items())
    coverage=actual/total if total else None
    overall_acc=success/total if total else None
    valid_acc=success/actual if actual else None
    metrics={"evaluatable_groups":total,"groups_with_valid_prediction":actual,
             "correct_predictions":success,"prediction_coverage":coverage,
             "top1_accuracy_all_evaluatable":overall_acc,
             "top1_accuracy_on_valid_predictions":valid_acc,
             "missing_or_invalid_predictions":total-actual,
             "average_elapsed_seconds_if_provided": sum(elapsed)/len(elapsed) if elapsed else None,
             "timed_predictions_count":len(elapsed)}
    return metrics, rows


def main(argv=None):
    parser=argparse.ArgumentParser(description="核查 TestA 人工标注，或用真实系统输出计算 Top-1 准确率")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="真实系统预测 CSV/JSON，或组场景 result.json 目录")
    parser.add_argument("--mode", choices=["best_original", "best_overall"], default="best_original")
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    args=parser.parse_args(argv)
    dataset_id,groups=read_manifest(args.manifest)
    labels=read_and_check_labels(args.labels,dataset_id,groups)
    info=annotation_summary(groups,labels)
    print(f"[{dataset_id}] 标注校验通过：{info['all_groups']}组；"
          f"其中可用于 Top-1 的 {info['eligible_with_consensus']}组，单图 {info['single_candidate_groups']}组，"
          f"全票一致 {info['unanimous_groups']}组，2:1多数票 {info['majority_2_to_1_groups']}组。")
    if not args.predictions:
        print("尚未提供真实系统预测；这里只核查标注，不计算准确率，不生成实验结果。")
        return 0
    predictions=load_predictions(args.predictions)
    metrics,rows=evaluate(groups,labels,predictions,mode=args.mode)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    stem=f"{dataset_id}_{args.mode}"
    jpath=args.out_dir / f"{stem}_summary.json"
    cpath=args.out_dir / f"{stem}_per_group.csv"
    result={"schema_version":"1.0","dataset_id":dataset_id,"mode":args.mode,
            "manifest_source":str(args.manifest),"labels_source":str(args.labels),
            "predictions_source":str(args.predictions),
            "annotation_summary":info,"evaluation_metrics":metrics,
            "note":"GT.jpg 未用作候选或投票；单图组/无多数票组不纳入 Top-1。未提供时长则不计算平均时长。"}
    jpath.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with cpath.open("w",newline="",encoding="utf-8-sig") as f:
        dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
    if metrics["top1_accuracy_all_evaluatable"] is None:
        print("没有可评估组，不计算准确率。")
    else:
        print(f"[真实预测] Top-1(全体有效标注组): {metrics['correct_predictions']} / "
              f"{metrics['evaluatable_groups']} = {metrics['top1_accuracy_all_evaluatable']:.2%}")
        print(f"有效预测覆盖率: {metrics['prediction_coverage']:.2%}；"
              f"仅有效预测的准确率: "
              f"{metrics['top1_accuracy_on_valid_predictions']:.2%}" if metrics["top1_accuracy_on_valid_predictions"] is not None
              else "尚无有效预测")
    print(f"汇总：{jpath}\n逐组记录：{cpath}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"校验/评估失败：{exc}") from exc
