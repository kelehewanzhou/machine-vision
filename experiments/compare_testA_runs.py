"""比较 TestA 完整20组的无VLM / 有VLM结果（不调用API）。"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments import evaluate as ev


def find_csv(path: Path) -> Path:
    return path / "predictions.csv" if path.is_dir() else path


def get_full(path: Path, groups: dict) -> tuple[dict, dict]:
    pred = ev.load_predictions(path)
    if set(pred) != set(groups):
        raise ValueError(f"{path} 不包含全部 {len(groups)} 组。请先完成20组实验再比较。")
    with path.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    return pred, {r["group_id"]: r for r in raw}


def main():
    p = argparse.ArgumentParser(description="对比完整TestA两组实验：无VLM vs 有VLM")
    p.add_argument("--baseline", type=Path, required=True, help="无VLM实验目录或predictions.csv")
    p.add_argument("--vlm", type=Path, required=True, help="有VLM实验目录或predictions.csv")
    p.add_argument("--out-dir", type=Path, default=Path("experiments/results/comparison"))
    args = p.parse_args()
    base_path, vlm_path = find_csv(args.baseline), find_csv(args.vlm)
    try:
        groups = ev.read_manifest(ROOT / "data/testA/manifest.json")
        labels = ev.read_labels(ROOT / "data/annotations/testA_gt_labels.json", groups)
        base, base_raw = get_full(base_path, groups)
        vlm, vlm_raw = get_full(vlm_path, groups)
        if any(row.get("vlm_enabled") != "0" or row.get("mode") != "best_original" for row in base_raw.values()):
            raise ValueError("baseline不是关闭VLM的best_original实验")
        if any(row.get("vlm_enabled") != "1" or row.get("mode") != "best_original" for row in vlm_raw.values()):
            raise ValueError("vlm不是开启VLM的best_original实验")
        base_m, _ = ev.evaluate(groups, labels, base)
        vlm_m, _ = ev.evaluate(groups, labels, vlm)
        rows = []
        for gid, candidates in groups.items():
            a, b, gt = base[gid], vlm[gid], labels[gid]
            a_valid = a["status"] in ("ok", "partial") and a["selected_image_id"] in candidates
            b_valid = b["status"] in ("ok", "partial") and b["selected_image_id"] in candidates
            a_hit = bool(a_valid and a["selected_image_id"] == gt)
            b_hit = bool(b_valid and b["selected_image_id"] == gt)
            rows.append({"group_id": gid, "gt_image_id": gt,
                         "baseline_image_id": a["selected_image_id"], "vlm_image_id": b["selected_image_id"],
                         "baseline_hit": int(a_hit), "vlm_hit": int(b_hit),
                         "changed": int(a["selected_image_id"] != b["selected_image_id"]),
                         "corrected_by_vlm": int(not a_hit and b_hit),
                         "worsened_by_vlm": int(a_hit and not b_hit),
                         "vlm_comparisons": vlm_raw[gid].get("vlm_comparisons", ""),
                         "vlm_success": vlm_raw[gid].get("vlm_success", ""),
                         "vlm_applied": vlm_raw[gid].get("vlm_applied", "")})
        out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
        out.mkdir(parents=True, exist_ok=True)
        with (out / "compare_per_group.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        summary = {"dataset_id": "testA", "groups": len(groups),
                   "baseline": {"correct": base_m["correct_predictions"], "accuracy": base_m["top1_accuracy_all_groups"],
                                "coverage": base_m["prediction_coverage"]},
                   "with_vlm": {"correct": vlm_m["correct_predictions"], "accuracy": vlm_m["top1_accuracy_all_groups"],
                                "coverage": vlm_m["prediction_coverage"]},
                   "delta_accuracy": vlm_m["top1_accuracy_all_groups"] - base_m["top1_accuracy_all_groups"],
                   "corrected_by_vlm": sum(r["corrected_by_vlm"] for r in rows),
                   "worsened_by_vlm": sum(r["worsened_by_vlm"] for r in rows),
                   "changed_recommendations": sum(r["changed"] for r in rows),
                   "vlm_calls": sum(int(r["vlm_comparisons"] or 0) for r in rows),
                   "vlm_calls_success": sum(int(r["vlm_success"] or 0) for r in rows),
                   "note": "TestA开发集评价；如果参与调参，不能宣称独立测试准确率"}
        (out / "compare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"无VLM: {summary['baseline']['correct']}/{len(groups)} = {summary['baseline']['accuracy']:.1%}")
        print(f"有VLM: {summary['with_vlm']['correct']}/{len(groups)} = {summary['with_vlm']['accuracy']:.1%}")
        print(f"VLM纠正 {summary['corrected_by_vlm']} 组，改错 {summary['worsened_by_vlm']} 组；比较成功 {summary['vlm_calls_success']}/{summary['vlm_calls']}")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 4))
            vals = [summary["baseline"]["accuracy"] * 100, summary["with_vlm"]["accuracy"] * 100]
            ax.bar(["Baseline (No VLM)", "With VLM"], vals, width=.55)
            ax.set_ylim(0, 100)
            ax.set_ylabel("Top-1 GT accuracy (%)")
            ax.set_title("TestA: VLM ablation")
            for x, y in enumerate(vals):
                ax.text(x, y + 1.4, f"{y:.1f}%", ha="center")
            fig.tight_layout()
            fig.savefig(out / "compare_accuracy.png", dpi=170)
            plt.close(fig)
            print("已生成对比柱状图：", out / "compare_accuracy.png")
        except ImportError:
            print("未安装matplotlib，已生成真实CSV和JSON；如需图表可运行 py -3.11 -m pip install matplotlib 后重试。")
        print("对比结果：", out)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"比较失败：{exc}") from exc

if __name__ == "__main__":
    main()
