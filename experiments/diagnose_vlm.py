"""Single-image or pairwise VLM diagnostics using the shared configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageOps
from experiments.run_testA_batch import read_input_groups
from src.pipeline import load_config
from src import vlm_eval


def argument_parser():
    parser = argparse.ArgumentParser(description="VLM 诊断；默认只预览，--online 将发送图片并可能计费")
    parser.add_argument("kind", choices=["single", "pair"])
    parser.add_argument("--group", help="场景 ID，默认首组")
    parser.add_argument("--image-id", help="单图或比较中的第一张，默认首张")
    parser.add_argument("--other-image-id", help="比较中的第二张，默认另一张")
    parser.add_argument("--model-id", help="覆盖公共配置的模型 ID")
    parser.add_argument("--online", action="store_true", help="显式允许真实在线调用")
    return parser


def as_candidate(row):
    with Image.open(ROOT / row["image_path"]) as source:
        width, height = ImageOps.exif_transpose(source).size
    return {**row, "crop_id": 0, "box": [0, 0, width, height],
            "image_width": width, "image_height": height,
            "crop_path": row["image_path"], "is_original": True,
            "subject_coverage": None, "saliency_retention": None}


def run(args):
    _, groups = read_input_groups(ROOT / "data/testA/manifest.json")
    group = next(((gid, rows) for gid, rows in groups if not args.group or gid == args.group), None)
    if group is None:
        raise ValueError("未知场景")
    gid, rows = group
    first = next((r for r in rows if not args.image_id or r["image_id"] == args.image_id), None)
    if first is None:
        raise ValueError("图片 ID 不在该组清单中")
    selected = [first]
    if args.kind == "pair":
        other = next((r for r in rows if r != first and
                      (not args.other_image_id or r["image_id"] == args.other_image_id)), None)
        if other is None:
            raise ValueError("比较需要同组内另一张合法图片")
        selected.append(other)
    overrides = {"vlm": {"enabled": True}}
    if args.model_id:
        overrides["vlm"]["model_id"] = args.model_id
    config = load_config(overrides)
    candidates = [as_candidate(row) for row in selected]
    print(f"{gid}: {[r['image_id'] for r in selected]}; model={config['vlm']['model_id']}")
    if not args.online:
        print("仅预览，未发送图片。真实调用请显式添加 --online。")
        return None
    print("正在发送图片到配置的在线服务，可能消耗额度。", flush=True)
    started = time.perf_counter()
    if args.kind == "single":
        result = vlm_eval.understand_image(candidates[0], vlm_eval.DEFAULT_SINGLE_PROMPT, config)
    else:
        result = vlm_eval.compare_images(*candidates, vlm_eval.DEFAULT_PAIR_PROMPT, config)
    output = ROOT / "experiments/results/diagnostics" / (uuid4().hex + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"kind": args.kind, "model_id": config["vlm"]["model_id"],
                                  "elapsed_seconds": round(time.perf_counter() - started, 3),
                                  "result": result}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(output.relative_to(ROOT))
    return output


if __name__ == "__main__":
    try:
        run(argument_parser().parse_args())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
