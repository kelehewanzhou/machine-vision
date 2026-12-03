"""GUI 后端接缝。DemoBackend 是模拟数据夹具，绝不作为正式算法回退。"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import json

from .support import (Cancelled, DIMENSIONS, PROJECT_ROOT, load_rgb,
                      project_path, write_json, atomic_text)


class PipelineBackend:
    """仅此处连接正式接口，不在 GUI 内拆开调用算法成员的模块。"""

    def run(self, group_id, images, config, *, run_id, progress, cancel):
        try:
            module = importlib.import_module("src.pipeline")
        except ModuleNotFoundError as exc:
            if exc.name == "src.pipeline":
                raise RuntimeError("未找到 src/pipeline.py，请检查交付文件是否完整。") from exc
            raise RuntimeError(f"正式算法缺少依赖：{exc.name}，请检查算法运行环境。") from exc
        select_scene = getattr(module, "select_scene", None)
        if not callable(select_scene):
            raise RuntimeError("src.pipeline 中未找到可调用的 select_scene")
        try:
            return select_scene(group_id, deepcopy(images), deepcopy(config), run_id=run_id,
                                progress=progress, cancel=cancel)
        except module.PipelineCancelled as exc:
            raise Cancelled(str(exc)) from exc


class DemoBackend:
    """由文件身份派生可复现的虚构分数，用于核验 GUI，未分析图像质量。"""

    def __init__(self, root=None):
        self.root = PROJECT_ROOT if root is None else root

    def run(self, group_id, images, config, *, run_id, progress, cancel):
        candidates, representatives = [], []
        for index, record in enumerate(images):
            if cancel.is_set():
                raise Cancelled("演示已取消")
            image = load_rgb(project_path(record["image_path"], self.root),
                             config["image"]["max_image_pixels"])
            width, height = image.size
            boxes = [[0, 0, width, height]]
            if config["mode"] == "best_overall" and width >= 10 and height >= 10:
                boxes.append([width // 10, height // 10, width - width // 10, height - height // 10])
            per_image = []
            seed = hashlib.sha256(record["image_id"].encode()).digest()
            for crop_id, box in enumerate(boxes):
                if cancel.is_set():
                    raise Cancelled("演示已取消")
                scores = {d: float(45 + seed[n] % 46) + 4 * crop_id
                          for n, d in enumerate(DIMENSIONS)}
                crop_path = record["image_path"]
                if crop_id:
                    crop_path = f"outputs/{run_id}/crops/{group_id}/{record['image_id']}/{crop_id}.png"
                    target = project_path(crop_path, self.root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    image.crop(tuple(box)).save(target, format="PNG")
                candidate = {
                    **record, "crop_id": crop_id, "box": box, "image_width": width,
                    "image_height": height, "crop_path": crop_path, "is_original": crop_id == 0,
                    "subject_coverage": None, "saliency_retention": None,
                    "raw_scores": dict(scores),
                    **{f"{d}_score": value for d, value in scores.items()},
                    "effective_weights": dict(config["score"]["weights"]),
                    "total_score": sum(scores[d] * config["score"]["weights"][d] for d in DIMENSIONS),
                    "score_status": "ok", "normalization_id": "gui_demo_only_v1",
                    "scoring_profile_id": "gui_demo_only_v1",
                    "metadata": {"is_demo": True},
                }
                per_image.append(candidate)
            candidates.extend(per_image)
            representatives.append(max(per_image, key=lambda item: item["total_score"]))
            progress(index + 1, len(images), f"生成演示数据 {index + 1}/{len(images)}")
        if cancel.is_set():
            raise Cancelled("演示已取消")
        ordered = sorted(representatives, key=lambda c: (-c["total_score"], c["image_id"], c["crop_id"]))
        low, high = min(c["total_score"] for c in ordered), max(c["total_score"] for c in ordered)
        ranking = []
        for rank, candidate in enumerate(ordered, 1):
            fields = ("group_id", "image_id", "crop_id", "box", "crop_path", "is_original",
                      "total_score", "score_status")
            ranking.append({**{key: candidate[key] for key in fields}, "rank": rank,
                            "group_normalized_score": 50.0 if high == low else
                            100 * (candidate["total_score"] - low) / (high - low)})
        best = ordered[0]
        reason = "【演示数据】此照片的模拟综合分最高；分数由固定规则生成，不代表真实质量。"
        if config["mode"] == "best_overall":
            reason += " 中央裁剪框仅用于演示框选和候选联动。"
        errors = []
        if config["vlm"]["enabled"]:
            reason += " VLM 尚未接入，本次未调用模型。"
            errors.append({"code": "MODEL_UNAVAILABLE", "module": "vlm_eval",
                           "message": "演示后端不调用 VLM，保留模拟数值顺序。",
                           "retryable": False, "context": {"group_id": group_id}})
        scene = {
            "group_id": group_id, "mode": config["mode"],
            "selected_image_id": best["image_id"], "selected_crop_id": best["crop_id"],
            "selected_box": best["box"], "selected_crop_path": best["crop_path"],
            "ranking": ranking, "candidates": candidates, "comparisons": [],
            "vlm_applied": False, "reason": reason,
        }
        base = f"outputs/{run_id}"
        scene_base = f"{base}/scenes/{group_id}"
        artifacts = {"result_path": f"{scene_base}/result.json",
                     "candidates_path": f"{scene_base}/candidates.jsonl",
                     "comparisons_path": f"{scene_base}/comparisons.jsonl",
                     "log_path": f"{base}/logs/events.jsonl"}
        result = {"schema_version": "1.0", "status": "partial" if errors else "ok",
                  "reason": reason, "errors": errors,
                  "data": {"run_id": run_id, "scene": scene, "artifacts": artifacts},
                  "metadata": {"is_demo": True}}
        candidate_envelopes = [{"schema_version": "1.0", "status": "ok", "reason": "模拟候选",
                                "errors": [], "data": c} for c in candidates]
        atomic_text(project_path(artifacts["candidates_path"], self.root),
                    "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in candidate_envelopes))
        atomic_text(project_path(artifacts["comparisons_path"], self.root), "")
        log = {"time": datetime.now(timezone.utc).isoformat(), "run_id": run_id,
               "module": "pipeline", "level": "INFO", "group_id": group_id,
               "code": "GUI_DEMO_ONLY", "message": reason}
        atomic_text(project_path(artifacts["log_path"], self.root), json.dumps(log, ensure_ascii=False) + "\n")
        write_json(project_path(artifacts["result_path"], self.root), result)
        return result
