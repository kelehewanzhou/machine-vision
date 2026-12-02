"""GUI 文件处理和展示校验；正式业务校验仍由未来的 contracts/pipeline 负责。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import warnings

from PIL import Image, ImageDraw, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIMENSIONS = ("sharpness", "exposure", "color", "aesthetic", "composition")
LABELS = ("清晰度", "曝光", "色彩", "美学", "构图")
EXTENSIONS = {".jpg", ".jpeg", ".png"}


class Cancelled(Exception):
    """仅用于 GUI 演示和导入任务的协作取消。"""


def project_path(relative, root=None):
    root = PROJECT_ROOT if root is None else Path(root)
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"不是合法的项目相对路径：{relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("路径超出项目目录")
    return resolved


def load_rgb(path, max_pixels=40_000_000):
    """预览与导入沿用接口中的方向、透明背景及像素上限约定。"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("仅支持 JPEG / PNG 实际图像格式")
            if source.width * source.height > max_pixels:
                raise ValueError(f"图片超过 {max_pixels:,} 像素上限")
            oriented = ImageOps.exif_transpose(source)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                return Image.alpha_composite(background, rgba).convert("RGB")
            return oriented.convert("RGB")


def atomic_text(path, content, encoding="utf-8"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding=encoding, newline="",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_json(path, payload):
    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def import_images(paths, group_id, existing_sources, progress, cancel, root=None,
                  max_pixels=40_000_000):
    """工作线程中验证、原样复制，返回清单及 PIL 缩略图；从不创建 Tk 对象。"""
    root = PROJECT_ROOT if root is None else Path(root)
    imported, errors, seen = [], [], set(existing_sources)
    skipped = 0
    for index, source_path in enumerate(paths):
        if cancel.is_set():
            break
        source = Path(source_path).resolve()
        source_key = os.path.normcase(str(source))
        if source_key in seen:
            skipped += 1
            progress(index + 1, len(paths), f"已跳过重复文件：{source.name}")
            continue
        try:
            if source.suffix.lower() not in EXTENSIONS:
                raise ValueError("只支持 .jpg / .jpeg / .png")
            image = load_rgb(source, max_pixels)
            width, height = image.size
            image.thumbnail((72, 54), Image.Resampling.LANCZOS)
            image_id = "img_" + hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:20]
            relative = f"data/raw/{group_id}/{image_id}{source.suffix.lower()}"
            target = project_path(relative, root)
            target.parent.mkdir(parents=True, exist_ok=True)
            # 导入文件逐字节复制；保留原文件和 EXIF，不重新编码。
            shutil.copyfile(source, target)
            imported.append({
                "record": {"group_id": group_id, "image_id": image_id, "image_path": relative},
                "external_image_id": source.stem,
                "filename": source.name,
                "source_path": str(source),
                "source_key": source_key,
                "width": width, "height": height, "thumbnail": image,
            })
            seen.add(source_key)
        except (OSError, ValueError, Image.DecompressionBombError,
                Image.DecompressionBombWarning) as exc:
            errors.append(f"{source.name}：{exc}")
        progress(index + 1, len(paths), f"导入 {index + 1}/{len(paths)}：{source.name}")
    return {"items": imported, "errors": errors, "skipped": skipped,
            "cancelled": cancel.is_set()}


def manifest(items):
    return [{key: value for key, value in item.items()
             if key not in {"thumbnail", "source_key", "source_path"}} for item in items]


def candidate_key(item):
    return item["group_id"], item["image_id"], item["crop_id"]


def validate_display_result(result, records, mode, root=None):
    """只校验 GUI 展示所需形状和身份，避免坏接口结果导致空白页或错图。"""
    if result.get("schema_version") != "1.0":
        raise ValueError("算法返回的 schema_version 必须为 1.0")
    if result.get("status") not in {"ok", "partial", "error"}:
        raise ValueError("算法返回了未知状态")
    if not isinstance(result.get("errors"), list) or not isinstance(result.get("reason"), str):
        raise ValueError("算法结果缺少 errors 或 reason")
    if result["status"] == "error":
        if result.get("data") is not None or not result["errors"]:
            raise ValueError("error 结果必须有错误详情且 data=null")
        return
    if result["status"] == "partial" and not result["errors"]:
        raise ValueError("partial 结果必须包含错误详情")
    scene = result["data"]["scene"]
    if scene["mode"] != mode or scene["group_id"] != records[0]["group_id"]:
        raise ValueError("算法返回了不同的模式或场景")
    original_map = {item["image_id"]: item for item in records}
    candidates = {}
    for candidate in scene["candidates"]:
        key = candidate_key(candidate)
        if key in candidates:
            raise ValueError("算法返回了重复候选主键")
        original = original_map.get(candidate["image_id"])
        if original is None or candidate["group_id"] != original["group_id"]:
            raise ValueError("候选的原图 ID 不属于本次输入")
        if candidate["image_path"] != original["image_path"]:
            raise ValueError("候选与原图路径不一致")
        crop_id = candidate["crop_id"]
        if type(crop_id) is not int or crop_id < 0:
            raise ValueError("候选 crop_id 必须为非负整数")
        width, height = candidate["image_width"], candidate["image_height"]
        box = candidate["box"]
        if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
                or not isinstance(box, list) or len(box) != 4
                or any(type(n) is not int for n in box)):
            raise ValueError("候选尺寸或裁剪框类型非法")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("候选裁剪框越界")
        if candidate["is_original"] is not (crop_id == 0):
            raise ValueError("候选 is_original 与 crop_id 不一致")
        if crop_id == 0 and (box != [0, 0, width, height]
                             or candidate["crop_path"] != candidate["image_path"]):
            raise ValueError("原图候选必须使用完整原图")
        if mode == "best_original" and crop_id != 0:
            raise ValueError("best_original 不允许返回裁剪候选")
        for dimension in (*DIMENSIONS, "total"):
            value = candidate[f"{dimension}_score"]
            if value is None and dimension != "total":
                continue
            if type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("候选分数必须为 0–100 有限数；缺失维度使用 null")
        for field in ("image_path", "crop_path"):
            if not project_path(candidate[field], root).is_file():
                raise ValueError(f"候选图片不存在：{candidate[field]}")
        candidates[key] = candidate
    if not candidates or not scene["ranking"]:
        raise ValueError("成功结果必须有候选和排名")
    ranked_ids = set()
    for rank, item in enumerate(scene["ranking"], 1):
        key = candidate_key(item)
        if key not in candidates or item["rank"] != rank or item["image_id"] in ranked_ids:
            raise ValueError("排名必须连续、每张原图仅一项，且对应有效候选")
        ranked_ids.add(item["image_id"])
        for field in ("box", "crop_path", "total_score", "is_original"):
            if item[field] != candidates[key][field]:
                raise ValueError(f"排名和候选的 {field} 不一致")
    first = scene["ranking"][0]
    for selected, field in (("selected_image_id", "image_id"), ("selected_crop_id", "crop_id"),
                            ("selected_box", "box"), ("selected_crop_path", "crop_path")):
        if scene[selected] != first[field]:
            raise ValueError("最佳照片与排名首项不一致")


def build_report(result, items, config, is_demo):
    return {
        "gui_report_version": "1.0",
        "is_demo": is_demo,
        "notice": "模拟分数，仅用于 GUI 演示，不代表算法评价。" if is_demo else "正式算法返回结果。",
        "parameters": {"mode": config["mode"], "weights": config["score"]["weights"],
                       "top_k": config["rank"]["top_k"], "vlm_enabled": config["vlm"]["enabled"]},
        "image_manifest": manifest(items),
        "result": result,
    }


def csv_text(report):
    import io

    scene = report["result"]["data"]["scene"]
    mapping = {item["record"]["image_id"]: item for item in report["image_manifest"]}
    ranks = {candidate_key(item): item["rank"] for item in scene["ranking"]}
    fields = ["is_demo", "group_id", "image_id", "external_image_id", "filename", "crop_id",
              "rank", "selected", *[f"{d}_score" for d in DIMENSIONS], "total_score",
              "score_status", "box", "image_path", "crop_path", "reason"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for candidate in scene["candidates"]:
        row = {key: candidate.get(key) for key in fields}
        source = mapping[candidate["image_id"]]
        row.update(is_demo=report["is_demo"], external_image_id=source["external_image_id"],
                   filename=source["filename"], rank=ranks.get(candidate_key(candidate)),
                   selected=(candidate["image_id"] == scene["selected_image_id"]
                             and candidate["crop_id"] == scene["selected_crop_id"]),
                   box=json.dumps(candidate["box"]), reason=scene["reason"])
        # 防止 Excel 把文件名或模型理由解释成公式。
        row = {key: ("'" + value if isinstance(value, str)
                      and value.lstrip().startswith(("=", "+", "-", "@")) else value)
               for key, value in row.items()}
        writer.writerow(row)
    return stream.getvalue()


def annotated_image(candidate, is_demo, root=None):
    image = load_rgb(project_path(candidate["image_path"], root))
    draw = ImageDraw.Draw(image)
    x1, y1, x2, y2 = candidate["box"]
    draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline="#00c896",
                   width=max(2, min(image.size) // 180))
    label = f"{'DEMO | ' if is_demo else ''}{candidate['image_id']} | crop={candidate['crop_id']}"
    draw.rectangle((0, 0, min(image.width, 560), 28), fill="#102c3b")
    draw.text((8, 8), label, fill="white")
    return image
