"""智能选片项目数据准备（GT 本身是 TestA 每组的候选图）。

放在项目根目录，运行：py -3.11 prepare_datasets.py

TestA：将每组全部原图（包括 GT.jpg）转换为同一 PNG 格式、保存到中性文件名的 prepared/ 下，
       生成 data/testA/manifest.json、dataset_inventory.csv，
       以及仅供离线评价使用的 data/annotations/testA_gt_labels.json。
TestB：默认完全不改动；若需要重新生成清单，添加 --include-testB。

注意：不修改原始照片；不读取或使用旧人工投票；需要 pillow（py -3.11 -m pip install pillow），不需要API。
"""
from __future__ import annotations


import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
EXTS = {".jpg", ".jpeg", ".png"}
GT_STEMS = {"gt", "ground_truth", "groundtruth"}


def natural_key(value: str):
    return [int(x) if x.isdecimal() else x.casefold()
            for x in re.split(r"(\d+)", value)]


def safe_id(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    if not result or not re.fullmatch(r"[A-Za-z0-9_-]+", result):
        raise ValueError(f"非法场景名：{value!r}")
    return result


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def dump_json(file: Path, data: dict) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dump_csv(file: Path, rows: list[dict], fieldnames: list[str]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def scene_folders(dataset_path: Path, dataset_name: str) -> list[Path]:
    prefix = "A" if dataset_name == "testA" else "B"
    folders = [p for p in dataset_path.iterdir()
               if p.is_dir() and re.fullmatch(prefix + r"\d+", p.name, re.IGNORECASE)]
    return sorted(folders, key=lambda x: natural_key(x.name))


def scene_photos(folder: Path) -> list[Path]:
    return sorted([p for p in folder.iterdir() if p.is_file() and
                   not p.is_symlink() and p.suffix.lower() in EXTS],
                  key=lambda x: natural_key(x.name))


def process_test_a() -> tuple[int, int]:
    dataset_path = DATA_ROOT / "testA"
    if not dataset_path.is_dir():
        raise ValueError("找不到 data/testA，请先确认照片所在目录")
    scenes = scene_folders(dataset_path, "testA")
    if not scenes:
        raise ValueError("data/testA 中没有 A01、A02 等场景文件夹")

    manifest = {"schema_version": "1.0", "dataset_id": "testA", "groups": []}
    labels = {"schema_version": "1.0", "dataset_id": "testA",
              "label_type": "ground_truth_candidate", "groups": []}
    audits = []
    all_ids = set()

    # 先预检所有场景，避免缺少 GT 时写出一个看似完整的清单。
    data = []
    for folder in scenes:
        group = safe_id(folder.name)
        photos = scene_photos(folder)
        gt = [x for x in photos if x.stem.casefold() in GT_STEMS]
        if len(gt) != 1:
            raise ValueError(f"{group}: 期望且仅允许1张 GT 图片，实际 {len(gt)} 张")
        if len(photos) < 2:
            raise ValueError(f"{group}: 包括 GT 在内不足2张候选图片")
        data.append((group, photos, gt[0]))

    # 所有候选（包括GT）统一保存为PNG，避免GT因独有的.jpg后缀暴露。
    # 保留像素视觉内容，统一RGB通道和EXIF方向，不修改原始照片。
    # 顺序经过确定性打乱，GT 不会固定为最后一项。不要将 labels 传给选片流程。
    prepared = dataset_path / "prepared"
    for group, photos, gt in data:
        seed = int.from_bytes(hashlib.sha256(("photo-eval-neutral-v1|" + group).encode()).digest()[:8], "big")
        photo_order = list(photos)
        random.Random(seed).shuffle(photo_order)
        entries = []
        gt_id = None
        for index, original in enumerate(photo_order, start=1):
            image_id = f"{group}_img{index:03d}"
            if image_id in all_ids:
                raise ValueError(f"重复的 image_id: {image_id}")
            all_ids.add(image_id)
            output = prepared / group / f"img{index:03d}.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            # 原JPEG解码后转PNG不再增加有损压缩；但不会消除原JPEG已存在的压缩痕迹。
            with Image.open(original) as source:
                transformed = ImageOps.exif_transpose(source)
                if transformed.mode in ("RGBA", "LA") or "transparency" in transformed.info:
                    rgba = transformed.convert("RGBA")
                    canvas = Image.new("RGB", rgba.size, "white")
                    canvas.paste(rgba, mask=rgba.getchannel("A"))
                    transformed = canvas
                else:
                    transformed = transformed.convert("RGB")
                transformed.save(output, format="PNG")
            entries.append({"group_id": group, "image_id": image_id,
                            "image_path": relative(output)})
            if original == gt:
                gt_id = image_id
        assert gt_id is not None
        # 若之前生成过 img001.jpg 等旧副本，清理脚本自身创建的旧格式文件。
        for old in (prepared / group).iterdir():
            if old.is_file() and re.fullmatch(r"img\d{3}\.(?:jpg|jpeg)", old.name, re.IGNORECASE):
                old.unlink()
        manifest["groups"].append({"group_id": group, "images": entries})
        labels["groups"].append({"group_id": group,
                                 "best_image_ids": [gt_id], "disputed": False})
        audits.append({"dataset_id": "testA", "group_id": group,
                       "candidate_count": len(entries), "has_gt": True,
                       "candidate_image_ids": ";".join(x["image_id"] for x in entries),
                       "warning": ""})

    dump_json(dataset_path / "manifest.json", manifest)
    dump_json(DATA_ROOT / "annotations" / "testA_gt_labels.json", labels)
    dump_csv(dataset_path / "dataset_inventory.csv", audits,
             ["dataset_id", "group_id", "candidate_count", "has_gt",
              "candidate_image_ids", "warning"])
    count = sum(len(x["images"]) for x in manifest["groups"])
    print(f"[testA] {len(scenes)} 组；{count} 张候选（含每组 GT）；单图组 0")
    print("  选片清单：data/testA/manifest.json")
    print("  GT答案文件（离线评价专用）：data/annotations/testA_gt_labels.json")
    print("  核查表：data/testA/dataset_inventory.csv")
    print("  已将候选统一为PNG放入 data/testA/prepared/，原始照片保持不变")
    return len(scenes), count


def process_test_b() -> tuple[int, int]:
    dataset_path = DATA_ROOT / "testB"
    if not dataset_path.is_dir():
        print("[testB] 本地无 data/testB，跳过（不会创建空数据集）")
        return (0, 0)
    scenes = scene_folders(dataset_path, "testB")
    if not scenes:
        print("[testB] 无 Bxx 场景，跳过")
        return (0, 0)
    manifest = {"schema_version": "1.0", "dataset_id": "testB", "groups": []}
    audits = []
    all_ids = set()
    for folder in scenes:
        group = safe_id(folder.name)
        photos = scene_photos(folder)
        entries = []
        for photo in photos:
            image_id = f"{group}_{safe_id(photo.stem)}"
            if image_id in all_ids:
                raise ValueError(f"TestB 重复 image_id：{image_id}")
            all_ids.add(image_id)
            entries.append({"group_id": group, "image_id": image_id,
                            "image_path": relative(photo)})
        manifest["groups"].append({"group_id": group, "images": entries})
        warning = "" if len(entries) >= 2 else "候选少于2张"
        audits.append({"dataset_id": "testB", "group_id": group,
                       "candidate_count": len(entries),
                       "candidate_image_ids": ";".join(x["image_id"] for x in entries),
                       "warning": warning})
    dump_json(dataset_path / "manifest.json", manifest)
    dump_csv(dataset_path / "dataset_inventory.csv", audits,
             ["dataset_id", "group_id", "candidate_count", "candidate_image_ids", "warning"])
    count = sum(len(x["images"]) for x in manifest["groups"])
    print(f"[testB] {len(scenes)} 组；{count} 张候选；无GT标签")
    return len(scenes), count


def main() -> None:
    parser = argparse.ArgumentParser(description="重建包含GT候选的TestA；默认不修改TestB")
    parser.add_argument("--include-testB", action="store_true", help="按需更新TestB清单")
    args = parser.parse_args()
    if not DATA_ROOT.is_dir():
        raise SystemExit("请将 prepare_datasets.py 放到项目根目录（与 data、src 同级）")
    process_test_a()
    if args.include_testB:
        process_test_b()
    else:
        print("[testB] 保持原样，不修改文件")
    print("完成：现在只使用 GT 作为 TestA 正式真值，不使用原三人投票。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"数据准备失败：{exc}") from exc
