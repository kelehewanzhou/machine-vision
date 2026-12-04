"""在项目根目录运行：py -3.11 try_vlm_once.py；会真实调用一次API。"""
import json
from pathlib import Path
from PIL import Image
from src.vlm_eval import compare_images, DEFAULT_PAIR_PROMPT

root = Path(__file__).resolve().parent
manifest_path = root / "data/testA/manifest.json"
if not manifest_path.is_file():
    raise SystemExit("找不到 data/testA/manifest.json，请先运行新版 prepare_datasets.py")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
scene = next((g for g in manifest["groups"] if len(g["images"]) >= 2), None)
if scene is None:
    raise SystemExit("没有找到至少两张候选照片的场景")

def as_candidate(row):
    path = root / row["image_path"]
    if not path.is_file():
        raise SystemExit(f"图片不存在：{row['image_path']}；请先重新生成 prepared 图片")
    with Image.open(path) as im:
        w, h = im.size
    return {**row, "crop_id": 0, "box": [0, 0, w, h],
            "image_width": w, "image_height": h,
            "crop_path": row["image_path"], "is_original": True,
            "subject_coverage": None, "saliency_retention": None}

# 不依赖五维评分；仅验证 API 是否能真正比较两张图片。
config = {
    "schema_version": "1.0",
    "vlm": {
        "enabled": True,
        "model_id": "openai/gpt-5.4-nano",
        "prompt_id": "pairwise_v1",
        "timeout_seconds": 30,
        "max_retries": 0,
        "backend_options": {
            "endpoint_env": "PHOTO_VLM_ENDPOINT",
            "api_key_env": "PHOTO_VLM_API_KEY"
        }
    }
}
a, b = [as_candidate(row) for row in scene["images"][:2]]
print("场景:", scene["group_id"], "比较:", a["image_id"], b["image_id"])
result = compare_images(a, b, DEFAULT_PAIR_PROMPT, config)
print(json.dumps(result, ensure_ascii=False, indent=2))
