"""在项目根目录执行：py -3.11 try_single_image.py（会真实调用一次在线API）。"""
import json
import time
from pathlib import Path
from PIL import Image
from src.vlm_eval import understand_image, DEFAULT_SINGLE_PROMPT

ROOT = Path(__file__).resolve().parent
manifest_file = ROOT / "data/testA/manifest.json"
if not manifest_file.is_file():
    raise SystemExit("缺少data/testA/manifest.json，请先运行prepare_datasets.py")
manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
scene = next((x for x in manifest["groups"] if x["images"]), None)
if scene is None:
    raise SystemExit("manifest中找不到图片")
row = scene["images"][0]
path = ROOT / row["image_path"]
if not path.is_file():
    raise SystemExit("图片不存在：" + row["image_path"])
with Image.open(path) as pic:
    w, h = pic.size
candidate = {**row, "crop_id": 0, "box": [0, 0, w, h],
             "image_width": w, "image_height": h,
             "crop_path": row["image_path"], "is_original": True,
             "subject_coverage": None, "saliency_retention": None}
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
print("单图测试场景:", scene["group_id"], "图片:", row["image_id"])
start = time.perf_counter()
result = understand_image(candidate, DEFAULT_SINGLE_PROMPT, config)
elapsed = time.perf_counter() - start
print(json.dumps(result, ensure_ascii=False, indent=2))
print("本次单图调用耗时(秒):", round(elapsed, 2))
if result["status"] == "ok":
    out_dir = ROOT / "experiments/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / ("vlm_single_" + scene["group_id"] + "_" + row["image_id"] + ".json")
    out_file.write_text(json.dumps({"elapsed_seconds": round(elapsed, 3), "result": result}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("结果已保存:", out_file.relative_to(ROOT))
