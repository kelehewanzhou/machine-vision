# 智能选片系统交付与演示

## 启动

在项目目录运行 `python app.py` 或 `python pipeline.py`，也可以双击 `启动界面.bat`。
当前环境已安装基础算法所需依赖。其他电脑先运行：

```powershell
python -m pip install -r requirements-gui.txt
```

要求 Python 自带 Tkinter。已在 Windows / Python 3.13.9 / Tk 8.6 / Pillow 12.0.0 /
NumPy 2.3.5 / OpenCV 5.1.0 上验证。

电脑可能同时安装多个 Python。运行日志首行会显示当前解释器的完整路径；依赖必须安装到该解释器。
例如使用 Windows Python 3.11 时执行 `py -3.11 -m pip install -r requirements-gui.txt`。
启动批处理优先使用项目 `.venv`，否则使用 Windows Python Launcher 的默认 Python 3，最后回退到 PATH 中的 `python`。
VS Code 直接运行脚本时使用其选定的解释器；缺少依赖的日志会提供该解释器对应的准确安装命令。

## 完整演示步骤

1. 点击“选择文件夹”，选择 `data/testA/A01`，或“批量导入图片”选择同一场景的至少两张 JPEG/PNG。
2. 保持“正式算法（真实评分）”。`best_original` 只评选原图；`best_overall` 同时生成符合主体保留约束的裁剪候选。
3. 点击“启动选片”。后台依次运行主体检测、候选生成、图像质量评分、照片排名，窗口显示进度并支持取消。
4. 在“照片评分与排名”查看每张照片的有效维度和综合分；点击行可联动预览。“全部候选评分”可检查裁剪候选。
5. 顶部显示最佳照片文件名、外部原图 ID、内部 ID、分数及推荐理由。内部安全 ID 与外部文件名的映射保存在导入清单和报告中。
6. 点击“导出 JSON”“导出 CSV”“保存最佳照片”或“保存最佳框图”，选择保存位置。

“保存最佳照片”导出实际选中的原图或裁剪像素为 PNG；“最佳框图”保留完整原图并叠加候选框。
原始照片按字节复制进入项目，不会被覆盖或重新编码。

## 模型与评分状态

默认运行真实的清晰度、曝光、色彩和构图算法，无需网络。YuNet 权重位于
`models/face_detection_yunet_2023mar.onnx`，支持项目中文路径；无法使用时采用显著性主体检测并记录降级。

NIMA 美学默认关闭。缺失维度显示 `—` / JSON `null`，有效权重重新分配，结果标记 `partial`。
这是可导出的有效选片结果。没有真实模型输出时不会填造美学分；关闭 VLM 不会影响基础演示。
需要美学模型时安装 `requirement.txt` 中的可选依赖并勾选“NIMA 美学”；首次加载权重可能需要下载。
纯色图等无法定位主体的图片可能缺少构图分，仍按可用维度评分。

VLM 已连接到冻结 Top-K 相邻比较计划，默认关闭。使用时在 `configs/default.json` 的
`vlm.model_id` 填写实际视觉模型名，启动前设置环境变量 `PHOTO_VLM_ENDPOINT`
（Chat Completions 兼容服务的完整 URL）及 `PHOTO_VLM_API_KEY`，然后勾选“VLM 复核”。
支持本地兼容服务；无需密钥的本地服务可省略密钥。
只有启用 VLM 且代表照片分差小于阈值时才会向所配置服务发送比较图像。
超时、限流或服务失败会保留数值排名并记录错误。当前未配置在线服务，真实在线推理未验收；
已通过无网络测试验证图像请求封装、比较计划、偏好改序和错误回退。

## 交付文件与接口

- `src/pipeline.py`：完整算法编排实现，GUI 通过它调用各模块。
- 根目录 `pipeline.py`：兼容导入和 GUI 启动入口；依赖同目录 `src` 包，不是独立单文件程序。
- `src/gui/app.py` / `backends.py`：正式后端、进度取消、排名与导出接入。
- `src/crop.py`：统一配置及原图构图信息，修复中文目录权重读取。
- `src/score.py`：按配置启停 NIMA、统一 EXIF/透明白底、符合评分契约。
- `src/vlm_eval.py`：可配置的视觉服务适配器。
- `tests/test_pipeline.py` / `tests/test_gui_flow.py`：流程与 GUI 导出验收。

```python
from pipeline import select_scene

result = select_scene(
    "scene_001",
    [
        {"group_id": "scene_001", "image_id": "photo_a", "image_path": "data/testA/A01/03.png"},
        {"group_id": "scene_001", "image_id": "photo_b", "image_path": "data/testA/A01/04.png"},
    ],
    {"mode": "best_overall"},
    # 可省略 run_id 自动生成；显式传入时必须使用未存在的安全目录名。
)
```

每次运行自动保存 `outputs/{run_id}/gui_report.json`、
`scenes/{group_id}/result.json`、`candidates.jsonl`、`comparisons.jsonl` 和 `logs/events.jsonl`。
`gui_report.json` 由 GUI 额外生成；直接调用 `select_scene` 返回标准流程结果。
候选 JSONL 同时保留 crop 和 score 的完整调用信封，以 metadata.module 区分，包含失败项。
同一个 run_id 不覆盖已有结果。必要产物写入失败时返回 `error`，不声称导出成功。

## 验证

```powershell
python -m pytest tests -q
```

`tests/test_dataset.py` 是独立数据集基准脚本，运行方式为 `python tests/test_dataset.py A`，
不作为 pytest fixture 测试收集。缺失的旧 `data/test/` 样例测试会跳过，主要裁剪测试已改为自建确定性图像。

实际 GUI 演示已导入 A01 的 7 张照片（含 GT.jpg），评选出 `06.png`、外部 ID `06`，
默认配置综合分约 `95.64`。这次是操作链路验收，不是数据集准确率测评。
示例导出保存在 `outputs/acceptance_demo/`。
