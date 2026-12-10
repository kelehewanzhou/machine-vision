# 智能选片系统

系统从同一场景的多张 JPEG / PNG 照片中选择最佳照片，支持原图选片、裁剪候选、清晰度 / 曝光 / 色彩 / 美学 / 构图评分，以及可选的视觉语言模型（VLM）成对复核。Tkinter 界面提供导入、参数设置、排名、候选框预览和结果导出。


## 安装步骤

在项目根目录打开 PowerShell。代码使用 Python 3.10+ 语法；本次基础功能核查环境为 Windows、Python 3.13.9、Tk 8.6、Pillow 12.0.0，完整 NIMA 环境尚未在本机验证。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m tkinter
```

最后一条会打开 Tk 测试窗口，关闭后继续。Tkinter 由 Python 的 Tcl/Tk 组件提供，缺失时需安装带 Tcl/Tk 的 Python，不能用 `pip install tkinter` 代替。

后文的 `python` 均指装好依赖的解释器。未激活虚拟环境时，替换为 `.\.venv\Scripts\python.exe`；或先运行：

```powershell
.\.venv\Scripts\Activate.ps1
```

如果 PowerShell 阻止激活脚本，直接使用虚拟环境解释器完整路径即可。基础 GUI 和传统指标无需安装深度模型；如需 NIMA，再安装：

```powershell
python -m pip install -r requirements-nima.txt
```

可选依赖包含 torch、torchvision、pyiqa。首次加载 NIMA 可能下载权重；需验证 torch / torchvision 配套情况，安装依赖后仍要手动开启美学评分。旧 `requirements-gui.txt` 与 `requirement.txt` 分别保留为基础 / NIMA 安装的兼容入口。

## 运行方式

### GUI 选片

```powershell
python app.py
```

`python pipeline.py` 启动同一界面，并非命令行批处理。Windows 可双击 `启动界面.bat`，它优先使用项目 `.venv`，否则尝试系统 Python。

当前 GUI 操作统一见 [docs/gui.md](docs/gui.md)。默认真实评分，VLM 与 NIMA 均关闭；模拟演示需显式选择。教师测试使用下述清单批处理，避免用 GUI 哈希 ID 直接评价。

### 准备 TestA

仓库含 A 集 20 组、119 张原始图片（每组含 GT）和 B 集 20 组、93 张图片。prepared 为不提交 Git 的可再生输入，新检出或缺失时先生成：

```powershell
python prepare_datasets.py
python experiments/run_testA_batch.py --dry-run
python experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_gt_labels.json
```

准备脚本保留原图，统一方向、RGB / 白底透明通道和 PNG 格式，确定性打乱后生成 `data/testA/prepared/Axx/imgNNN.png`，并更新清单、GT 标签、核查表；同时清理其生成目录内旧 `imgNNN.jpg/jpeg` 副本，不改原始 Axx 目录。

现行评估将 **GT.jpg 本身纳入候选集**，中性编号后的 ID 为该组唯一真值。该解释应与教师实际选片 ID 核对。标签仅供离线评价，不进入评分或模型提示词；旧 PNG 人工投票标签不再使用。

不带 `--predictions` 的评价命令只校验清单与标签关系，**不计算准确率，也不验证所有图片是否存在 / 可解码**。批处理 `--dry-run` 会检查需要的候选路径。

### TestA 批处理与评价

```powershell
python experiments/run_testA_batch.py --vlm off --nima off --mode best_original --tag baseline_original
python experiments/run_testA_batch.py --vlm off --nima off --mode best_overall --tag baseline_overall
```

`--tag` 须使用尚未存在的标识。结果位于 `experiments/results/batch/{tag}/`：

- `predictions.csv`：逐组预测、状态、模式、耗时、VLM 调用情况和结果路径。
- `summary.json`：配置摘要、是否完成全部 20 组及指标。
- `per_group_evaluation.csv`：逐组 GT 与预测比较。

主指标为全 20 组 Top-1 命中率，缺失 / 无效预测计入分母；同时报告有效预测覆盖率。`partial` 且 ID 合法时仍可评价。裁剪模式按原图 ID 判断命中，不能用该指标代表裁剪美学质量。

重算已有预测：

```powershell
python experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_gt_labels.json --predictions experiments/results/batch/baseline_original/predictions.csv --mode best_original --out-dir experiments/results/eval_baseline_original
```

支持 CSV、JSON、JSONL 或递归包含标准 `result.json` 的目录。请指定某次实验：不要混扫整个 `outputs/`，其中可能有重复场景、GUI 哈希 ID、演示或不同模式。GUI 导出的 `gui_report.json` 有额外包装，当前不能直接传给评价脚本。不同实验使用不同 `--out-dir`，防止同模式摘要被覆盖。

### 可选 NIMA 和 VLM

NIMA 依赖安装好后，在 GUI 勾选“NIMA 美学”或批处理传 `--nima on`。检查实际 `aesthetic_score` 非空，并与同清单、同模式的关闭版本对比，不能只看开关。

VLM 需要兼容 Chat Completions 的视觉服务。在 `configs/default.json` 中设置服务真实支持的 `vlm.model_id`，并在启动程序的同一终端设置：

```powershell
$env:PHOTO_VLM_ENDPOINT = "https://your-service.example/v1/chat/completions"
$env:PHOTO_VLM_API_KEY = "your-api-key"
python experiments/diagnose_vlm.py pair --group A01
```

endpoint 须为完整 HTTPS 接口 URL，示例地址和密钥不能直接使用。当前实现要求 key 非空，包括本地服务。诊断入口继承公共配置，`single` / `pair` 分别保留单图理解与成对比较能力；默认只预览，显式添加 `--online` 才发送图片并可能计费，可用 `--image-id`、`--other-image-id`、`--model-id` 指定参数。单图理解尚未自动进入主排序，旧脚本已归档。

```powershell
python experiments/run_testA_batch.py --vlm on --nima off --limit 1 --tag vlm_smoke
python experiments/run_testA_batch.py --vlm on --nima off --confirm-vlm-batch --tag with_vlm
python experiments/compare_testA_runs.py --baseline experiments/results/batch/baseline_original --vlm experiments/results/batch/with_vlm
```

批量在线调用需显式传 `--confirm-vlm-batch`，可能消耗服务额度。仅冻结 Top-K 内分差满足条件的相邻候选会比较；`0/0` 表示未触发。比较脚本仅适用完整 `best_original` 无 / 有 VLM 两批结果；绘图另需 `matplotlib`，缺失时仍输出 CSV / JSON。

### TestB 预测

B 集没有公开真值，只提交预测 ID，不报告准确率。如需生成 B 清单：

```powershell
python prepare_datasets.py --include-testB
```

该命令同时重建 A 集生成文件。现有 A 批处理与评价脚本专用于 A，不能直接用于 B。当前可逐组 GUI 选片并导出外部文件 ID，或后续编写独立批处理读取 B 清单、调用 `src.pipeline.select_scene()`。提交前核对 20 组齐全、ID 对应原文件，格式遵循教师要求。

## 参数说明

公共配置为 [`configs/default.json`](configs/default.json)。GUI 未暴露的参数在此设置后重启。旧根配置已归档，不将过时字段并入现行配置。以下为实际默认值：

| 参数 | 默认值 | 含义 / 范围 |
|---|---|---|
| `mode` | `best_original` | 仅原图；`best_overall` 允许裁剪，每张原图只占一个名次 |
| `image.max_image_pixels` | 40000000 | 解码像素上限，正整数 |
| `score.weights` | 0.25 / 0.20 / 0.15 / 0.20 / 0.20 | 清晰度 / 曝光 / 色彩 / 美学 / 构图；有限非负、和为1 |
| `score.aesthetic_enabled` | `false` | 是否调用 NIMA |
| `score.model_id` | `nima` | 当前美学模型支持项 |
| `score.normalization_id` | `score_norm_v1` | 公共归一化版本；模块内部默认已为 v2，待统一 |
| `score.scoring_profile_id` | `score_profile_v1` | 公共评分版本；模块内部默认已为 v2，待统一 |
| `crop.aspect_ratios` | 1:1、4:5、16:9 | `[宽,高]` 正整数对 |
| `crop.scales` | 0.8、0.9、1.0 | 最大内接矩形的线性尺度，`(0,1]` |
| `crop.positions` | 0、0.5、1 | 横 / 纵组合位置，`[0,1]` |
| `crop.iou_threshold` | 0.85 | IoU 达阈值即去重，`(0,1]` |
| `crop.backend_options.subject_coverage_min` | 0.90（代码默认） | 主体覆盖率下限，`[0,1]` |
| `crop.backend_options.saliency_retention_min` | 0.70（代码默认） | 显著性保留率下限，`[0,1]` |
| `crop.backend_options.face_score_threshold` | 0.80（代码默认） | YuNet 检测阈值 |
| `crop.backend_options.face_max_side` | 1280（代码默认） | 人脸检测缩放长边 |
| `crop.backend_options.face_model_path` | `models/face_detection_yunet_2023mar.onnx` | 人脸权重路径；不可用时尝试显著性定位 |
| `rank.top_k` | 3 | 整数≥2；复核照片上限，并非只输出 K 项 |
| `rank.score_gap_threshold` | 5.0 | 分差严格小于该值才计划比较 |
| `rank.vlm_confidence_threshold` | 0.7 | 置信度严格大于该值才采纳 a/b，tie 保持数值顺序 |
| `rank.prefer_original_threshold` | 3.0 | 裁剪优势不足该值保留原图，恰好3分可选裁剪 |
| `vlm.enabled` | `false` | 在线使用需显式开启并配置服务 |
| `vlm.model_id` | `openai/gpt-5.4-nano` | 仓库配置字符串，须与实际服务匹配 |
| `vlm.prompt_id` | `pairwise_v1` | 成对提示词版本 |
| `vlm.timeout_seconds` | 30 | 单次超时秒数，正数 |
| `vlm.max_retries` | 0 | 初次之外重试次数，0～2 |
| `runtime.run_id` | `null` | 入口注入唯一标识，已有目录不覆盖 |

批处理另支持 `--group A01`、`--limit N`、`--dry-run`、`--tag 标识`、`--weights 清晰度 曝光 色彩 美学 构图`；运行 `python experiments/run_testA_batch.py --help` 查看。

缺失维度为 `null`，GUI 显示 `—`，其它有效权重重新归一化。只关闭 NIMA 且其它四维有效时，权重为 0.3125 / 0.25 / 0.1875 / 0 / 0.25，通常返回 `partial`。

## 模块与输出

| 路径 | 职责 |
|---|---|
| `app.py`、根 `pipeline.py` | GUI 启动与兼容入口 |
| `src/pipeline.py` | 配置合并、流程、异常汇总和保存 |
| `src/crop.py` | 候选框、主体定位、过滤和去重 |
| `src/score.py` | 五维评分、归一化和权重 |
| `src/rank.py` | 每图代表、粗排、复核计划和偏好融合 |
| `src/vlm_eval.py` | 真实图片传输、单图理解、成对比较和校验 |
| `src/contracts.py` | 公共字段与校验 |
| `src/gui/` | Tkinter、后端适配、导出 |
| `experiments/`、`tests/` | 批处理 / 评价 / 诊断与自动测试 |

算法产物在 `outputs/{run_id}/`，含 `scenes/{group_id}/result.json`、`candidates.jsonl`、`comparisons.jsonl`、`logs/events.jsonl` 和裁剪图，以返回的 `artifacts` 定位。GUI 另存 `gui_report.json`，含外部 ID 映射、界面参数和完整结果；CSV 使用 UTF-8 BOM。

## 常见问题

**缺 cv2 / PIL / numpy，或装依赖后仍不能启动？** 用同一解释器执行 `python -m pip install -r requirements.txt`；通过 `python -c "import sys; print(sys.executable)"` 检查。批处理从根目录执行。

**找不到 prepared 图片？** 先运行 `python prepare_datasets.py`，再 `--dry-run`；单独评价通过不代表图片路径存在。

**为什么 partial / MODEL_UNAVAILABLE？** 默认 NIMA 关闭；也可能 VLM 未配置或失败。查看 errors 的模块、维度和日志。仍有合法预测时可导出，但不能声称完整模型已成功。rank 还会为降级评分添加 INFERENCE_FAILED，需结合上下文判断。

**VLM 开启却没有改排名？** 可能未满足分差条件、调用失败、tie、置信度≤0.7，或偏好本就与原顺序一致。查看 comparisons、成功数及 vlm_applied。

**NIMA 加载失败？** 检查可选依赖、torch / torchvision 组合和权重下载，可关闭美学先跑基础流程。本次本机没有 torchvision / pyiqa，未验证真实 NIMA 推理。

**图片导入失败或数量不足？** 每组至少两张可解码 JPEG / PNG，不超过像素上限。读取时校正 EXIF，透明图按白底处理。不要将 A01～A20 的父目录当一个场景导入。

**run_id / tag 已存在？** 使用新标识。程序阻止覆盖旧结果；变更模式、参数或图片后应重新运行。

**可以用示例结果算准确率吗？** 模拟后端、单图理解、历史单候选评分不是完整组选片评估；A 调参后仅属开发集表现；B 无真值不算准确率。只有最佳图标签不能直接算完整排序 Kendall's Tau。

**如何测试？** 安装 pytest 后运行，GUI 测试需要桌面 / Tk：

```powershell
python -m pip install pytest
python -m pytest tests -q
```

当前测试尚未全绿；清理后的实测记录、既有失败及基础环境验证见 [清理与保留报告](docs/cleanup.md)。真实数据实验已移出 pytest 收集，旧日志只作为 legacy 保留，不代表当前测试结果。

本次仅冻结离线正式实验方案，尚无完成20组的正式结果。历史输出保留 / 恢复清单与本地备份说明见 [归档说明](archive/cleanup-2026-12-09/README.md)。A/B 原图、GT、YuNet 与原有 raw 场景均保留。

**bat 能代替可执行交付吗？** 不能，它仍依赖 Python 环境。目前未见 exe 或 Docker 镜像归档；期末需打包并在目标环境验证导入、真实评分、导出。
