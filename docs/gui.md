# GUI 使用与后续模块连接

本阶段完成 Tkinter 界面和模块接缝。裁剪、五维评分、VLM、正式排序及 pipeline 仍由成员后续开发。GUI 默认使用明确标注的模拟数据，不能用模拟结果证明选片质量或计算实验准确率。

## 安装与启动

在 `Intelligent_Photo_Selection/` 中运行：

```powershell
python -m pip install -r requirements-gui.txt
python app.py
```

Windows 也可双击 `启动界面.bat`。入口使用文件所在位置定位配置及数据，可从其他工作目录调用。已验证环境：Windows、Python 3.13.9、Tk 8.6、Pillow 12.0.0；代码使用 Python 3.10+ 语法。Tkinter 随官方 Windows Python 安装，无需安装 .NET。若缺少 Tkinter，请使用包含 Tcl/Tk 的 Python 安装。

## 教师演示流程

1. 点击“选择文件夹”或“批量导入图片”，导入**同一场景至少两张** JPEG / PNG 照片。文件夹仅扫描当前层，不递归；不自动判断场景。对于测试集，请不要将 `GT.jpg` 等标准答案混入待选片组。
2. 确认后端为“演示数据（模拟评分）”。选择 `best_original` 或 `best_overall`，设置 Top-K、五维权重、VLM 开关。权重必须为非负有限数且总和为 1；Top-K 至少为 2。
3. 点击“启动选片”。进度条显示当前阶段；日志保留导入失败和算法错误，损坏图片会跳过。运行期间锁定参数，避免结果与参数错配。
4. 在“照片评分与排名”查看每张原图代表候选的五维评分和综合分，首选为绿色，Top-K 为浅蓝色；“全部候选评分”展示每个裁剪，非代表候选排名显示 `—`。点击任意行联动预览和候选框。缺失维度显示 `—`，不伪装成 0 分。
5. 上方最佳照片区域固定展示首选、**外部原图 ID（原文件名去扩展名）**、内部 ID 和选择理由。查看其他行不会改变最佳照片。导入时保留如 `01` 的前导零；不同目录中的同名照片有不同内部 ID，可通过文件清单区分。
6. 导出 JSON、CSV 或保存最佳照片框图 PNG。JSON 保留完整算法结果、外部 ID 映射、界面参数快照及 `is_demo`；CSV 每候选一行，包含五维分数、综合分、排名、裁剪框、首选标记及理由。CSV 使用 UTF-8 BOM，便于 Excel 打开；JSON 保留数字类型和 null。模拟框图含 `DEMO` 字样。
7. 修改参数、导入/移除照片会清除旧结果并禁用导出，需重新运行。“清空本组”创建新场景，不删除原图或历史产物。

演示后端只由稳定身份派生虚构分数；`best_overall` 额外生成中央裁剪示例，不分析主体或显著性。Top-K 在演示中用于表格突出显示，不实际调用模型精排；打开 VLM 会明确返回 `partial / MODEL_UNAVAILABLE`，不会伪造模型意见。

## 文件和运行稳定性

- 导入后台线程验证格式、解码、方向和像素上限，将文件**原样复制**到 `data/raw/{group_id}/`；不改变源文件、不重新编码。预览应用 EXIF 方向，透明 PNG 与白底合成。默认最大 4000 万像素，来自 `configs/default.json`。
- `data/raw/{group_id}/manifest.json` 保存导入 ID 映射；每次运行前重新保存当前清单。移除仅改变当前待处理集合，历史副本保留。
- 每次运行有独立目录 `outputs/{run_id}/`。演示产物包含 `scenes/{group_id}/result.json`、候选 JSONL、比较 JSONL、日志和可用裁剪；`gui_report.json` 是额外的界面报告包装，**不替换公共算法信封**。
- `gui_report.json` 顶层为 `gui_report_version`、`is_demo`、`notice`、`parameters`、`image_manifest`、`result`。其中 `result` 原样保存 v1.0 算法信封。界面报告不保存源文件绝对路径或完整模型私有配置；运行异常堆栈写入 `outputs/gui_logs/`。
- 导入和选片在后台线程执行，Tk 对象仅在主线程创建和更新；JSON / CSV 原子写入，失败时不会提示导出成功。导入和演示支持协作取消，取消后已经复制的原图和已生成的中间文件保留。
- 当前正式接口没有进度回调和取消参数，正式模式使用不定进度条并等待返回；不会显示虚构百分比。任务期间关闭窗口会等待当前任务结束，避免中断写文件。未来若需要强制停止长期推理，应由组长定义新的回调/取消契约。

## 组长接入步骤

GUI 只经 `src/gui/backends.py` 的 `PipelineBackend` 调用一个正式入口：

```python
# 后续由成员实现 src/pipeline.py
def select_scene(group_id: str, images: list[dict], config: dict, *, run_id: str) -> dict:
    ...  # 返回 docs/interfaces.md 中的 Result[PipelineOutput]
```

1. 各成员按 [接口规范](interfaces.md) 实现模块和 `src/contracts.py`；组长在 `src/pipeline.py` 完成串联。不要把期中旧版 rank.py 直接导入界面。
2. 完成评分校准、profile、模型依赖及必要配置，在 `configs/default.json` 填入真实配置，替换 `pending`。开启 VLM 前配置真实 `vlm.model_id` 和后端参数，密钥使用环境变量。界面目前只覆盖 mode、权重、Top-K、VLM 开关和 runtime.run_id，其他配置沿用该文件。
3. 在界面选择“正式算法（待接入）”。适配器动态导入 `src.pipeline.select_scene`，传入 v1.0 原图记录列表和独立配置副本；不会将 GUI 的文件映射扩展字段混入 ImageRecord，也不会修改正式函数签名。
4. 返回 `ok` / `partial` 时，GUI 使用 `data.scene.candidates` 展示五维分数，通过完整三元主键连接 `ranking`，通过 `selected_*` 展示最佳结果；`errors` 逐项显示在日志。返回 `error` 时显示错误且不保留上一轮评分。模块缺失、依赖缺失或异常时明确报错，**不会自动切换演示后端**。
5. GUI 仅执行必要的展示形状、路径和身份检查；公共校验唯一来源仍为未来的 `src/contracts.py`，正式后端需自行完整校验配置及返回结构。

建议逐项验收：原图模式 crop_id 固定 0；整体模式每原图一条代表排名；维度缺失及 VLM 不可用显示 partial；输出 ID 对应输入；两轮运行互不覆盖；导出失败不显示成功；长时间调用不阻塞窗口拖动。

## 自动检查

```powershell
python -m pip install pytest
python -m pytest -q tests/test_gui.py
```

测试使用临时照片和临时项目目录，不依赖真实模型。覆盖两种模式、六类核心文件行为、坏图/重名/重复、方向/透明背景、非法返回、适配器调用、GUI 实际异步链路、三种导出、参数失效及最小窗口下按钮可见性。Tk 测试需要可用的桌面显示环境。这些是 GUI 骨架测试，不是正式算法质量测试。
