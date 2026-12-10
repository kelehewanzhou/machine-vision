# 当前 GUI 操作说明

本文件是 GUI 的当前操作入口；历史设计与旧演示说明见 [清理归档](../archive/cleanup-2026-12-09/README.md)。安装、批处理及评价见 [README](../README.md)，字段契约只以 [interfaces.md](interfaces.md) 为准。

在项目根目录运行 `python app.py`，或 `python pipeline.py`；Windows 也可使用 `启动界面.bat`。基础依赖用 `python -m pip install -r requirements.txt`；Tkinter 由 Python 的 Tcl/Tk 安装组件提供。

1. 使用默认的“正式算法（真实评分）”，导入同一场景至少两张 JPEG / PNG。文件夹只扫描当前层，不递归拆组。
2. 默认 VLM 与 NIMA 均关闭，可直接离线运行。选择 best_original（仅原图）或 best_overall（允许裁剪），设置 Top-K、权重后启动。
3. 在排名中选择记录，查看最佳原图身份、候选框、各维得分和理由。缺失维度显示“—”，常见 partial 表示仍有可用结果，应结合 errors 阅读。
4. 导出 JSON / CSV，或保存最佳照片、最佳框图。最佳照片保存选定画面像素；框图保留完整原图并叠框。修改图片或参数后需重新运行。

“演示数据（模拟评分）”须显式选择，只用于操作演示。真实评分失败不会自动切换模拟后端。进度与取消在工作线程中处理；取消在处理边界生效，无法立即中断正在阻塞的模型调用。

导入保留原文件字节，复制至 `data/raw/{group_id}/`，并保存 manifest。外部 ID 是文件名去扩展名，保留前导零；内部 ID 用于区分同名文件。GUI 哈希场景 ID 不直接用于 TestA 准确率，教师数据应使用清单批处理。

TestA 当前口径包含 GT 原图，准备脚本将其与其它候选统一转为 PNG 并编号。评分流程只接收候选清单；GT 标签只供离线评价，不能用于提示词或打分。不要沿用旧设计中的“排除 GT”说明。

NIMA 需额外安装 `requirements-nima.txt`，再显式开启，确认 aesthetic_score 实际非空。VLM 需设置真实 HTTPS endpoint、非空 API key 和受服务支持的 model_id，再显式开启。单图理解与成对诊断使用 `experiments/diagnose_vlm.py`，默认只预览，添加 `--online` 才发送图片；单图理解尚未自动纳入主排序。

算法输出的 result、候选、比较、日志与裁剪应作为一次运行整体保留。GUI JSON 另有包装及 ID 映射，不能直接交给 evaluate.py；CSV 为 UTF-8 BOM。评价脚本只评价已有预测。当前没有独立 TestB 批处理入口、exe 或 Docker 交付包，bat 仍依赖 Python 环境。