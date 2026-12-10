# 数据组织与 ID 约定

原图只读，保留原始分辨率和字节。以项目根目录解析相对路径，使用 / 分隔。

| 路径 | 用途 |
|---|---|
| testA/A01～A20 | A 集原图，含各组 GT，共119张 |
| testA/prepared/ | 可再生、统一 PNG 的中性编号输入 |
| testA/manifest.json | 当前选片输入清单 |
| annotations/testA_gt_labels.json | ground_truth_candidate 标签，仅离线评价 |
| testB/B01～B20 | B 集原图，共93张，无公开真值 |
| raw/scene_*/ | GUI 导入副本及 manifest，历史结果仍引用 |
| annotations/ 下的核查表 | 原始文件与中性 ID 的复算依据 |

在项目根目录运行：

```powershell
python prepare_datasets.py
python experiments/run_testA_batch.py --dry-run
python experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_gt_labels.json
```

准备脚本按 photo-eval-neutral-v1 种子规则确定性打乱每组输入，校正 EXIF、转 RGB / 白底透明通道并统一写 imgNNN.png；中性 image_id 在数据集内唯一。每组 GT 也纳入候选，best_image_ids 指向其唯一中性 ID。它是当前 GT 候选口径，旧普通 PNG 人工投票标签已归档，不再用于现行入口。不要由 Top-1 标签推造完整排序。

prepared 不提交 Git，缺失时必须先执行上述脚本；脚本、现行 manifest、标签及核查表保留，不能只分发悬空清单。生成物的格式版本和随机规则由 prepare_datasets.py 源码固定，实验同时记录源码版本与清单 SHA256。清单/标签关系校验不替代候选文件存在性检查。

需要 B 的中性输入与清单时运行 `python prepare_datasets.py --include-testB`，该命令同时重建 A。当前 A 批处理与 evaluator 专用于 A；B 只预测并核对提交 ID，不能报告准确率。

评分、模型提示词只读取图像清单，不读取标签或包含 GT 身份的核查表。GUI manifest 保留原文件外部 ID 与内部 ID 映射，提交前还需按教师要求还原外部 ID。

raw/scene_* 中存在与 A/B 相同的副本，但历史演示和归档结果依赖其路径，因此本次全部保留，包括原有未跟踪场景。A/B、GT、YuNet 均不因占空间而删除。运行输出在 outputs/，实验汇总在 experiments/results/；历史资料见 [清理记录](../docs/cleanup.md)。