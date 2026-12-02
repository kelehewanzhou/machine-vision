## 数据与标签

- 数据文件：`data/testA/manifest.json`（由 `prepare_datasets.py` 生成），候选只包括 PNG/JPEG 原图，不包括 `GT.jpg`。
- 人工参考答案：`data/annotations/testA_labels.json`。每组 `annotator_votes` 保留3名独立标注者的选择；`best_image_ids` 为至少2人一致时的多数票。
- 共20组；A03、A18各只有1张候选图，保留作单图边界案例，但不参与多图选片 Top-1；剩余18组都有有效多数票：12组3/3一致，6组2/3一致，没有三人各选不同图片的组。
- **特别注意：`GT.jpg` 是单独参考图像，不是候选图，也不是三人的投票数据。** 

## 评估的实验组

1. **传统质量评分基线**：成员2仅使用清晰度/曝光/色彩等标准分排序。
2. **美学评分基线**：成员2使用 NIMA 等模型的真实输出；模型不可用不得填造分数。
3. **系统评分排序（无 VLM）**：由 `rank.py` 对有效五维评分进行排序。
4. **系统评分 + VLM（有 VLM）**：组长的 `pipeline.py` 依据冻结 Top-K 计划调用成员4的 `compare_images`，由排序模块决定是否采纳偏好。当前 `vlm_eval.py` 尚未接入真实后端，不能把单元测试的 mock 结果用于统计。
5. **裁剪模式对比**：`best_original` 与 `best_overall` 单独报告，不能混合计算。`best_overall` 的 Top-1 仍针对选中的**原图 ID**，最佳裁剪框的质量另作评价。

对比实验必须使用同一套候选清单和固定的评估标签；调参/校准不能在这18组评估标签上反复试到最优后仍声称是独立测试。建议组长先约定开发集和最终测试集。

## 指标与分母

- **Top-1（全体有效标注场景）** = 预测正确组数 / 18。缺失预测、非法 ID、故障均不得从分母中悄悄剔除。
- **Top-1（仅成功输出）** = 正确组数 / 成功输出且 ID 有效的场景数，同时报告有效预测覆盖率；不应只报这一项。
- **运行时间**：仅当真实运行记录了耗时才计算平均，缺失时显示空值。
- **成对偏好一致率**：需要独立、明确的 A/B 成对人工标签；**仅有每组最佳图标签，不能推断所有照片两两之间的完整偏好**。
- **VLM 改进作用**：用相同的测试集，对比分别关闭、开启 VLM 的最终 Top-1 和失败覆盖率；单图组仅作异常处理测试。

## 执行指令（Windows PowerShell，项目根目录）

首先只核查标签：

```powershell
py -3.11 experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_labels.json
```

当组长的正式 pipeline 有真实输出后，将 `<实际run_id>` 替换为输出目录：

```powershell
py -3.11 experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_labels.json --predictions outputs/<实际run_id>/scenes --mode best_original
```

如果有一份独立 CSV 预测文件，要求列 `group_id,selected_image_id`，可选 `mode,status,elapsed_seconds`；用 `--predictions 真实路径.csv` 代替目录即可。

输出到 `experiments/results/`，包含统计摘要 JSON 和逐组对照 CSV。它们只能在**真实**预测输入存在时生成。B 集没有人工真值，不能据此计算准确率，只能导出预测记录。

## GitHub 协作注意

`testA_labels.json` 仅在 `experiments/evaluate.py` 的离线评估阶段读取，不可传入 `src/pipeline.py` 的模型选片决策函数，否则产生答案泄露。归一化、权重和选片模式与 run_id 一起保存，保证后续报告可复现。模型 API 未接入的 mock 测试只能证明接口行为，不能证明选片性能。
