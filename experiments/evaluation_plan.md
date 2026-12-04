# TestA / TestB 期末实验方案（GT 候选版）

## 真值定义

**TestA 每个场景的 `GT.jpg` 与其它 PNG 照片一起作为候选图。** 组内 GT 被指定为该组唯一的官方最佳图像，因此用它评价 Top-1 选片命中率。A01～A20 共20组；以前不包含GT的18组评估口径已作废。

`prepare_datasets.py` 将 TestA 每张候选复制到 `data/testA/prepared/<组名>/imgNNN.<原扩展名>`，并为它们统一分配中性ID；选片读取 `data/testA/manifest.json`，绝对不能读取 `data/annotations/testA_gt_labels.json`。原始目录 `data/testA/A01/` 等不改动。GT源文件的图片格式仍可能与其他图片不同，这不是明示标签，但分析时要关注潜在格式偏差。

不再使用三个人仅在普通PNG照片之间投票的任何旧标签或一致性统计，正式评价不要求三人重新标注。B集无真值，只进行预测和输出检查，不计算B集准确率。

## 正式实验口径

- **主指标：GT Top-1 命中率** = 系统选中的原图ID与GT候选ID相同的组数 / 20；预测缺失、无效也计入分母。
- **辅助：有效预测覆盖率**、仅有效预测的命中率、可获取的运行时间。
- `best_original`、`best_overall` 模式分别报告；对于后者GT命中率只判定选中的**原图ID**，不以裁剪框代替照片身份。裁剪框优劣必须另定指标，不能由GT身份判定。
- 计划实验：五维评分（不含VLM）、加入真实VLM、不同权重方案、原图与裁剪两模式。所有运行必须基于**同一版候选清单**，并记录配置与模型版本。
- 重要：若对TestA的GT进行反复调权，再在同一批TestA上报告最终准确率，只能算开发集表现；要留出未参与调权的组作为验证集，或明确报告为探索性实验。不要用GT标签参与打分或给VLM拼提示词。

## 操作

运行项目根目录：

```powershell
py -3.11 prepare_datasets.py
py -3.11 experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_gt_labels.json
```

上面第二条**只校验数据，不计算准确率**。真实系统输出后，运行：

```powershell
py -3.11 experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_gt_labels.json --predictions outputs/实际run_id/scenes --mode best_original
```

输出目录默认 `experiments/results/`，产生GT评估摘要和逐组记录。此处没有模型预测时不生成实验结果。

## GitHub 合作

删除或弃用旧的 `data/annotations/testA_labels.json`、`testA_human_png_only_labels.json` 和 `testA_vote_audit.csv`（如果之前上传过）；**不要删除GT照片、普通PNG或TestB数据**。更新旧版 `data/README.md`，说明GT确实属于候选集。由于GT答案随公开仓库可见，实验应把GT标签文件严格限制在离线评分流程使用；如需要避免人为调参泄露，考虑私下保存/延后公开答案文件。
