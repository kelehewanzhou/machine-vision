# TestA / TestB 实验口径

TestA A01～A20 每组 GT.jpg 与其它照片一起作为候选，GT 的中性 ID 为唯一真值，共20组119张。prepare_datasets.py 统一输出 PNG，应用 EXIF、RGB / 白底透明处理和 photo-eval-neutral-v1 确定性打乱。原图不改动。候选清单为 data/testA/manifest.json，标签 data/annotations/testA_gt_labels.json 只用于离线评价。

本次冻结可复算离线基线方案：分别运行 best_original、best_overall，VLM=off、NIMA=off，使用同一清单和 configs/default.json。NIMA 关闭时美学为 null，不能将其称为完整五维模型实验。尚无完成全部20组的正式运行，历史 GUI / 单图记录不充当正式结果；清单见 [结果保留记录](../archive/cleanup-2026-12-09/output-retention.json)。

```powershell
python prepare_datasets.py
python experiments/run_testA_batch.py --dry-run
python experiments/evaluate.py --manifest data/testA/manifest.json --labels data/annotations/testA_gt_labels.json
python experiments/run_testA_batch.py --vlm off --nima off --mode best_original --tag baseline_original
python experiments/run_testA_batch.py --vlm off --nima off --mode best_overall --tag baseline_overall
```

tag 必须未使用。每批 outputs/{tag}_{Axx}/ 的候选、日志、裁剪、最终结果与 experiments/results/batch/{tag}/ 的预测及摘要一起保留。记录源码、环境、清单 SHA256、合并配置和模型版本。不提供 predictions 的 evaluate 命令不执行 pipeline、不计算准确率。

主指标 GT Top-1 命中率的分母固定20，缺失/无效预测计失败；同时报告覆盖率与仅有效预测命中率。partial 且 ID 合法时仍可评价。best_overall 按所选原图 ID 判定，不能以此衡量裁剪美感。反复使用 A 标签调参后的数字只算开发集表现，应另留验证组或注明探索性。

真实 NIMA、VLM 与权重对照属于后续单独实验。必须确认模型实际成功、清单与模式相同；在线诊断和批处理需显式开启，批量 VLM 使用 --confirm-vlm-batch。单图理解不是主排序结果。不要将标签/核查表拼入提示词。

B 集20组93张，无公开真值，只核查预测覆盖与外部 ID；--include-testB 同时重建 A/B 生成物，当前没有独立 B 批处理入口。原图、GT、现行清单、标签和模型保留。旧投票标签、旧评分日志归档为 legacy，不能用于现行指标；本地没有 testA_human_png_only_labels.json，不假定其存在。