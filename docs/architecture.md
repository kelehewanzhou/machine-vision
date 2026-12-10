# 系统架构与模块边界

Tkinter GUI 与 TestA 批处理共享 src.pipeline.select_scene。字段、错误码和排序规则以 [interfaces.md](interfaces.md) 为唯一规范；操作见 [gui.md](gui.md)。

```text
app.py / 根 pipeline.py → src.gui → select_scene
experiments/run_testA_batch.py ────→ select_scene
                                      |
                    crop → score → rank（数值粗排）
                                      |
                    冻结 Top-K 相邻计划 → 可选 VLM
                                      |
                         rank（最终排序）→ 保存
experiments/evaluate.py → 读取已有预测与离线标签 → 指标
```

evaluate 不运行选片 pipeline，不提供预测时只检查清单与标签关系。prepare_datasets.py 生成可再生 PNG 输入、清单及 GT 映射；原始 A/B 图像不改动。

crop 负责 EXIF 方向、候选坐标、YuNet 人脸 / 谱残差显著性定位、约束去重与裁剪保存。score 负责清晰度、曝光、色彩、可选 NIMA 美学及构图，缺失维度用 null 并重分配有效权重。rank_scene 是不读图、不调用模型、不保存的纯排序接口；rank_scene_with_vlm 是带 VLM 调用的独立辅助接口，不改变纯函数边界。pipeline 负责配置合并、异常隔离、进度、取消边界及结果持久化。contracts 集中公共校验。

best_original 只选原图；best_overall 每张照片确定一个代表画面后再比较，每图只占一个名次。首次粗排冻结相邻比较计划，复核不重复评分。默认 VLM、NIMA 关闭；YuNet 权重保留。公共配置的 score_norm_v1 / score_profile_v1 与 score 模块内部 v2 默认存在既有差异，本次清理不改评分算法或偷偷切换版本，实验必须记录实际合并配置。

单图、单维或 VLM 失败尽量保留有效结果并返回 partial；没有有效结果或持久化失败时返回 error。缺失模型不伪造分数。日志、候选、比较、裁剪、最终结果及 GUI ID 映射共同构成可复核运行；保留与归档政策见 [cleanup.md](cleanup.md)。