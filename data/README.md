# 数据组织与 ID 约定

数据按同一场景预先分组，不在本阶段实现自动聚类。原图保留原始分辨率及文件内容，不在采集时二次压缩；EXIF方向校正发生在读取阶段。模块路径以项目根目录为基准，统一 `/`。

```text
data/
├── raw/scene_001/scene_001_A.jpg
├── annotations/                 # 人工标注，仅供评估
├── test_A/                      # 测试A图像及manifest.json
└── test_B/                      # 测试B图像及manifest.json
```

上述图片仅示意，当前未复制或创建数据。工作区已有 `../testA/`，后续导入时先核对其 README、组号和真实选片 ID，不直接重命名或混入 B 集。

每个数据集使用 `manifest.json`，最小结构如下：

```json
{
  "schema_version": "1.0",
  "dataset_id": "development",
  "groups": [
    {
      "group_id": "scene_001",
      "images": [
        {"group_id": "scene_001", "image_id": "scene_001_A", "image_path": "data/raw/scene_001/scene_001_A.jpg"},
        {"group_id": "scene_001", "image_id": "scene_001_B", "image_path": "data/raw/scene_001/scene_001_B.jpg"}
      ]
    }
  ]
}
```

内部 group_id/image_id 使用字母、数字、下划线和连字符；image_id 在数据集内唯一，不能将绝对路径当作 ID。若教师使用其他 ID，另存 `id_mapping.json`：含 dataset_id 以及 records 数组，每项记录 internal_group_id、internal_image_id、external_group_id、external_image_id（四项均为字符串）。保持映射一一对应，最终提交按照该映射输出 external_image_id，文件列名和排序以实际教师格式为准。

人工标注放 `annotations/{dataset_id}_labels.json`，包含 schema_version、dataset_id、groups；每组含 group_id、best_image_ids（列表）、disputed（布尔）、annotator_votes（保留各标注者ID及所选原图ID）。没有明确多数意见的组标 disputed=true，不强造唯一真值。完整排序或成对标签单独扩展记录，不能由 Top-1 标签推造完整排序。

选片流程只读取图像清单，不接收人工标注。A 集真值用于评估；B 集无真值时仅导出预测，不报告准确率。调权/校准与最终评估需分离并记录划分。原图模式与裁剪模式分开统计，失败/跳过组单列数量，不隐去失败样本。

运行输出写到 `outputs/`，实验汇总写到 `experiments/results/`。每次实验登记清单版本、配置、随机种子、模型/权重版本和运行环境，禁止用文档示例数值充当真实实验结果。
