# 候选取景框生成与裁剪模块

当前入口已迁至 experiments/dataset_crop_benchmark.py，按 manifest 使用全局中性 ID，TestA 包含 GT 共119张；B 需先执行 prepare_datasets.py --include-testB。脚本是裁剪诊断，不输出完整选片准确率，临时裁剪在退出后清理。下文99张 A、历史耗时与“全部通过”等数字均为旧口径记录，不能当作当前119张结果或当前测试状态；当前实测见 [清理报告](cleanup.md)。字段契约以 [interfaces.md](interfaces.md) 为准。

## 1. 模块简介

本模块由成员3负责，主要实现智能选片系统中的候选取景区域生成、主体定位、裁剪约束过滤、候选框去重及裁剪图像保存，为后续图像评分与最优照片选择提供候选数据。

核心文件：`src/crop.py`

接口版本：v1.0

支持两种运行模式：

| 模式 | 功能 |
|---|---|
| best_original | 执行主体定位和显著性检测，仅返回原图及相关指标 |
| best_overall | 执行主体定位、候选框生成、约束过滤、去重和裁剪，返回原图及有效裁剪图 |

原图模式不生成额外裁剪文件，但提供构图评分所需的主体信息。

## 2. 算法流程

模块整体处理流程如下：

1. 校验输入参数及运行配置。
2. 读取图像，进行EXIF方向校正、RGB转换及透明通道处理。
3. 使用谱残差算法计算显著性图。
4. 使用YuNet模型检测人脸，确定主体保护区域。
5. 根据运行模式返回原图或生成多尺度、多比例候选取景框。
6. 根据主体覆盖率及显著性保留率进行约束过滤。
7. 通过IoU进行候选框去重。
8. 保存有效裁剪图并返回统一结构化结果。

### 2.1 多尺度候选取景框生成

默认采用三种长宽比、三种线性尺度和九种空间位置。

| 参数 | 默认值 |
|---|---|
| 长宽比 | 1:1、4:5、16:9 |
| 线性尺度 | 0.8、0.9、1.0 |
| 横向位置 | 0、0.5、1 |
| 纵向位置 | 0、0.5、1 |

以原图作为第0号候选，每张图像默认提出82个初始候选，包括1张原图及81个参数组合产生的候选框。

候选框按照长宽比、尺度、横向位置、纵向位置的顺序生成，保持编号稳定。

### 2.2 人脸检测与主体保护

采用YuNet人脸检测模型，默认置信度阈值为0.8。

为平衡检测效率与定位精度，检测时将图像最长边限制在1280像素以内，检测结果映射回原图坐标。

检测到多张人脸时，对人脸区域取并集外接矩形，并进行适当扩展：

- 左右各扩展35%。
- 上方扩展50%。
- 下方扩展20%。

扩展后的保护框限制在原图边界内。

### 2.3 谱残差显著性检测

采用Hou和Zhang提出的谱残差显著性检测方法，通过图像频域信息提取视觉显著区域。

主要步骤包括灰度转换、缩放、快速傅里叶变换、对数幅度谱计算、谱残差提取、逆变换、高斯平滑及归一化。

显著性主体定位采用以下方法：

- 提取显著性值位于前20%的区域。
- 通过形态学闭运算连接邻近显著区域。
- 提取最大连通域的外接矩形作为显著性主体框。

采用人脸优先、显著性补充的主体定位策略。检测到有效人脸时使用人脸保护框，否则使用显著性主体框。

### 2.4 裁剪约束

主体覆盖率定义为候选框与主体保护框的交集面积占主体保护框面积的比例。

显著性保留率定义为候选框内显著性值之和占原图显著性值之和的比例。

默认约束：

- 主体覆盖率不低于0.90。
- 显著性保留率不低于0.70。

通过积分图加速显著性区域求和。未获得有效指标时使用null表示，不以0或1替代真实缺失值。

### 2.5 候选框去重

采用交并比IoU衡量候选框之间的重叠程度，默认阈值为0.85。

首先删除完全重复的候选框，再按照固定顺序进行贪心IoU去重，降低冗余候选数量。

原图始终保留，不参与过滤淘汰。

## 3. 模块接口

公共函数：

```python
generate_candidates(
    image_path: str,
    image_id: str,
    config: dict,
    *,
    group_id: str
) -> dict
```

输入参数：

| 参数 | 含义 |
|---|---|
| image_path | 项目根目录相对图像路径 |
| image_id | 图像唯一标识 |
| config | 完整运行配置 |
| group_id | 场景分组标识 |

统一返回结构包含schema_version、status、reason、errors及data。

status取值包括ok、partial和error。

### 3.1 Candidate字段

| 字段 | 含义 |
|---|---|
| group_id | 场景分组标识 |
| image_id | 原始图像标识 |
| image_path | 原始图像路径 |
| crop_id | 候选编号，原图固定为0 |
| box | 原图坐标系下的候选框 |
| image_width | 原图宽度 |
| image_height | 原图高度 |
| crop_path | 实际供评分读取的图像路径 |
| is_original | 是否为原图 |
| subject_coverage | 主体覆盖率 |
| saliency_retention | 显著性保留率 |
| metadata | 可选辅助信息 |

metadata包含scale、aspect、position、subject_box及subject_method等辅助信息。

subject_method主要包括face、saliency和none。

候选框采用左闭右开的XYXY坐标格式，即[x1, y1, x2, y2]。

原图的crop_path与image_path一致，不重复保存原图。

### 3.2 统计信息

| 字段 | 含义 |
|---|---|
| proposed | 初始候选数量 |
| filtered | 被约束过滤的候选数量 |
| deduplicated | 被去重删除的候选数量 |
| write_failed | 裁剪文件写入失败数量 |
| returned | 最终返回候选数量 |

统计满足：

proposed = filtered + deduplicated + write_failed + returned

best_original模式下，五项统计依次为1、0、0、0、1。

## 4. 配置说明

模块兼容项目公共配置文件`configs/default.json`。

裁剪模块私有参数统一放入crop.backend_options。

建议显式配置如下：

```json
{
  "crop": {
    "aspect_ratios": [[1, 1], [4, 5], [16, 9]],
    "scales": [0.8, 0.9, 1.0],
    "positions": [0.0, 0.5, 1.0],
    "iou_threshold": 0.85,
    "backend_options": {
      "subject_coverage_min": 0.90,
      "saliency_retention_min": 0.70,
      "face_model_path": "models/face_detection_yunet_2023mar.onnx",
      "face_score_threshold": 0.80,
      "face_max_side": 1280
    }
  }
}
```

backend_options为空字典时，使用模块内部默认参数。

模块对未知配置键、非法数据类型及超出允许范围的参数进行严格校验，不静默接受非法配置。

runtime.run_id由调用方提供。

## 5. 原图模式及评分模块对接

最终版本调整了best_original模式的处理逻辑，使其执行与裁剪模式一致的主体定位和显著性计算。

对于检测正常的原图：

- subject_coverage通常为1.0。
- saliency_retention通常为1.0。
- metadata.subject_box记录有效主体框。
- metadata.subject_method记录主体定位方式。

上述调整不增加Candidate字段，不改变接口版本，也不生成额外裁剪图。

主体覆盖率与显著性保留率主要衡量裁剪过程中的重要信息保留程度，不能单独代表构图美感。评分模块进一步结合主体中心偏移信息计算构图得分。

三个样本的构图函数接口验证结果如下：

| 图片 | 修改前构图分 | 修改后构图分 |
|---|---:|---:|
| A01/03.png | null | 89.81 |
| A01/04.png | null | 79.95 |
| A17/09.png | null | 90.33 |

验证结果表明，现有构图函数可以直接使用修改后的主体信息，无需修改构图评分公式。

本次验证仅针对构图评分函数，不代表完整五维评分或系统端到端联调已经完成。metadata.subject_box作为跨模块评分依据的使用约定仍需由小组统一确认。

## 6. 异常处理与降级策略

模块遵循项目统一Result返回规范。

| 错误码 | 处理场景 |
|---|---|
| INVALID_INPUT | 非法输入参数 |
| INVALID_CONFIG | 非法配置 |
| IMAGE_NOT_FOUND | 图像不存在 |
| IMAGE_DECODE_FAILED | 图像解码失败 |
| UNSUPPORTED_FORMAT | 不支持的图像格式 |
| INVALID_IMAGE_SIZE | 图像尺寸非法或超过限制 |
| MODEL_UNAVAILABLE | 人脸模型不可用 |
| INFERENCE_FAILED | 主体定位或显著性计算失败 |
| CROP_WRITE_FAILED | 裁剪图写入失败 |

主要降级策略：

1. 人脸模型不可用时，尝试采用显著性主体定位。
2. 显著性计算失败但存在有效人脸时，保留人脸保护约束，显著性保留率记为null。
3. 无法定位有效主体时，仅保留原图，记录异常并返回partial。
4. 部分裁剪图写入失败时，保留成功候选并记录对应错误。
5. 原图无法读取时，返回error。

两种运行模式对显著性缺失采用一致的异常记录机制。partial状态下保留有效业务结果，同时返回非空错误列表。

## 7. 性能优化

通过cProfile分析发现，高分辨率图像的主要处理开销集中于PNG编码与文件写入。

因此，将PNG压缩等级由默认的6调整为1，减少编码耗时，同时保持无损图像像素内容不变。

采用临时文件与原子替换机制保存裁剪结果，避免写入失败时遗留不完整文件。

在早期自建20张高分辨率测试图片上的对照结果如下：

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| 总处理耗时 | 329.467秒 | 152.248秒 |
| 平均单张耗时 | 16.473秒 | 7.612秒 |
| 最终候选数量 | 161 | 161 |

总耗时减少53.79%，处理速度约为优化前的2.16倍。

该结果来自相同20张图片的单轮对照实验，不与后续扩充至93张图片的正式测试集B直接比较。降低PNG压缩等级可能增加文件体积，本实验未进一步统计存储开销。

## 8. 测试与实验结果

### 8.1 自动化测试

测试文件：`tests/test_crop.py`

最终版本共25项自动化测试，全部通过。

覆盖原图模式、正常裁剪、配置兼容性、非法配置、人脸模型缺失、显著性异常、纯色图、图像格式、EXIF方向、极端尺寸、裁剪写入失败、稳定编号、像素一致性及统计守恒等场景。

最终单元测试记录：

```text
Ran 25 tests in 3.280s

OK
```

### 8.2 正式测试集批量实验

测试文件：`experiments/dataset_crop_benchmark.py`

测试集A包含99张候选图片，测试集B为四位成员共同整合的93张图片。

| 实验指标 | 测试集A | 测试集B | 合计 |
|---|---:|---:|---:|
| 图片数量 | 99 | 93 | 192 |
| 原图模式正常返回 | 99 | 93 | 192 |
| 主体信息完整数量 | 99 | 93 | 192 |
| 人脸主体定位 | 11 | 24 | 35 |
| 显著性主体定位 | 88 | 69 | 157 |
| 初始候选数量 | 8118 | 7626 | 15744 |
| 约束过滤数量 | 5246 | 5009 | 10255 |
| IoU去重数量 | 2147 | 1988 | 4135 |
| 写入失败数量 | 0 | 0 | 0 |
| 最终返回数量 | 725 | 629 | 1354 |
| 统计守恒异常 | 0 | 0 | 0 |
| 文件存在性异常 | 0 | 0 | 0 |

192张图片在双模式批量实验中均正常返回，原图模式主体信息完整率达到100%。

测试集A候选减少率为91.07%，测试集B候选减少率为91.75%。

原图模式改造后的批量实验耗时：

| 运行模式 | 测试集A | 测试集B |
|---|---:|---:|
| best_original | 3.492秒 | 47.956秒 |
| best_overall | 9.509秒 | 208.856秒 |

上述耗时为本轮历史批量实验记录，不是多次重复实验的平均值。

最终异常处理修复后，使用真实公共配置对测试集A重新进行回归验证，99张图片正常返回，主体信息完整率仍为100%，各项候选数量统计保持一致。

测试集B的上述结果来自最终异常处理修复前的正常样本批量实验。

### 8.3 主体保护策略对照实验

通过26张图片的可视化检查，发现现有算法存在人体保护范围不足、显著性定位偏差及部分主体截断等问题。

针对11张成功检测到人脸的样本，开展两种独立的主体保护改进实验。

实验一：基于人脸尺寸的固定比例保护框扩展。

实验二：基于人脸位置与局部显著性连通域的联合保护。

| 方案 | 样本数量 | 最终候选数量 | 较原方案减少率 |
|---|---:|---:|---:|
| 原始方案 | 11 | 115 | — |
| 固定比例扩展 | 11 | 88 | 23.48% |
| 人脸与显著性联合保护 | 11 | 82 | 28.70% |

实验发现，两种改进方法均能减少候选数量，但仍存在人物肢体截断、保护范围偏差及合理候选被删除等问题。

由于没有充分证据证明新方案能够稳定改善裁剪质量，最终保留原始的人脸优先、显著性补充策略。

两种改进方案仅用于独立对照实验，未合并至正式模块。

候选减少率不等于裁剪质量提升率，本实验未进行完整的人工质量标注。

## 9. 使用方法

在项目根目录执行。

安装模块所需主要依赖：NumPy、OpenCV、Pillow，并确认YuNet模型位于配置指定路径。

Python调用示例：

```python
import json
from pathlib import Path
from src.crop import generate_candidates

cfg = json.loads(
    Path("configs/default.json").read_text(
        encoding="utf-8"
    )
)

cfg["mode"] = "best_overall"
cfg["runtime"]["run_id"] = "crop_demo"

result = generate_candidates(
    "data/testA/A01/03.png",
    "A01_03",
    cfg,
    group_id="A01"
)
```

运行自动化测试：

```powershell
python -m unittest discover -s tests -p test_crop.py -v
```

运行测试集A：

```powershell
python experiments/dataset_crop_benchmark.py A
```

运行测试集B：

```powershell
python experiments/dataset_crop_benchmark.py B
```

批量测试读取公共配置文件，并按测试模式设置mode和run_id。

部分单元测试依赖本地回归测试图片：

- data/test/test.jpg
- data/test/test_coffee.jpg
- data/test/test_rocket.jpg

上述图片未随正式代码一同提交时，需要单独准备相同测试素材才能完整复现全部单元测试。

正式裁剪模块本身不依赖这些回归测试图片。

批量诊断读取 manifest 中的数据集内唯一 image_id，不再仅筛选数字文件或排除 GT；不同场景保留各自 group_id。

## 10. 文件及产物说明

正式交付相关文件：

- src/crop.py：核心裁剪模块。
- tests/test_crop.py：自动化测试。
- experiments/dataset_crop_benchmark.py：批量测试。
- docs/crop.md：模块技术说明。
- models/face_detection_yunet_2023mar.onnx：人脸检测模型。

裁剪产物按照以下结构保存：

```text
outputs/{run_id}/crops/{group_id}/{image_id}/{crop_id}.png
```

实验性可视化脚本、优化实验脚本、实验CSV、测试产物及未获授权的个人照片不纳入正式模块提交。

## 11. 局限性及未来改进

1. YuNet可能对小尺寸人脸、侧脸及遮挡人脸产生漏检。
2. 人脸保护框主要保护头部区域，无法保证完整人体均被保留。
3. 谱残差显著性检测可能受到强光源、复杂纹理及高对比度背景干扰。
4. 固定比例和尺度采样无法穷尽所有潜在优质取景方式。
5. 主体覆盖率和显著性保留率主要衡量信息保留程度，不能独立代表摄影美学质量。

未来可结合人体检测、语义分割或更准确的主体定位模型，进一步改善人物及复杂场景的裁剪效果。

当前版本以接口稳定性、可复现性和运行效率为主要目标，在已有实验结果基础上保留原有主体保护算法。

## 12. 参考资料

[1] Hou X, Zhang L. Saliency Detection: A Spectral Residual Approach. IEEE Conference on Computer Vision and Pattern Recognition, 2007.

[2] Wu W, Peng H, Yu S. YuNet: A Tiny Millisecond-level Face Detector. Machine Intelligence Research, 2023.

[3] OpenCV Zoo: YuNet Face Detection Model. https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

模型版本、来源、文件哈希及许可证信息另见模型登记说明。
