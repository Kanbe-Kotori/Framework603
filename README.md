# Framework603 毕业代码交接说明

Framework603是面向设备传感器时序信号的故障诊断研究代码库。项目包含从数据读取、信号处理和样本构建，到模型训练、实验评估和结果绘图的代码。研究工作涵盖扩散模型生成故障样本、半监督诊断、开放集识别、多通道时空图诊断，以及故障类别逐步增加时的类增量学习。

## 一、项目模块

### 顶层目录与公共代码

| 模块 | 职责 |
| --- | --- |
| `_0_rawdata/` | 实验数据存放位置，按数据集组织，如 CWRU、PT500、WR2021、WR2023 和 WR603 系列。所有数据集在实验室NAS中亦有备份。 |
| `_1_dataloading/` | 各数据集的 `DataManager`。负责读取数据文件、解析标签和传感器通道，并将各数据集的记录转换为项目统一的传感器数据结构。 |
| `_2_preprocessing/` | 基础预处理，包括归一化、滑窗切分、差分和高斯噪声注入。`GraphUtils.py` 提供邻接矩阵归一化和边索引转换等工具。 |
| `_3_processing/` | 信号变换和数据集构建，包括傅里叶变换、小波变换、FFT 加窗、相关性计算，以及 `dataset/` 下的一维样本、带元数据的样本和小波图像数据集封装。 |
| `_4_model/` | 研究模型、对比模型、共享网络层及各实验的训练、采样或评估脚本。 |
| `_5_sample_analysis/` | 在样本层面比较真实数据与生成数据，包括动态时间规整（DTW）、最大均值差异（MMD）和图像相似度指标。 |
| `_6_network_analysis/` | 在模型层面评估分类准确率、生成样本与真实样本之间的交叉训练和测试表现，以及特征的 t-SNE 分布和分类决策边界。 |
| `_7_visualization/` | 绘制波形、混淆矩阵、ROC 曲线、柱状图和雷达图等。`LLMFDSystem/` 包含故障诊断演示界面。 |
| `_tools/` | 独立辅助脚本。`Bar.py` 用于绘制大语言模型故障诊断领域的论文数量统计图。 |
| `GenericDataStructures.py` | 定义 `RawSensorData`、`WindowedSensorData` 和 `DiffedSensorData`，供数据加载、滑窗和差分处理传递原始记录及样本。 |

### `_4_model/` 的子模块

| 子模块 | 职责 |
| --- | --- |
| `classifier/` | 通用时序分类器，其中 `multichannel/` 存放多通道信号分类模型。 |
| `layer/` | 可复用的卷积、嵌入、注意力和 Transformer 等网络组件。 |
| `gan/` | 面向一维时序和二维图像的生成对抗网络，用于故障样本生成实验。 |
| `diffusion/` | 一维、二维和图结构相关的扩散模型，以及训练、采样和数据集构建代码。 |
| `ssl/` | 半监督故障诊断，利用少量有标签样本和无标签样本训练模型。 |
| `osr/` | 开放集故障识别，在识别已知故障类别的同时检测未知类别样本。 |
| `llm/` | 大语言模型辅助构建传感器关系图的实验，包含图结构获取和解析、GraphFormerV2 诊断模型及相关对比和消融代码。 |
| `cil/` | 类增量故障诊断，包含新故障类别分阶段加入时的训练、样本回放和评估代码。 |
| `compound/` | 复合故障诊断方向的实验目录。 |

## 二、`_4_model/` 中的论文与代码对应关系

下表中的实现路径相对于 `_4_model/`，链接可以直接定位到源码或实验脚本。

| 论文 | 主要实现 | 实验入口与相关代码 |
| --- | --- | --- |
| 第一篇 TII | [`diffusion/Unet1D.py`](_4_model/diffusion/Unet1D.py) | 一维 U-Net 扩散模型，用于生成多通道故障时序样本。训练和采样见 [`diffusion/_Pipeline1D.py`](_4_model/diffusion/_Pipeline1D.py)。 |
| 第二篇 TIM | [`ssl/CWCAE/`](_4_model/ssl/CWCAE) | 半监督故障诊断。模型定义见 [`Models.py`](_4_model/ssl/CWCAE/Models.py)，实验流程见 [`_Pipeline.py`](_4_model/ssl/CWCAE/_Pipeline.py)。同级目录 [`LPSDGAT`](_4_model/ssl/LPSDGAT) 和 [`SSMN`](_4_model/ssl/SSMN) 是两个对比方法。 |
| 第三篇 TIM | [`osr/MMOGAN/`](_4_model/osr/MMOGAN) | 开放集故障识别。生成器和判别器见 [`Models.py`](_4_model/osr/MMOGAN/Models.py)，特征提取、对抗训练和开放集评估见 [`_Pipeline.py`](_4_model/osr/MMOGAN/_Pipeline.py)。同级目录 [`ensemble`](_4_model/osr/ensemble)、[`PRIN`](_4_model/osr/PRIN)、[`ProMo`](_4_model/osr/ProMo) 和 [`SBO`](_4_model/osr/SBO) 均为对比方法。 |
| 第四篇 IOTJ | [`diffusion/SGDiff_Noise.py`](_4_model/diffusion/SGDiff_Noise.py) | 利用传感器关系图进行时空建模和扩散噪声预测。训练和采样见 [`diffusion/_PipelineGraph.py`](_4_model/diffusion/_PipelineGraph.py)。 |
| 第五篇 TMech | [`llm/GraphFormerV2.py`](_4_model/llm/GraphFormerV2.py) | 使用传感器时序和图结构进行故障分类，模型定义和实验代码均在该文件中。消融模型见 [`llm/GraphFormerV2Ablation.py`](_4_model/llm/GraphFormerV2Ablation.py)。 |
| 未发表论文（学位论文最后一章） | [`cil/MoST_CIL/`](_4_model/cil/MoST_CIL) | 类增量故障诊断。模型及其时空图专家模块见 [`Model.py`](_4_model/cil/MoST_CIL/Model.py)，分阶段训练和测试见 [`Pipeline.py`](_4_model/cil/MoST_CIL/Pipeline.py)。 |

`_4_model/compound/` 仅用于复合故障诊断的初期验证，后续工作未开展。
