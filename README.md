# 基于 U-Mamba 图像特征编码的心脏模板网格直接形变方法

本仓库整理了第二章心脏网格生成实验的本地代码、实验记录、汇总脚本和结果索引。项目目标是在 HeartDeformNets 风格的模板直接形变框架中，引入第一章 U-Mamba 分割模型的图像编码能力，形成从 CT 图像到患者特异性心脏网格的端到端生成流程。

核心技术路线为：

```text
CT image -> U-Mamba/CNN image encoder -> template/control-handle feature sampling
-> coarse-to-fine handle displacement -> RBF/biharmonic-style interpolation
-> patient-specific whole-heart mesh
```

## 项目背景

本项目面向 MMWHS CT limited-data 场景，研究如何在少量标注病例下生成拓扑一致的全心脏表面网格。已有第一章 U-Mamba 分割模型可提供较强的 3D 图像特征表达，第二章不直接使用 predicted mask 作为最终网格来源，而是将 U-Mamba encoder 作为 HeartDeformNets 风格直接模板形变网络的图像特征编码器。

该设定对应论文中的“encoder replacement / pretrained feature transfer”实验：保持模板、mesh targets、fold split、loss、optimizer 和 evaluation pipeline 尽量一致，对比 CNN encoder、随机初始化 U-Mamba encoder、分割预训练 U-Mamba encoder，以及带 mild segmentation auxiliary branch 的版本。

## 工作内容

主要实验工作包括：

- 建立 5-fold / 20 labeled CT cases 的规范化训练与评估流程。
- 使用 fitted template targets 或由标签预处理得到的表面监督，避免将分割 mask 直接作为最终 mesh。
- 实现并评估 HeartDeform-style CNN baseline 与 U-Mamba encoder variants。
- 训练阶段保存 best checkpoint、training history 和 loss 曲线，用于判断拟合是否正常。
- 推理阶段导出 validation meshes，并计算 mesh-space metric、rasterized Dice、HD95、ASSD 和 VTP topology QA。
- 记录失败实验与消融实验，包括 vessel regularization、RegionMap、ROI alignment、segmentation auxiliary branch 等。

## 当前主实验

128³ 正式实验根目录位于服务器：

```text
/RAID5/projects/caoyidi/liqingping/U-Mamba/chapter2_128_formal_experiments
```

四组主实验为：

| 实验 | 说明 |
|---|---|
| CNN baseline | HeartDeform-style residual 3D CNN encoder |
| U-Mamba random | U-Mamba encoder 随机初始化 |
| U-Mamba pretrained | 加载第一章分割 checkpoint 初始化 encoder |
| U-Mamba pretrained + segaux | 分割预训练 encoder + 温和辅助分割任务 |

当前 128-grid 汇总结果：

| 实验 | block_2_point | Dice | HD95 | ASSD |
|---|---:|---:|---:|---:|
| CNN baseline | 0.089191 | 0.788214 | 0.142866 | 0.024823 |
| U-Mamba random | 0.090120 | 0.781720 | 0.138601 | 0.024758 |
| U-Mamba pretrained | 0.083825 | 0.797324 | 0.142942 | 0.023948 |
| U-Mamba pretrained + segaux | 0.083809 | 0.796980 | 0.139591 | 0.023769 |

从 mesh-space surface metric 看，U-Mamba pretrained 与 pretrained + segaux 是当前较优方案；segaux 对 ASSD/HD95 有轻微改善，但 Dice 与 pretrained no-segaux 基本接近。由于可视化中仍存在局部凹陷和三角面片观感不均匀，论文中应谨慎表述为“模板拓扑保持的直接形变方法”，并补充几何质量分析。

## 重要目录

本地主要记录文件：

| 文件 | 内容 |
|---|---|
| `CHAPTER2_STANDARDIZED_EXPERIMENT_PLAN.md` | 第二章规范化实验计划 |
| `CHAPTER2_128_FORMAL_EXPERIMENT_LOG.md` | 128³ 正式实验过程日志 |
| `CHAPTER2_PATH_AND_RESULT_INDEX_CN.md` | 路径、结果和脚本中文索引 |
| `CHAPTER2_FAILURE_ANALYSIS_AND_FIGURE_INDEX.md` | 失败实验、问题分析和图像索引 |

服务器主要代码与输出：

```text
/RAID5/projects/caoyidi/liqingping/U-Mamba/U-Mamba_mesh
/RAID5/projects/caoyidi/liqingping/U-Mamba/mesh_chapter
/RAID5/projects/caoyidi/liqingping/U-Mamba/chapter2_outputs
/RAID5/projects/caoyidi/liqingping/U-Mamba/chapter2_128_formal_experiments
```

## 使用说明

本地脚本主要通过 SSH 连接服务器启动训练、监控日志、下载结果或聚合指标。为避免泄露密码，脚本统一从环境变量读取服务器密码：

```powershell
$env:CODEX_SSH_PASSWORD="your_password"
python monitor_chapter2_128_status.py
```

请不要把服务器密码、医学原始数据、模型权重或导出的 VTP/NPZ/NIfTI 数据提交到 GitHub。本仓库的 `.gitignore` 已默认排除这些文件类型。

## 预期结果

本项目最终应形成一套可以写入论文第二章的完整实验链：

- 明确的输入：MMWHS CT image。
- 明确的监督：由 GT label 预处理或 fitted template target 得到的表面点、法向量和 GT mesh。
- 明确的输出：拓扑一致的 patient-specific heart mesh。
- 明确的对照：CNN baseline、U-Mamba random、U-Mamba pretrained、U-Mamba pretrained + segaux。
- 明确的评估：mesh-space 指标、128-grid Dice/HD95/ASSD、拓扑 QA 和可视化分析。

当前结论建议表述为：第一章分割预训练 U-Mamba encoder 能改善直接模板形变的表面拟合指标；辅助分割任务带来小幅几何距离收益，但可视化质量仍受模板先验、target fitting 和局部形变约束影响，需要在论文中如实讨论。
