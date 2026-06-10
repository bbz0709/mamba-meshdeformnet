# Requirements

本仓库主要保存第二章实验的 Python 启动、同步、监控、评估和结果聚合脚本。完整训练代码、数据、权重和 mesh 结果主要位于服务器：

```text
/RAID5/projects/caoyidi/liqingping/U-Mamba
```

## 本地脚本常用依赖

建议 Python 版本：`3.9+`

常用 Python 包：

```text
paramiko
numpy
pandas
scipy
scikit-image
torch
nibabel
vtk
Pillow
matplotlib
```

其中：

- `paramiko`：连接服务器、启动训练、监控日志、下载结果。
- `numpy` / `pandas` / `scipy` / `scikit-image`：指标计算和结果汇总。
- `torch`：模型训练、推理和 checkpoint 相关脚本。
- `nibabel`：读取医学影像和标签。
- `vtk`：读取、导出和检查 VTP mesh。
- `Pillow` / `matplotlib`：生成曲线图、结构图和可视化预览。

## 安全配置

服务器密码不写入代码。运行远程脚本前，在本地 PowerShell 中设置：

```powershell
$env:CODEX_SSH_PASSWORD="your_password"
```

然后运行对应脚本，例如：

```powershell
python monitor_chapter2_128_status.py
```

## 不上传内容

GitHub 仓库只保留代码和最小说明文档。以下内容保留在本地或服务器，不进入 GitHub：

- 医学影像、标签、mesh、surface point 数据。
- 模型权重和 checkpoint。
- 训练输出、评估输出、VTP 导出结果。
- 图片预览、Office 报告、参考文献和中间实验归档。
