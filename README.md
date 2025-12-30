# MagVGG-Indoor-Localization

[![MATLAB](https://img.shields.io/badge/MATLAB-R2021b+-orange.svg)](https://www.mathworks.com/products/matlab.html) [![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Paper](https://img.shields.io/badge/Paper-IEEE%20THMS%202025-green.svg)](https://doi.org/10.1109/THMS.2025.XXXXXXX)

**基于地磁场与VGG-16的无基础设施室内定位 — MATLAB 实现**

> 本仓库复现并实现了论文《Infrastructure-Free Indoor Localization for Cultural Heritage Sites Using Geomagnetic Field and VGG-16 Deep Learning》（IEEE THMS, 2025）中提出的方法，适用于文化遗产场所的室内定位与访客追踪。

---

## 目录

* [特性概览](#特性概览)
* [环境要求](#环境要求)
* [快速安装](#快速安装)
* [文件结构](#文件结构)
* [快速开始](#快速开始)

  * [运行 demo_1 (基础版)](#运行-demo_1-基础版)
  * [运行 demo_2 (VGG-16 完整版)](#运行-demo_2-vgg-16-完整版)
* [输出与预期结果](#输出与预期结果)
* [常见问题与解决](#常见问题与解决)
* [扩展与自定义](#扩展与自定义)
* [引用](#引用)
* [许可证](#许可证)
* [联系](#联系)

---

## 特性概览

* 使用室内地磁场异常作为自然地标（无需额外基础设施）
* 将一维磁力计时间序列转换为递归图（Recurrence Plot）作为 CNN 输入
* 基于 VGG-16 的迁移学习实现地标分类
* 与行人航位推算 (PDR) 融合实现混合定位与校正

---

## 环境要求

**MATLAB**: R2021b 或更高

**必需工具箱**:

* Deep Learning Toolbox
* Image Processing Toolbox
* Statistics and Machine Learning Toolbox
* Signal Processing Toolbox

**可选**:

* Parallel Computing Toolbox（GPU 加速）
* Computer Vision Toolbox

> 使用 `ver` 或单独的 `ver('nnet')` 等命令检查已安装工具箱。

---

## 快速安装

```bash
git clone https://github.com/yourusername/MagVGG-Indoor-Localization.git
cd MagVGG-Indoor-Localization
```

在 MATLAB 中运行以下脚本检查工具箱：

```matlab
% 检查必需工具箱
required = {'Deep Learning Toolbox','Image Processing Toolbox', ...
            'Statistics and Machine Learning Toolbox','Signal Processing Toolbox'};
v = ver; installed = {v.Name};
for i = 1:numel(required)
    fprintf('%s: %s\n', required{i}, ternary(any(strcmp(installed,required{i})), 'installed', 'missing'));
end

function out = ternary(cond,a,b), out = a; if ~cond, out = b; end; end
```

首次运行 `vgg16` 命令会提示下载预训练模型（如需迁移学习建议安装）。

---

## 文件结构

```
MagVGG-Indoor-Localization/
├── demo_1.m            # 基础版：磁场处理 + PDR + 简化分类器（无需 Deep Learning Toolbox）
├── demo_2.m            # 完整版：VGG-16 + 递归图 + 训练/评估（需 Deep Learning Toolbox）
├── README.md
├── LICENSE
├── results/            # 运行结果（自动生成）
└── docs/figures/       # 复现图与示例
```

---

## 快速开始

### 运行 demo_1 (基础版)

`demo_1.m` 为最小可运行示例，便于快速验证流程（不依赖 Deep Learning Toolbox）：

```matlab
cd path/to/MagVGG-Indoor-Localization
demo_1
% 可在脚本中修改参数，例如轨迹数目或随机种子
```

该脚本包含：磁信号预处理、PDR 模拟、简化 KNN 分类器、以及定位校正与可视化。

### 运行 demo_2 (VGG-16 完整版)

`demo_2.m` 使用递归图与 VGG-16 做地标分类，并融合 PDR 进行定位校正：

```matlab
cd path/to/MagVGG-Indoor-Localization
demo_2
```

可通过 `params` 结构自定义训练参数：

```matlab
params.vgg.epochs = 30;
params.vgg.mini_batch_size = 8;
params.vgg.learning_rate = 5e-5;
params.vgg.use_pretrained = true; % 推荐使用迁移学习
```

---

## 输出与预期结果

* 控制台输出训练/评估进度与最终指标（分类准确率、混淆矩阵、误差统计等）。
* `results/` 目录保存 `.mat` 文件与生成图像。
* 常见可视化：递归图示例、混淆矩阵、训练曲线、磁场热力图、真实/估计轨迹对比、误差 CDF。

示例（论文/复现范围）:

* VGG 分类准确率：约 80–90%
* 校正后定位误差：约 1.0–1.5 m（依数据与环境而异）

---

## 常见问题与解决

**Q: 报错 `Undefined function 'vgg16'`**

* 原因：未安装 VGG-16 支持包。运行 `vgg16` 按提示安装，或通过 Add-On Explorer 安装 Deep Learning 支持包。

**Q: GPU 内存不足**

* 降低 `mini_batch_size`（例如改为 8 或更小），或将训练设置为 CPU：

```matlab
options = trainingOptions('adam','ExecutionEnvironment','cpu', ...);
```

**Q: 训练时间过长**

* 减少训练轮数或样本数；使用较小网络替代 VGG-16（如 MobileNet）。

**Q: 工具箱版本不兼容**

* 建议 MATLAB ≥ R2021b，并更新工具箱。

---

## 扩展与自定义

* 使用真实测量数据：替换数据加载模块，确保磁力计与轨迹数据格式一致（例如 `magnetic.Bx/B y/Bz`、`trajectory.positions`）。
* 自定义网络：在 `demo_2.m` 中替换 `build_vgg16_network`，可选 ResNet、MobileNet 等轻量网络以加快训练。
* 将地标检测替换为其他方法（例如基于聚类或更复杂的时序模型）。


---

## 许可证

本项目采用 MIT 许可证（详见 `LICENSE` 文件）。

---



*最后更新：2025 年 12 月*
