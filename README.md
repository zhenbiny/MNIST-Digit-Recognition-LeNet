# LeNet-5 手写数字识别 (MNIST) 实现与训练

本项目使用 PyTorch 框架实现了经典的 LeNet-5 卷积神经网络，并在经典的 MNIST 手写数字数据集上完成了完整的训练、评估与推理流程。本仓库包含完整的模型代码、预训练权重以及推理展示，方便快速复现和运行。

## 项目特点
- **经典网络复现**：严谨实现 LeNet-5 的卷积与全连接层架构。
- **自动化流水线**：数据集自动下载，训练过程自动保存最佳权重并绘制损失/准确率曲线。
- **直观预测可视化**：提供测试集图像的预测展示，支持输入自定义单张图像进行手写体识别。
- **开箱即用**：包含 250KB 的预训练权重模型文件 `lenet5_mnist.pth`，克隆后无需再次训练即可直接运行推理。

---

## 目录结构
```text
├── model.py            # LeNet-5 模型结构定义
├── train.py            # 模型训练与评估脚本 (自动保存最佳模型并导出训练曲线图)
├── infer.py            # 推理验证脚本 (支持批量随机预测及自定义单张图片识别)
├── requirements.txt    # 项目环境依赖依赖项
├── lenet5_mnist.pth    # 已训练好的模型最佳权重 (250KB)
├── training_results.png # 训练集与测试集 Loss / Accuracy 曲线对比图
├── inference_predictions.png # 模型推理效果可视化结果
└── Network_design.png  # 网络架构设计拓扑图
```

---

## 运行环境配置 (快速复现)

克隆项目后，建议使用 Conda 搭建独立的虚拟环境：

### 1. 创建并激活虚拟环境
```bash
# 创建名为 lenet5 的 Python 3.10 环境
conda create -n lenet5 python=3.10 -y

# 激活环境
conda activate lenet5
```

### 2. 安装依赖包
```bash
pip install -r requirements.txt
```

---

## 核心使用说明

### 1. 运行推理 (无需训练，直接验证)
本仓库已经自带训练完毕的 `lenet5_mnist.pth`。您可以直接执行以下命令验证模型性能：
```bash
python infer.py
```
**运行效果**：
- 加载 `lenet5_mnist.pth` 模型权重。
- 从测试集中随机抽取 10 张图片，生成可视化结果图并保存为 `inference_predictions.png`。

#### 对本地自定义的图片进行预测：
如果您想识别自己手写的图片（建议为 28x28 的黑底白字灰度图），可以运行：
```bash
python infer.py --image_path <您的图片路径>
```

### 2. 重新训练模型
如果您需要重新训练 LeNet-5 网络，只需执行：
```bash
python train.py
```
**训练行为**：
- 自动下载 MNIST 训练和测试数据集至新建的 `./data` 目录。
- 启动 10 个 Epoch 的训练，实时打印每个 Epoch 的 Loss 与 Accuracy。
- 训练完成后自动生成最新训练过程图 `training_results.png`，并将最佳精度模型保存至 `lenet5_mnist.pth`。

---

## 训练与推理可视化展示

### 训练监控曲线 (`training_results.png`)
模型在短短 10 个 Epoch 内快速收敛，在测试集上的准确率达到 **98.5%** 以上：
![训练监测曲线](training_results.png)

### 批量预测展示 (`inference_predictions.png`)
随机提取的 10 张手写体数字的预测分类示例：
![预测可视化](inference_predictions.png)

### 网络拓扑结构
![网络拓扑设计](Network_design.png)

---

## 授权协议
本项目遵循 [MIT License](LICENSE) 开源协议。
