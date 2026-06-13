import torch
import torch.nn as nn

class LeNet5(nn.Module):
    """
    Yann LeCun 的 LeNet-5 卷积神经网络（现代标准版）
    - 输入：单通道 32x32 图像（MNIST 的 28x28 经填充到 32x32）
    - 输出：10 维分类概率 (logits)
    """
    def __init__(self):
        super(LeNet5, self).__init__()
        
        # C1 卷积层: 输入 1 通道, 输出 6 通道, 卷积核 5x5, 步长 1, 无填充
        # 输入: 1x32x32 -> 输出: 6x28x28
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=0)
        
        # S2 池化层: 2x2 最大池化, 步长 2
        # 输入: 6x28x28 -> 输出: 6x14x14
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # C3 卷积层: 输入 6 通道, 输出 16 通道, 卷积核 5x5, 步长 1, 无填充
        # 输入: 6x14x14 -> 输出: 16x10x10
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1, padding=0)
        
        # S4 池化层: 2x2 最大池化, 步长 2
        # 输入: 16x10x10 -> 输出: 16x5x5
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 全连接层 C5: 输入通道数量 16x5x5 = 400, 输出神经元 120
        # (原始论文中 C5 为卷积层，但输出大小为 1x1，故现代实现常用全连接层代替)
        self.fc1 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        
        # 全连接层 F6: 输入 120 -> 输出 84
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        
        # 输出层: 输入 84 -> 输出 10 (对应 0-9 共 10 个数字类别)
        self.fc3 = nn.Linear(in_features=84, out_features=10)
        
        # 激活函数: 采用 ReLU
        self.relu = nn.ReLU()

    def forward(self, x):
        # x 的维度：(batch_size, 1, 32, 32)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        
        # 展平图像特征：从 (batch_size, 16, 5, 5) -> (batch_size, 400)
        x = x.view(x.size(0), -1)
        
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

if __name__ == '__main__':
    # 简单测试模型结构和输入输出形状
    model = LeNet5()
    test_input = torch.randn(1, 1, 32, 32)
    output = model(test_input)
    print("模型结构：")
    print(model)
    print(f"\n测试输入形状: {test_input.shape}")
    print(f"测试输出形状: {output.shape} (预期为: torch.Size([1, 10]))")
