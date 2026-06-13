import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

# 导入自定义模型
from model import LeNet5

def train_model():
    # 1. 基础配置
    batch_size = 64
    epochs = 10
    learning_rate = 0.001
    
    # 自动选择设备: GPU (CUDA) 优先，否则使用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的训练设备: {device}")
    
    # 确保保存模型的目录存在
    os.makedirs("./data", exist_ok=True)
    
    # 2. 数据预处理
    # MNIST 原大小为 28x28，LeNet-5 的输入设计为 32x32。
    # 故使用 Pad(2) 在四周各填充 2 个像素：28 + 2*2 = 32。
    # 并使用 MNIST 官方均值和标准差做归一化
    transform = transforms.Compose([
        transforms.Pad(2),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # 下载和加载训练集与测试集
    print("正在下载/加载 MNIST 数据集...")
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)
    
    # 3. 初始化模型、损失函数与优化器
    model = LeNet5().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 用于记录绘图曲线的数据
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }
    
    best_acc = 0.0
    best_weights_path = 'lenet5_mnist.pth'
    
    # 4. 训练与测试循环
    for epoch in range(epochs):
        # --- 训练阶段 ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train * 100
        
        # --- 测试/验证阶段 ---
        model.eval()
        running_test_loss = 0.0
        correct_test = 0
        total_test = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_test_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()
                
        epoch_test_loss = running_test_loss / total_test
        epoch_test_acc = correct_test / total_test * 100
        
        # 保存历史指标
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['test_loss'].append(epoch_test_loss)
        history['test_acc'].append(epoch_test_acc)
        
        print(f"Epoch [{epoch+1}/{epochs}] - "
              f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}% | "
              f"Test Loss: {epoch_test_loss:.4f}, Test Acc: {epoch_test_acc:.2f}%")
        
        # 如果准确率提高，保存最佳模型权重
        if epoch_test_acc > best_acc:
            best_acc = epoch_test_acc
            torch.save(model.state_dict(), best_weights_path)
            print(f"==> 发现更好的模型，已保存至 {best_weights_path}，准确率: {best_acc:.2f}%")
            
    print(f"训练完成！最佳测试准确率: {best_acc:.2f}%")
    
    # 5. 绘制并保存训练结果图表
    plt.figure(figsize=(12, 5))
    
    # 绘制损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), history['train_loss'], label='Train Loss', color='blue', marker='o')
    plt.plot(range(1, epochs + 1), history['test_loss'], label='Test Loss', color='red', marker='x')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 绘制准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), history['train_acc'], label='Train Accuracy', color='blue', marker='o')
    plt.plot(range(1, epochs + 1), history['test_acc'], label='Test Accuracy', color='red', marker='x')
    plt.title('Accuracy Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    chart_path = 'training_results.png'
    plt.savefig(chart_path)
    print(f"训练曲线图已保存至: {chart_path}")
    plt.close()

if __name__ == '__main__':
    train_model()
