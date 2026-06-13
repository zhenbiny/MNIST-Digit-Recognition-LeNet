import os
import argparse
import torch
from torchvision import datasets, transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# 导入自定义模型
from model import LeNet5

def parse_args():
    parser = argparse.ArgumentParser(description="LeNet-5 手写数字识别推理脚本")
    parser.add_argument('--image_path', type=str, default=None, help='要预测的自定义单张图像路径')
    parser.add_argument('--weights_path', type=str, default='lenet5_mnist.pth', help='模型权重路径')
    return parser.parse_args()

def predict_random_samples(model, device, weights_path):
    # 预处理
    transform = transforms.Compose([
        transforms.Pad(2),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # 加载测试集
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    # 随机选择 10 个索引
    indices = np.random.choice(len(test_dataset), 10, replace=False)
    
    plt.figure(figsize=(12, 6))
    
    # 逆归一化参数，用于绘图时还原显示
    mean = 0.1307
    std = 0.3081
    
    model.eval()
    with torch.no_grad():
        for i, idx in enumerate(indices):
            image_tensor, label = test_dataset[idx]
            # 增加 batch 维度: (1, 1, 32, 32)
            input_tensor = image_tensor.unsqueeze(0).to(device)
            output = model(input_tensor)
            
            # 计算 Softmax 概率
            probs = torch.softmax(output, dim=1)
            pred_prob, pred_class = torch.max(probs, 1)
            pred_class = pred_class.item()
            pred_prob = pred_prob.item()
            
            # 还原归一化以便用灰度图正确显示
            img_np = image_tensor.squeeze().numpy()
            img_np = img_np * std + mean
            
            # 绘制子图
            plt.subplot(2, 5, i + 1)
            plt.imshow(img_np, cmap='gray')
            color = 'green' if pred_class == label else 'red'
            plt.title(f"Label: {label}\nPred: {pred_class} ({pred_prob*100:.1f}%)", color=color)
            plt.axis('off')
            
    plt.tight_layout()
    output_path = 'inference_predictions.png'
    plt.savefig(output_path)
    print(f"随机测试集预测结果已保存至: {output_path}")
    plt.close()

def predict_custom_image(model, device, image_path):
    if not os.path.exists(image_path):
        print(f"错误: 找不到文件 {image_path}")
        return
        
    # 读取图片，转为灰度图
    try:
        img = Image.open(image_path).convert('L')
    except Exception as e:
        print(f"读取图片失败: {e}")
        return
        
    img_np = np.array(img)
    # 智能翻转颜色：MNIST 图像是黑底白字。如果图片平均像素值偏亮（> 127），则判定为白底黑字并反色。
    if img_np.mean() > 127:
        img_np = 255 - img_np
        img = Image.fromarray(img_np)
        print("提示：检测到图片为白底黑字，已自动转换为黑底白字进行预测。")
        
    # 定义预处理
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.Pad(2),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    input_tensor = transform(img).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.softmax(output, dim=1)
        pred_prob, pred_class = torch.max(probs, 1)
        pred_class = pred_class.item()
        pred_prob = pred_prob.item()
        
    print(f"预测结果: 数字 {pred_class} (置信度: {pred_prob*100:.2f}%)")
    
    # 打印各个分类的概率
    all_probs = probs[0].cpu().numpy()
    print("\n各数字的预测概率分布:")
    for digit, prob in enumerate(all_probs):
        print(f"数字 {digit}: {prob*100:.2f}%")
        
    # 可视化并保存
    plt.figure(figsize=(5, 5))
    plt.imshow(img_np, cmap='gray')
    plt.title(f"Predicted: {pred_class} ({pred_prob*100:.1f}%)")
    plt.axis('off')
    custom_pred_path = 'custom_prediction.png'
    plt.savefig(custom_pred_path)
    print(f"预测图片可视化已保存至: {custom_pred_path}")
    plt.close()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 实例化模型并加载权重
    model = LeNet5().to(device)
    if not os.path.exists(args.weights_path):
        print(f"错误: 找不到模型权重文件 {args.weights_path}。请先运行 train.py 进行训练。")
        return
        
    try:
        model.load_state_dict(torch.load(args.weights_path, map_location=device))
        print(f"成功加载模型权重: {args.weights_path}")
    except Exception as e:
        print(f"加载模型权重失败: {e}")
        return
        
    if args.image_path is not None:
        print(f"开始对自定义图片进行推理: {args.image_path}")
        predict_custom_image(model, device, args.image_path)
    else:
        print("未提供自定义图片路径，将对测试集随机样本进行推理预测...")
        predict_random_samples(model, device, args.weights_path)

if __name__ == '__main__':
    main()
