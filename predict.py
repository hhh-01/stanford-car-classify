import argparse
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms

from src.model import build_model


def load_image(image_path, image_size=224):
    """加载并预处理图片"""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)  # 添加batch维度
    return tensor


def predict(image_path, checkpoint_path, topk=5):
    """对单张图片进行预测"""
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载模型检查点
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    class_names = checkpoint["class_names"]
    
    # 构建模型
    model = build_model(config, num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # 加载和预处理图片
    image_size = config["data"]["image_size"]
    tensor = load_image(image_path, image_size).to(device)
    
    # 推理
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        scores, indices = torch.topk(probs, k=topk, dim=1)
    
    # 输出结果
    print(f"图片: {Path(image_path).resolve()}")
    print(f"预测结果 (Top-{topk}):")
    for i in range(topk):
        idx = indices[0][i].item()
        score = scores[0][i].item()
        print(f"  {i+1}. {class_names[idx]} - 置信度: {score:.4f}")
    
    return class_names[indices[0][0].item()], scores[0][0].item()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="汽车品牌细粒度识别 - 预测脚本")
    parser.add_argument("--image", type=str, default="./demo.jpg", help="输入图片路径")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pth", help="模型检查点路径")
    parser.add_argument("--topk", type=int, default=5, help="显示前K个预测结果")
    
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not Path(args.image).exists():
        print(f"错误: 图片文件不存在 - {args.image}")
        return
    
    if not Path(args.checkpoint).exists():
        print(f"错误: 模型检查点不存在 - {args.checkpoint}")
        return
    
    # 执行预测
    predict(args.image, args.checkpoint, args.topk)


if __name__ == "__main__":
    main()
