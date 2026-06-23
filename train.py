import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.config import get_config
from src.dataset import build_datasets
from src.engine import build_optimizer, build_scheduler, train_model, load_model
from src.losses import build_criterion
from src.model import build_model
from src.utils import set_seed, accuracy


def build_transforms(image_size):
    """构建数据增强和预处理变换"""
    # 训练数据增强
    train_transform = transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # 验证/测试预处理
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    return train_transform, eval_transform


def main():
    """训练主函数"""
    parser = argparse.ArgumentParser(description="汽车品牌细粒度识别 - 训练脚本")
    parser.add_argument("--config", type=str, default="./config.yaml", help="配置文件路径")
    args = parser.parse_args()
    
    # 加载配置
    config = get_config(args.config)
    
    # 设置随机种子
    set_seed(config["seed"])
    
    # 创建检查点目录
    save_dir = Path(config["training"].get("save_dir", "./checkpoints"))
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 构建数据变换
    image_size = config["data"]["image_size"]
    train_transform, eval_transform = build_transforms(image_size)
    
    # 构建数据集
    train_dataset, val_dataset, test_dataset, class_names = build_datasets(
        data_root=config["data"]["root"],
        train_transform=train_transform,
        eval_transform=eval_transform,
        val_ratio=config["data"]["val_ratio"],
        seed=config["seed"],
    )
    
    # 构建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config.get("num_workers", 4),
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        pin_memory=True
    )
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 构建模型
    model = build_model(config, num_classes=len(class_names)).to(device)
    
    # 构建损失函数
    criterion = build_criterion(config)
    
    # 训练模型
    print("=" * 60)
    print("开始训练汽车品牌细粒度识别模型")
    print(f"设备: {device}")
    print(f"训练样本数: {len(train_dataset)}")
    print(f"验证样本数: {len(val_dataset)}")
    print(f"测试样本数: {len(test_dataset)}")
    print(f"类别数: {len(class_names)}")
    print("=" * 60)
    
    history, best_val_acc = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        config=config,
        device=device
    )
    
    # 加载最佳模型并在测试集上评估
    print("\n" + "=" * 60)
    print("在测试集上评估最佳模型")
    print("=" * 60)
    
    best_model, _, _ = load_model(
        checkpoint_path=save_dir / "best_model.pth",
        model_class=type(model),
        config=config,
        device=device
    )
    
    # 测试集评估
    best_model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = best_model(inputs)
            _, predicted = outputs.max(1)
            test_total += targets.size(0)
            test_correct += predicted.eq(targets).sum().item()
    
    test_acc = 100. * test_correct / test_total
    print(f"测试准确率: {test_acc:.2f}%")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print("训练完成！")


if __name__ == "__main__":
    main()
