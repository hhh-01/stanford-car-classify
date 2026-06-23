import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
from pathlib import Path
from .utils import save_json, plot_training_history, mixup_data, mixup_criterion, accuracy


def build_optimizer(model, config):
    #构建优化器
    optimizer_config = config["optimizer"]
    optimizer_type = optimizer_config["type"]
    lr = optimizer_config["lr"]
    weight_decay = optimizer_config.get("weight_decay", 0.0)
    
    if optimizer_type == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=optimizer_config.get("momentum", 0.9),
            weight_decay=weight_decay
        )
    elif optimizer_type == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    else:
        raise ValueError(f"不支持的优化器类型: {optimizer_type}")
    
    return optimizer


def build_scheduler(optimizer, config):
    #构建学习率调度器
    scheduler_config = config.get("scheduler", {})
    scheduler_type = scheduler_config.get("type", "cosine")
    
    if scheduler_type == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config["training"]["epochs"],
            eta_min=scheduler_config.get("eta_min", 0)
        )
    else:
        scheduler = None
    
    return scheduler


def train_one_epoch(model, train_loader, criterion, optimizer, device, config):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        # MixUp数据增强
        if config["training"].get("mixup", False):
            inputs, targets_a, targets_b, lam = mixup_data(inputs, targets, alpha=config["training"].get("mixup_alpha", 1.0))
        
        optimizer.zero_grad()
        outputs = model(inputs)
        
        if config["training"].get("mixup", False):
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
        else:
            loss = criterion(outputs, targets)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate(model, val_loader, criterion, device):
    #验证模型
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    val_loss = running_loss / len(val_loader)
    val_acc = 100. * correct / total
    
    return val_loss, val_acc


def train_model(model, train_loader, val_loader, criterion, config, device):
    #训练模型主函数
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    
    training_config = config["training"]
    epochs = training_config["epochs"]
    save_dir = Path(training_config.get("save_dir", "./checkpoints"))
    save_dir.mkdir(parents=True, exist_ok=True)
    
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": []
    }
    
    best_val_acc = 0.0
    best_epoch = 0
    early_stop_counter = 0
    early_stop_patience = training_config.get("early_stop_patience", 20)
    
    print(f"开始训练，共{epochs}个epoch")
    print(f"优化器: {config['optimizer']['type']}, 学习率: {config['optimizer']['lr']}")
    print(f"设备: {device}")
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, config
        )
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # 学习率调度
        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            scheduler.step()
        
        # 记录历史
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            early_stop_counter = 0
            
            # 保存模型
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "config": config,
                "class_names": train_loader.dataset.class_names
            }
            
            torch.save(checkpoint, save_dir / "best_model.pth")
            print(f"Epoch {epoch+1}: 保存最佳模型，验证准确率: {val_acc:.2f}%")
        else:
            early_stop_counter += 1
        
        epoch_time = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{epochs}: "
              f"训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%, "
              f"验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%, "
              f"学习率: {current_lr:.6f}, 时间: {epoch_time:.2f}s")
        
        # 早停检查
        if early_stop_counter >= early_stop_patience:
            print(f"早停触发，在epoch {epoch+1}停止训练")
            break
    
    # 保存训练历史
    save_json(history, save_dir / "training_history.json")
    
    # 绘制训练曲线
    plot_training_history(history, save_dir / "training_curves.png")
    
    print(f"训练完成，最佳验证准确率: {best_val_acc:.2f}% (epoch {best_epoch+1})")
    
    return history, best_val_acc


def load_model(checkpoint_path, model_class, config, device):
    """加载训练好的模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 创建模型实例
    model = model_class(num_classes=len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model, checkpoint["class_names"], checkpoint["config"]
