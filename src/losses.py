import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡问题"""
    def __init__(self, gamma=2.0, alpha=1.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_weight = self.alpha * (1 - pt).pow(self.gamma)
        return (focal_weight * ce_loss).mean()


def build_criterion(config):
    """构建损失函数"""
    loss_config = config["loss"]
    loss_name = loss_config["type"]
    
    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss()
    elif loss_name == "focal":
        return FocalLoss(
            gamma=loss_config.get("gamma", 2.0),
            alpha=loss_config.get("alpha", 1.0)
        )
    else:
        raise ValueError(f"不支持的损失函数类型: {loss_name}")
