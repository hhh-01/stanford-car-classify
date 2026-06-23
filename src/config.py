import yaml
from copy import deepcopy
from pathlib import Path


DEFAULT_CONFIG = {
    "seed": 42,
    "data": {
        "root": "./Stanford Cars",
        "image_size": 224,
        "val_ratio": 0.1,
    },
    "model": {
        "type": "resnet",
        "base_channels": 64,
        "dropout": 0.2,
    },
    "loss": {
        "type": "cross_entropy",
        "gamma": 2.0,
        "alpha": 1.0,
    },
    "optimizer": {
        "type": "sgd",
        "lr": 0.01,
        "momentum": 0.9,
        "weight_decay": 0.0001,
    },
    "training": {
        "epochs": 50,
        "batch_size": 32,
        "mixup": False,
        "mixup_alpha": 1.0,
        "early_stop_patience": 20,
        "save_dir": "./checkpoints",
    },
    "scheduler": {
        "type": "cosine",
        "eta_min": 0,
    },
}


def get_config(config_path=None):
    """加载配置，支持从YAML文件加载并合并默认配置"""
    config = deepcopy(DEFAULT_CONFIG)
    
    # 如果提供了配置文件路径，则从文件加载
    if config_path and Path(config_path).exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            user_config = yaml.safe_load(f)
        
        # 深度合并配置
        if user_config:
            _merge_config(config, user_config)
    
    return config


def _merge_config(base, update):
    """深度合并两个配置字典"""
    for key, value in update.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _merge_config(base[key], value)
        else:
            base[key] = value
