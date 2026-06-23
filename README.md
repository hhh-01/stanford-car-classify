# Car Fine-Grained Recognition With CNN

一个适合入门的汽车品牌 / 车型细粒度识别项目，主体模型是手写简化版 ResNet，训练框架使用原生 PyTorch。

## 1. 项目特点

- 主任务：基于 CNN 做 Stanford Cars 细粒度分类
- 数据集、模型、损失函数、训练引擎、推理脚本分开
- 支持早停、曲线绘制、MixUp、Focal Loss 等扩展点

## 2. 项目结构

```text
my_ai_project/
├─ Stanford Cars/        # 下载的数据集（csv + 按类别文件夹）
├─ checkpoints/
├─ outputs/
├─ src/
│  ├─ config.py
│  ├─ dataset.py
│  ├─ engine.py
│  ├─ losses.py
│  ├─ model.py
│  └─ utils.py
├─ train.py
├─ predict.py
└─ requirements.txt
```

## 3. 数据准备

默认支持两种数据目录结构。

官方 `mat` 标注版（如果你用官网下载的 devkit）：

```text
data/stanford_cars/
├─ cars_train/
├─ cars_test/
└─ devkit/
   ├─ cars_meta.mat
   ├─ cars_train_annos.mat
   └─ cars_test_annos_withlabels.mat
```

说明：

```text
Stanford Cars/
├─ anno_train.csv
├─ anno_test.csv
├─ names.csv
└─ car_data/
   └─ car_data/
      ├─ train/
      │  ├─ Audi A5 Coupe 2012/
      │  ├─ BMW M3 Coupe 2012/
      │  └─ ...
      └─ test/
         ├─ Audi A5 Coupe 2012/
         ├─ BMW M3 Coupe 2012/
         └─ ...
```

这个版本下：

- 数据集是`./Stanford Cars`
- 训练和测试标签直接由文件夹名生成
- `names.csv` 用来固定类别顺序
- `anno_train.csv` 和 `anno_test.csv` 当前不参与训练，后续如果你想做框裁剪再用

## 4. 安装依赖
```bash
pip install -r requirements.txt
```

## 5. 开始训练
先到 `src/config.py` 修改集中配置参数，例如：

- 数据路径 `data.root`
- 训练轮数 `train.epochs`
- 批大小 `train.batch_size`
- 学习率 `train.learning_rate`
- 是否冻结骨干 `train.freeze_backbone`
- 是否开启 MixUp 和 Focal Loss

运行训练：

```bash
python train.py
```

训练完成后会生成：

- `checkpoints/best_model.pth`：验证集表现最好的模型
- `outputs/history.json`：训练历史
- `outputs/training_curves.png`：loss 和 accuracy 曲线

## 6. 单张图片预测

1. 把测试图片路径写到 `predict.py` 的 `IMAGE_PATH`
2. 确认模型路径 `CHECKPOINT_PATH` 正确
3. 运行：

```bash
python predict.py
```

## 8. 代码说明

- `src/model.py`：手写 ResNet18 风格卷积网络
- `src/dataset.py`：读取 Stanford Cars 标注并构建训练/验证/测试集
- `src/engine.py`：训练、验证、测试主循环
- `src/losses.py`：交叉熵和 Focal Loss
- `src/utils.py`：随机种子、指标统计、MixUp、绘图等工具

> 本项目基于原生 PyTorch 实现了一个面向 Stanford Cars 数据集的汽车细粒度识别系统。模型主体采用手写残差卷积网络，通过数据增强、早停策略、学习率调度等方法提升训练稳定性，并引入 Focal Loss 和 MixUp 作为可选改进模块，用于提升细粒度类别之间的区分能力。
