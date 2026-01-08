# 分布式训练框架 - 插件系统使用指南

## 概述

本框架采用插件化架构，支持轻松替换模型、数据集和训练策略。框架通过配置文件驱动，无需修改核心代码即可切换不同的模型和数据。

## 系统流程

整个分布式训练系统的工作流程如下：

1. **配置阶段**：用户可在配置文件中指定要使用的模型插件、数据集插件以及训练策略插件，框架支持通过`config.yaml`文件灵活配置不同的模型和数据源。

2. **客户端注册**：启动客户端后，客户端会向服务器注册自身信息，服务器将其加入训练队列中，等待参与分布式训练任务。

3. **任务启动**：当服务器接收到训练开始指令后，将启动分布式训练过程。

4. **数据分配**：服务器会将训练数据集平均分成n份（n为当前连接的客户端数量），并将这些数据分片分配给各个客户端进行并行训练。

5. **容错机制**：在训练过程中，如果某个客户端与服务器断连，服务器会自动将之前分配给该客户端的数据任务重新分配给其他正常连接的客户端，确保训练任务能够继续进行。

6. **分布式扩散模型训练**：当前系统的主要任务是执行分布式扩散模型生成任务，各客户端协同完成模型训练任务。

## 目录结构

```
Framework/
├── common/                  # 核心接口和插件系统
│   ├── interfaces.py       # 插件接口定义
│   ├── registry.py         # 插件注册表
│   ├── plugin_loader.py    # 插件加载器
│   └── config_loader.py    # 配置加载器
├── plugins/                # 插件目录
│   ├── models/            # 模型插件
│   │   └── unet.py       # UNet扩散模型插件
│   ├── datasets/          # 数据集插件
│   │   ├── mnist.py      # MNIST数据集插件
│   │   ├── cifar10.py    # CIFAR10数据集插件
│   │   └── anime.py      # Anime数据集插件
│   └── strategies/        # 训练策略插件
│       └── diffusion.py  # 扩散模型训练策略
├── config/                 # 配置文件
│   └── config.yaml        # 主配置文件
├── client/                 # 客户端代码
└── server/                 # 服务器代码
```

## 快速开始

### 1. 配置框架

编辑 `Framework/config/config.yaml` 文件：

```yaml
# 模型配置
model:
  type: "unet"  # 使用unet插件
  config:
    in_ch: 1
    out_ch: 1
    time_emb_dim: 128
    base_dim: 128

# 数据集配置
dataset:
  type: "mnist"  # 使用mnist插件
  config:
    root: "./data"
    batch_size: 256
    image_size: 32

# 训练策略配置
training:
  strategy: "diffusion"  # 使用diffusion策略
  config:
    timesteps: 1000
    epochs_per_round: 3
    learning_rate: 2e-4
```

### 2. 运行服务器

```bash
cd Framework/server
python server.py --host 0.0.0.0 --port 8000 --config ../config/config.yaml
```

### 3. 运行客户端

```bash
cd Framework/client
python client.py --server-url http://localhost:8000 --config ../config/config.yaml
```

## 如何添加新插件

### 添加新模型插件

1. 在 `Framework/plugins/models/` 创建新文件，例如 `resnet.py`:

```python
from Framework.common.interfaces import IModel
from Framework.common.registry import register_model

@register_model("resnet")
class ResNetModelPlugin(IModel):
    def create_model(self, config):
        # 创建ResNet模型
        pass
    
    def get_model_config(self):
        # 返回模型配置
        pass
    
    def load_from_state_dict(self, model, state_dict):
        # 加载模型
        pass
```

2. 在配置文件中使用：
```yaml
model:
  type: "resnet"  # 改为你的插件名称
  config:
    # ResNet配置
```

### 添加新数据集插件

1. 在 `Framework/plugins/datasets/` 创建新文件
2. 实现 `IDataset` 接口
3. 使用 `@register_dataset("name")` 注册
4. 在配置文件中使用

### 添加新训练策略插件

1. 在 `Framework/plugins/strategies/` 创建新文件
2. 实现 `ITrainingStrategy` 接口
3. 使用 `@register_strategy("name")` 注册
4. 在配置文件中使用

## 配置文件说明

### 模型配置

- `type`: 插件名称（必须已注册）
- `config`: 模型特定配置，传递给插件的 `create_model()` 方法

### 数据集配置

- `type`: 插件名称（必须已注册）
- `config`: 数据集特定配置，传递给插件的 `create_dataloader()` 方法

### 训练配置

- `strategy`: 训练策略插件名称
- `config`: 训练特定配置（学习率、优化器、调度器等）

## 已实现的插件

### 模型插件
- `unet`: UNet扩散模型

### 数据集插件
- `mnist`: MNIST手写数字数据集
- `cifar10`: CIFAR10图像分类数据集
- `anime`: Anime图像数据集

### 训练策略插件
- `diffusion`: 扩散模型训练策略

## 扩展性

框架设计支持：
- ✅ 热插拔：运行时加载插件
- ✅ 配置驱动：通过配置文件切换组件
- ✅ 类型安全：接口保证插件兼容性
- ✅ 易于扩展：只需实现接口并注册
