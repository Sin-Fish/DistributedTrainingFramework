# 插件系统开发指南

## 架构概述

本框架采用插件化设计，通过接口抽象实现模型、数据集和训练策略的可插拔。

## 核心组件

### 1. 接口定义 (`common/interfaces.py`)

定义了所有插件必须实现的接口：
- `IModel`: 模型插件接口
- `IDataset`: 数据集插件接口
- `ITrainingStrategy`: 训练策略插件接口
- `IEvaluator`: 评估器插件接口（可选）

### 2. 插件注册表 (`common/registry.py`)

管理所有已注册的插件，支持通过装饰器注册：
- `@register_model(name)`
- `@register_dataset(name)`
- `@register_strategy(name)`
- `@register_evaluator(name)`

### 3. 插件加载器 (`common/plugin_loader.py`)

自动扫描和加载 `plugins/` 目录下的所有插件。

## 创建新插件的步骤

### 示例：创建 ResNet 模型插件

1. **创建插件文件** (`plugins/models/resnet.py`):

```python
import sys
import os
from pathlib import Path

# 添加Framework目录到路径
framework_dir = Path(__file__).parent.parent.parent
if str(framework_dir) not in sys.path:
    sys.path.insert(0, str(framework_dir))

import torch
import torch.nn as nn
from typing import Dict, Any
from Framework.common.interfaces import IModel
from Framework.common.registry import register_model


@register_model("resnet")
class ResNetModelPlugin(IModel):
    """ResNet模型插件"""
    
    def create_model(self, config: Dict[str, Any]) -> nn.Module:
        """创建ResNet模型"""
        from torchvision.models import resnet18
        
        num_classes = config.get("num_classes", 10)
        pretrained = config.get("pretrained", False)
        
        model = resnet18(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        
        return model
    
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        return {
            "type": "resnet",
            "num_classes": 10,
            "pretrained": False
        }
    
    def load_from_state_dict(self, model: nn.Module, state_dict: Dict[str, Any]) -> nn.Module:
        """从状态字典加载模型"""
        model.load_state_dict(state_dict)
        return model
```

2. **在 `plugins/models/__init__.py` 中导入**:

```python
try:
    from . import unet
    from . import resnet  # 添加这一行
except ImportError as e:
    print(f"[PLUGINS MODELS] 警告: 导入模型插件时出错: {e}")
```

3. **在配置文件中使用**:

```yaml
model:
  type: "resnet"
  config:
    num_classes: 10
    pretrained: False
```

## 接口详细说明

### IModel 接口

```python
class IModel(ABC):
    @abstractmethod
    def create_model(self, config: Dict[str, Any]) -> nn.Module:
        """创建模型实例"""
        pass
    
    @abstractmethod
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型配置（用于序列化）"""
        pass
    
    @abstractmethod
    def load_from_state_dict(self, model: nn.Module, state_dict: Dict[str, Any]) -> nn.Module:
        """从状态字典加载模型"""
        pass
```

### IDataset 接口

```python
class IDataset(ABC):
    @abstractmethod
    def create_dataloader(self, config: Dict[str, Any]) -> DataLoader:
        """创建数据加载器"""
        pass
    
    @abstractmethod
    def get_data_info(self) -> Dict[str, Any]:
        """获取数据信息（如通道数、图像大小等）"""
        pass
    
    @abstractmethod
    def get_data_size(self) -> int:
        """获取数据集大小（用于分布式加权平均）"""
        pass
```

### ITrainingStrategy 接口

```python
class ITrainingStrategy(ABC):
    @abstractmethod
    def train_step(self, model: nn.Module, batch: Any, device: torch.device, 
                   config: Dict[str, Any], optimizer: torch.optim.Optimizer = None) -> Dict[str, Any]:
        """执行一个训练步骤"""
        pass
    
    @abstractmethod
    def create_optimizer(self, model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
        """创建优化器"""
        pass
    
    @abstractmethod
    def create_loss_fn(self, config: Dict[str, Any]) -> Callable:
        """创建损失函数"""
        pass
    
    @abstractmethod
    def create_scheduler(self, optimizer: torch.optim.Optimizer, config: Dict[str, Any]):
        """创建学习率调度器"""
        pass
```

## 注意事项

1. **路径处理**: 所有插件文件需要在文件开头添加路径处理代码，确保能正确导入 `Framework.common` 模块。

2. **注册顺序**: 插件在导入时自动注册，确保在 `plugins/*/__init__.py` 中导入插件模块。

3. **配置兼容性**: 确保插件能处理配置缺失的情况，提供合理的默认值。

4. **错误处理**: 插件应该提供清晰的错误信息，方便调试。

5. **状态管理**: 如果插件需要维护状态（如训练策略的扩散参数），应在插件类实例中保存。

## 测试插件

创建一个简单的测试脚本：

```python
import sys
import os
sys.path.insert(0, "Framework")

from Framework.common.plugin_loader import get_plugin_loader
from Framework.common.registry import PluginRegistry

# 加载插件
get_plugin_loader()

# 获取插件
registry = PluginRegistry()
model_class = registry.get_model("resnet")

if model_class:
    plugin = model_class()
    model = plugin.create_model({"num_classes": 10})
    print(f"模型创建成功: {type(model)}")
else:
    print("插件未找到")
```
