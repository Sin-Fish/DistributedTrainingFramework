"""
VGG9分类模型插件
用于图像分类任务
"""
# 导入接口和注册器
try:
    from Framework.common.interfaces import IModel
    from Framework.common.registry import register_model
except ImportError:
    from common.interfaces import IModel
    from common.registry import register_model

import torch
import torch.nn as nn
from typing import Dict, Any


class VGG9(nn.Module):
    """VGG9分类模型"""
    def __init__(self, in_channels=1, num_classes=10):
        super(VGG9, self).__init__()
        
        # 特征提取层
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def get_state_dict(self):
        """获取可序列化的状态字典"""
        state_dict = {}
        for k, v in self.state_dict().items():
            if isinstance(v, torch.Tensor):
                state_dict[k] = v.cpu().numpy()
            else:
                state_dict[k] = v
        return state_dict
    
    def load_state_dict(self, state_dict):
        """加载状态字典"""
        new_dict = {}
        for k, v in state_dict.items():
            if isinstance(v, (list, tuple)) or (hasattr(v, 'shape') and hasattr(v, 'dtype')):
                # 是numpy数组或类似结构
                new_dict[k] = torch.tensor(v)
            else:
                new_dict[k] = v
        super().load_state_dict(new_dict, strict=False)


@register_model("vgg9")
class VGG9ModelPlugin(IModel):
    """VGG9模型插件"""
    
    def create_model(self, config: Dict[str, Any]) -> nn.Module:
        """创建VGG9模型实例"""
        in_channels = config.get("in_channels", 1)  # MNIST为1，CIFAR10为3
        num_classes = config.get("num_classes", 10)  # MNIST和CIFAR10都是10类
        
        return VGG9(
            in_channels=in_channels,
            num_classes=num_classes
        )
    
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        return {
            "type": "vgg9",
            "in_channels": 1,
            "num_classes": 10
        }
    
    def load_from_state_dict(self, model: nn.Module, state_dict: Dict[str, Any]) -> nn.Module:
        """从状态字典加载模型"""
        import torch
        import numpy as np
        
        # 将状态字典中的列表/数组转换为tensor
        processed_dict = {}
        for k, v in state_dict.items():
            if isinstance(v, (list, tuple)):
                # 列表或元组，转换为tensor
                processed_dict[k] = torch.tensor(v)
            elif isinstance(v, np.ndarray):
                # numpy数组，转换为tensor
                processed_dict[k] = torch.from_numpy(v)
            elif isinstance(v, torch.Tensor):
                # 已经是tensor
                processed_dict[k] = v
            else:
                # 其他类型，尝试转换
                try:
                    processed_dict[k] = torch.tensor(v)
                except:
                    processed_dict[k] = v
        
        # VGG9 的 load_state_dict 方法不支持 strict 参数，直接调用
        try:
            model.load_state_dict(processed_dict)
        except Exception as e:
            print(f"[VGG9] 警告: 加载状态字典时出现不匹配: {e}")
            # 尝试部分加载
            model_dict = model.state_dict()
            pretrained_dict = {}
            for k, v in processed_dict.items():
                if k in model_dict:
                    # 确保 v 是 tensor
                    if not isinstance(v, torch.Tensor):
                        v = torch.tensor(v)
                    # 比较形状
                    if model_dict[k].shape == v.shape:
                        pretrained_dict[k] = v
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
        return model
