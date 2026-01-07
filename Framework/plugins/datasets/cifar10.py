"""
CIFAR10数据集插件
"""
import sys
import os
from pathlib import Path

# 设置导入路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

# 导入接口和注册器
try:
    from Framework.common.interfaces import IDataset
    from Framework.common.registry import register_dataset
except ImportError:
    from common.interfaces import IDataset
    from common.registry import register_dataset

from typing import Dict, Any
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


@register_dataset("cifar10")
class CIFAR10DatasetPlugin(IDataset):
    """CIFAR10数据集插件"""
    
    def __init__(self):
        self.dataloader: DataLoader = None
        self.channels = 3
        self.image_size = 32
    
    def create_dataloader(self, config: Dict[str, Any]) -> DataLoader:
        """创建CIFAR10数据加载器"""
        root = config.get("root", "./data")
        batch_size = config.get("batch_size", 256)
        image_size = config.get("image_size", 32)
        self.image_size = image_size
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((image_size, image_size)),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        dataset = datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        return self.dataloader
    
    def get_data_info(self) -> Dict[str, Any]:
        """获取数据信息"""
        return {
            "channels": self.channels,
            "image_size": self.image_size,
            "dataset_type": "image"
        }
    
    def get_data_size(self) -> int:
        """获取数据集大小"""
        if self.dataloader:
            return len(self.dataloader.dataset)
        return 0
