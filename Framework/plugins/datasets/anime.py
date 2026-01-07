"""
Anime数据集插件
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

from typing import Dict, Any, Optional, List
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class AnimeDataset(datasets.VisionDataset):
    """自定义Anime数据集类"""
    def __init__(self, root, transform=None):
        super().__init__(root, transform=transform)
        self.files = [os.path.join(root, f) for f in os.listdir(root) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
    def __getitem__(self, index):
        img_path = self.files[index]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, 0 
    
    def __len__(self):
        return len(self.files)


@register_dataset("anime")
class AnimeDatasetPlugin(IDataset):
    """Anime数据集插件"""
    
    def __init__(self):
        self.dataloader: DataLoader = None
        self.channels = 3
        self.image_size = 64
    
    def create_dataloader(self, config: Dict[str, Any], indices: Optional[List[int]] = None) -> DataLoader:
        """
        创建Anime数据加载器
        
        Args:
            config: 数据集配置字典
            indices: 可选的数据索引列表，用于数据分片
        """
        root = config.get("root", "./data/anime")
        batch_size = config.get("batch_size", 64)
        image_size = config.get("image_size", 64)
        num_workers = config.get("num_workers", 4)
        self.image_size = image_size
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((image_size, image_size)),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        # 创建完整数据集
        full_dataset = AnimeDataset(root=root, transform=transform)
        
        # 如果提供了索引，创建子集
        if indices is not None:
            dataset = Subset(full_dataset, indices)
            print(f"[ANIME] 使用数据分片: {len(indices)}/{len(full_dataset)} 个样本")
        else:
            dataset = full_dataset
        
        self.dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=num_workers
        )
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
