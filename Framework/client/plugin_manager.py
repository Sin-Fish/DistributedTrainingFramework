"""
客户端插件管理器
负责在客户端加载和使用插件
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Optional, List
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F

import sys
import os
from pathlib import Path

# 设置导入路径
current_file = Path(__file__).resolve()
framework_dir = current_file.parent.parent
project_root = framework_dir.parent
sys.path.insert(0, str(framework_dir))
sys.path.insert(0, str(project_root))

try:
    from Framework.common.plugin_loader import get_plugin_loader
    from Framework.common.registry import PluginRegistry
    from Framework.common.config_loader import ConfigLoader
except ImportError:
    from common.plugin_loader import get_plugin_loader
    from common.registry import PluginRegistry
    from common.config_loader import ConfigLoader


class LocalShardDataset(Dataset):
    """
    本地数据分片数据集
    用于从服务器下载的数据分片文件加载数据
    """
    def __init__(self, data_items):
        self.data_items = data_items
    
    def __len__(self):
        return len(self.data_items)
    
    def __getitem__(self, idx):
        item = self.data_items[idx]
        if isinstance(item, tuple):
            image, label = item
            # 转换为tensor
            if isinstance(image, np.ndarray):
                image = torch.from_numpy(image).float()
            if isinstance(label, np.ndarray):
                label = torch.from_numpy(label).long() if label.dtype == np.int64 else label.item()
            return image, label
        else:
            if isinstance(item, np.ndarray):
                return torch.from_numpy(item).float()
            return item


class LocalTensorPackDataset(Dataset):
    """
    连续数组打包的分片数据集（推荐）
    - images: uint8 numpy array
      - MNIST: [N, H, W]
      - CIFAR10: [N, H, W, C]
    - labels: int64 numpy array [N]
    在 __getitem__ 中做 tensor 化、resize、normalize，避免把 float32 全量常驻内存。
    """
    def __init__(self, images: np.ndarray, labels: Optional[np.ndarray], config: Dict[str, Any], data_info: Dict[str, Any]):
        self.images = images
        self.labels = labels
        self.config = config or {}
        self.data_info = data_info or {}
        self.image_size = int(self.config.get("image_size", 32))
        self.channels = int(self.data_info.get("channels", 1))
        # 检查数据是否已经预处理
        self.is_preprocessed = self.data_info.get("preprocessed", False)

    def __len__(self):
        return int(self.images.shape[0])

    def __getitem__(self, idx):
        # 直接从numpy数组切片（numpy的fancy indexing很快）
        img = self.images[idx]
        
        if self.is_preprocessed:
            # 数据已经预处理（resize + normalize），直接转换为tensor即可
            # img 已经是float32，且已经normalize到[-1, 1]
            # 使用torch.from_numpy创建tensor（对于预处理好的数据，直接使用即可）
            # 注意：torch.from_numpy会创建共享内存的tensor，如果需要复制可以使用.clone()
            if img.ndim == 2:
                # MNIST: [H, W] -> [1, H, W]
                x = torch.from_numpy(img.copy()).unsqueeze(0)  # copy()避免共享内存问题
            elif img.ndim == 3:
                # CIFAR10: [H, W, C] -> [C, H, W]
                x = torch.from_numpy(img.copy()).permute(2, 0, 1)
            else:
                raise ValueError(f"Unsupported image ndim: {img.ndim}")
        else:
            # 向后兼容：如果数据未预处理，进行实时处理（较慢）
            # 转换为tensor并normalize
            if img.ndim == 2:
                x = torch.from_numpy(img).unsqueeze(0).float().div(255.0)
            elif img.ndim == 3:
                x = torch.from_numpy(img).permute(2, 0, 1).float().div(255.0)
            else:
                raise ValueError(f"Unsupported image ndim: {img.ndim}")
            
            # resize（如果需要）
            if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
                x = F.interpolate(
                    x.unsqueeze(0), 
                    size=(self.image_size, self.image_size), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
            
            # normalize to [-1, 1]
            x = (x - 0.5) / 0.5
        
        if self.labels is None:
            return x
        y = int(self.labels[idx])
        return x, y


class ClientPluginManager:
    """客户端插件管理器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化插件管理器
        
        Args:
            config: 完整配置字典
        """
        # 确保插件已加载
        get_plugin_loader()
        self.registry = PluginRegistry()
        self.config = config
        
        # 缓存的实例
        self.model_instance = None
        self.dataset_instance = None
        self.model = None
        self.dataloader = None
    
    def create_model(self) -> nn.Module:
        """
        创建模型实例
        
        Returns:
            模型实例
        """
        model_config = ConfigLoader.get_model_config(self.config)
        model_type = model_config.get("type", "unet")
        
        # 获取模型插件
        model_class = self.registry.get_model(model_type)
        if model_class is None:
            raise ValueError(f"未找到模型插件: {model_type}")
        
        # 创建模型插件实例
        self.model_instance = model_class()
        
        # 创建模型
        model_config_dict = model_config.get("config", {})
        self.model = self.model_instance.create_model(model_config_dict)
        
        print(f"[PLUGIN_MANAGER] 已创建模型: {model_type}")
        return self.model
    
    def create_dataloader(self, indices: Optional[List[int]] = None, local_shard_path: Optional[str] = None) -> DataLoader:
        """
        创建数据加载器
        
        Args:
            indices: 可选的数据索引列表，用于数据分片（如果local_shard_path为None）
            local_shard_path: 本地数据分片文件路径（优先使用）
            
        Returns:
            数据加载器
        """
        dataset_config = ConfigLoader.get_dataset_config(self.config)
        dataset_type = dataset_config.get("type", "mnist")
        
        # 如果提供了本地分片文件路径，从文件加载
        if local_shard_path:
            return self._create_dataloader_from_shard(local_shard_path, dataset_config.get("config", {}))
        
        # 否则使用索引模式（会加载完整数据集，然后取子集）
        dataset_class = self.registry.get_dataset(dataset_type)
        if dataset_class is None:
            raise ValueError(f"未找到数据集插件: {dataset_type}")
        
        # 创建数据集插件实例
        self.dataset_instance = dataset_class()
        
        # 创建数据加载器（如果提供了索引，使用数据分片）
        dataset_config_dict = dataset_config.get("config", {})
        self.dataloader = self.dataset_instance.create_dataloader(dataset_config_dict, indices=indices)
        
        if indices:
            print(f"[PLUGIN_MANAGER] 已创建数据加载器: {dataset_type} (使用数据分片: {len(indices)} 个样本)")
        else:
            print(f"[PLUGIN_MANAGER] 已创建数据加载器: {dataset_type}")
        return self.dataloader
    
    def _create_dataloader_from_shard(self, shard_path: str, config: Dict[str, Any]) -> DataLoader:
        """
        从本地分片文件创建数据加载器
        
        Args:
            shard_path: 本地分片文件路径
            config: 数据集配置
            
        Returns:
            数据加载器
        """
        import pickle
        import platform
        
        # 加载分片文件
        print(f"[PLUGIN_MANAGER] 从本地分片文件加载数据: {shard_path}")
        with open(shard_path, 'rb') as f:
            shard_data = pickle.load(f)

        shard_format = shard_data.get("format", "sample_list_v1") if isinstance(shard_data, dict) else "sample_list_v1"
        data_info = shard_data.get("data_info", {}) if isinstance(shard_data, dict) else {}

        if shard_format == "tensor_pack_v1":
            # 提取数据并立即删除shard_data以释放内存
            images = shard_data.get("images")
            labels = shard_data.get("labels")
            if images is None:
                raise ValueError("tensor_pack_v1 分片缺少 images")
            
            # 检查是否需要resize（在加载时批量处理，避免在__getitem__中逐个处理）
            target_size = config.get("image_size", 32)
            original_shape = images.shape
            need_resize = False
            
            if len(original_shape) == 3:  # MNIST: [N, H, W]
                if original_shape[1] != target_size or original_shape[2] != target_size:
                    need_resize = True
            elif len(original_shape) == 4:  # CIFAR10: [N, H, W, C]
                if original_shape[1] != target_size or original_shape[2] != target_size:
                    need_resize = True
            
            # 批量预处理：resize + normalize，存储为float32，避免在__getitem__中逐个处理
            print(f"[PLUGIN_MANAGER] 批量预处理数据（resize + normalize）...")
            import torch
            
            # 转换为torch tensor进行批量处理
            if len(original_shape) == 3:
                # MNIST: [N, H, W] -> [N, 1, H, W] -> resize -> normalize -> [N, 1, target_size, target_size]
                images_tensor = torch.from_numpy(images).unsqueeze(1).float()  # [N, 1, H, W]
                
                # resize（如果需要）
                if need_resize:
                    images_tensor = F.interpolate(
                        images_tensor, 
                        size=(target_size, target_size), 
                        mode='bilinear', 
                        align_corners=False
                    )  # [N, 1, target_size, target_size]
                
                # 批量normalize: /255.0 -> (x - 0.5) / 0.5
                images_tensor = images_tensor.div(255.0)  # [0, 1]
                images_tensor = images_tensor.sub(0.5).div(0.5)  # [-1, 1]
                
                # 存储为float32 numpy数组（已经是预处理好的格式）
                images = images_tensor.squeeze(1).numpy()  # [N, target_size, target_size]
                del images_tensor
            else:
                # CIFAR10: [N, H, W, C] -> [N, C, H, W] -> resize -> normalize -> [N, C, target_size, target_size]
                images_tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float()  # [N, C, H, W]
                
                # resize（如果需要）
                if need_resize:
                    images_tensor = F.interpolate(
                        images_tensor, 
                        size=(target_size, target_size), 
                        mode='bilinear', 
                        align_corners=False
                    )  # [N, C, target_size, target_size]
                
                # 批量normalize
                images_tensor = images_tensor.div(255.0)  # [0, 1]
                images_tensor = images_tensor.sub(0.5).div(0.5)  # [-1, 1]
                
                # 存储为float32 numpy数组（已经是预处理好的格式）
                images = images_tensor.permute(0, 2, 3, 1).numpy()  # [N, target_size, target_size, C]
                del images_tensor
            
            # 标记数据已经预处理
            data_info["preprocessed"] = True
            data_info["dtype"] = "float32"
            print(f"[PLUGIN_MANAGER] ✓ 批量预处理完成（数据已resize和normalize）")
            
            # 确保images和labels是numpy数组的引用，而不是复制
            # 然后删除shard_data字典以释放内存
            del shard_data
            
            local_dataset = LocalTensorPackDataset(images=images, labels=labels, config=config, data_info=data_info)
            print(f"[PLUGIN_MANAGER] 分片格式: tensor_pack_v1 (images shape={getattr(images, 'shape', None)})")
            sample_count = int(getattr(images, "shape", [0])[0] or 0)
        else:
            # 兼容旧格式：逐样本 list
            data_items = shard_data["data"]
            # 删除shard_data以释放内存
            del shard_data
            
            local_dataset = LocalShardDataset(data_items)
            print(f"[PLUGIN_MANAGER] 分片格式: sample_list_v1 (items={len(data_items)})")
            sample_count = len(data_items)
        
        # 创建数据加载器
        batch_size = config.get("batch_size", 256)
        num_workers = config.get("num_workers", 4)
        
        # Windows 上使用多进程 DataLoader 可能有问题，设置 num_workers=0
        if platform.system() == "Windows":
            num_workers = 0
            print(f"[PLUGIN_MANAGER] Windows系统，使用单进程数据加载 (num_workers=0)")
        
        self.dataloader = DataLoader(
            local_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False,  # 禁用pin_memory以节省内存（Windows上通常不需要）
            persistent_workers=False  # 禁用持久化worker以节省内存
        )
        
        print(f"[PLUGIN_MANAGER] ✓ 已从本地分片文件创建数据加载器: {sample_count} 个样本")
        
        # 估算数据内存占用（用于调试）
        if shard_format == "tensor_pack_v1":
            # uint8数组的内存占用
            images_mb = images.nbytes / (1024 * 1024)
            labels_mb = labels.nbytes / (1024 * 1024) if labels is not None else 0
            print(f"[PLUGIN_MANAGER]   数据内存: {images_mb:.2f} MB (images) + {labels_mb:.2f} MB (labels) = {images_mb + labels_mb:.2f} MB")
        
        return self.dataloader
    
    def get_data_info(self) -> Dict[str, Any]:
        """获取数据信息"""
        if self.dataset_instance is None:
            raise RuntimeError("数据集未初始化")
        return self.dataset_instance.get_data_info()
    
    def get_data_size(self) -> int:
        """获取数据集大小"""
        if self.dataset_instance is None:
            raise RuntimeError("数据集未初始化")
        return self.dataset_instance.get_data_size()
    
    def get_model_state_dict(self) -> Dict[str, Any]:
        """获取模型状态字典"""
        if self.model is None:
            raise RuntimeError("模型未初始化")
        return self.model.state_dict()
    
    def load_model_from_state_dict(self, state_dict: Dict[str, Any]):
        """从状态字典加载模型"""
        if self.model_instance is None or self.model is None:
            raise RuntimeError("模型未初始化")
        self.model = self.model_instance.load_from_state_dict(self.model, state_dict)
