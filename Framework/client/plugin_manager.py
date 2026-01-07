"""
客户端插件管理器
负责在客户端加载和使用插件
"""
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List
from torch.utils.data import DataLoader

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
    
    def create_dataloader(self, indices: Optional[List[int]] = None) -> DataLoader:
        """
        创建数据加载器
        
        Args:
            indices: 可选的数据索引列表，用于数据分片
            
        Returns:
            数据加载器
        """
        dataset_config = ConfigLoader.get_dataset_config(self.config)
        dataset_type = dataset_config.get("type", "mnist")
        
        # 获取数据集插件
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
