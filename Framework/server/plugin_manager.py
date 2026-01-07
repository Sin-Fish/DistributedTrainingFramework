"""
服务器插件管理器
负责在服务器端加载和使用插件进行模型聚合
"""
import torch
import torch.nn as nn
from typing import Dict, Any, Optional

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


class ServerPluginManager:
    """服务器插件管理器"""
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化插件管理器
        
        Args:
            config: 完整配置字典
        """
        # 确保插件已加载
        get_plugin_loader()
        self.registry = PluginRegistry()
        self.config = config or {}
        
        # 全局模型
        self.global_model: Optional[nn.Module] = None
        self.model_instance = None
    
    def create_global_model(self, config: Dict[str, Any] = None) -> nn.Module:
        """
        创建全局模型实例
        
        Args:
            config: 配置字典（如果为None，使用self.config）
            
        Returns:
            模型实例
        """
        if config is None:
            config = self.config
        
        model_config = ConfigLoader.get_model_config(config)
        model_type = model_config.get("type", "unet")
        
        # 获取模型插件
        model_class = self.registry.get_model(model_type)
        if model_class is None:
            raise ValueError(f"未找到模型插件: {model_type}")
        
        # 创建模型插件实例
        self.model_instance = model_class()
        
        # 创建模型
        model_config_dict = model_config.get("config", {})
        self.global_model = self.model_instance.create_model(model_config_dict)
        
        print(f"[SERVER PLUGIN_MANAGER] 已创建全局模型: {model_type}")
        return self.global_model
    
    def aggregate_models(self, model_updates: list, config: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        聚合多个模型更新（加权平均）
        
        Args:
            model_updates: 模型更新列表，每个元素包含：
                - client_id: 客户端ID
                - model_state_dict: 模型状态字典
                - data_size: 数据量（用于加权）
                - metadata: 元数据
            config: 配置字典
            
        Returns:
            聚合后的模型状态字典
        """
        if len(model_updates) == 0:
            raise ValueError("模型更新列表为空")
        
        if config is None:
            config = self.config
        
        model_config = ConfigLoader.get_model_config(config)
        model_type = model_config.get("type", "unet")
        
        # 获取模型插件
        model_class = self.registry.get_model(model_type)
        if model_class is None:
            raise ValueError(f"未找到模型插件: {model_type}")
        
        # 如果全局模型不存在，创建一个临时模型用于聚合
        if self.global_model is None:
            self.create_global_model(config)
        
        # 获取第一个更新的模型状态作为基准
        base_state = model_updates[0]["model_state_dict"]
        
        # 计算加权平均
        avg_state = {}
        total_weight = 0
        
        for key in base_state:
            weighted_sum = None
            
            for update in model_updates:
                weight = update["data_size"]
                state_dict = update["model_state_dict"]
                
                if key in state_dict:
                    # 转换为tensor
                    if isinstance(state_dict[key], (list, tuple)):
                        value = torch.tensor(state_dict[key])
                    elif isinstance(state_dict[key], torch.Tensor):
                        value = state_dict[key]
                    else:
                        # numpy数组或其他类型
                        import numpy as np
                        if isinstance(state_dict[key], np.ndarray):
                            value = torch.from_numpy(state_dict[key])
                        else:
                            value = torch.tensor(state_dict[key])
                    
                    if weighted_sum is None:
                        weighted_sum = value * weight
                    else:
                        weighted_sum += value * weight
                    
                    total_weight += weight
            
            if weighted_sum is not None:
                avg_state[key] = (weighted_sum / total_weight).cpu().numpy().tolist()
        
        # 更新全局模型
        self.model_instance.load_from_state_dict(self.global_model, avg_state)
        
        return avg_state
    
    def get_global_model(self) -> Optional[nn.Module]:
        """获取全局模型"""
        return self.global_model
    
    def set_global_model(self, model: nn.Module):
        """设置全局模型"""
        self.global_model = model
