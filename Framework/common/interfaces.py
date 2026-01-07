"""
插件接口定义
定义所有插件需要实现的接口
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class IModel(ABC):
    """模型插件接口"""
    
    @abstractmethod
    def create_model(self, config: Dict[str, Any]) -> nn.Module:
        """
        创建模型实例
        
        Args:
            config: 模型配置字典
            
        Returns:
            模型实例
        """
        pass
    
    @abstractmethod
    def get_model_config(self) -> Dict[str, Any]:
        """
        获取模型配置（用于序列化和通信）
        
        Returns:
            模型配置字典
        """
        pass
    
    @abstractmethod
    def load_from_state_dict(self, model: nn.Module, state_dict: Dict[str, Any]) -> nn.Module:
        """
        从状态字典加载模型
        
        Args:
            model: 模型实例
            state_dict: 状态字典
            
        Returns:
            加载后的模型
        """
        pass


class IDataset(ABC):
    """数据集插件接口"""
    
    @abstractmethod
    def create_dataloader(self, config: Dict[str, Any]) -> DataLoader:
        """
        创建数据加载器
        
        Args:
            config: 数据集配置字典
            
        Returns:
            数据加载器
        """
        pass
    
    @abstractmethod
    def get_data_info(self) -> Dict[str, Any]:
        """
        获取数据信息（如通道数、图像大小等）
        
        Returns:
            数据信息字典
        """
        pass
    
    @abstractmethod
    def get_data_size(self) -> int:
        """
        获取数据集大小（用于分布式加权平均）
        
        Returns:
            数据集大小
        """
        pass


class ITrainingStrategy(ABC):
    """训练策略插件接口"""
    
    @abstractmethod
    def train_step(self, model: nn.Module, batch: Any, device: torch.device, 
                   config: Dict[str, Any], optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, float]:
        """
        执行一个训练步骤（包括前向传播、反向传播和参数更新）
        
        Args:
            model: 模型实例
            batch: 批次数据
            device: 训练设备
            config: 训练配置
            optimizer: 优化器实例（可选，如果提供则执行参数更新）
            
        Returns:
            包含 loss 和 metrics 的字典
        """
        pass
    
    @abstractmethod
    def create_optimizer(self, model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
        """
        创建优化器
        
        Args:
            model: 模型实例
            config: 优化器配置
            
        Returns:
            优化器实例
        """
        pass
    
    @abstractmethod
    def create_loss_fn(self, config: Dict[str, Any]):
        """
        创建损失函数
        
        Args:
            config: 损失函数配置
            
        Returns:
            损失函数（可调用对象）
        """
        pass
    
    @abstractmethod
    def create_scheduler(self, optimizer: torch.optim.Optimizer, config: Dict[str, Any]):
        """
        创建学习率调度器
        
        Args:
            optimizer: 优化器实例
            config: 调度器配置
            
        Returns:
            调度器实例（可选）
        """
        pass


class IEvaluator(ABC):
    """评估器插件接口（可选）"""
    
    @abstractmethod
    def evaluate(self, model: nn.Module, dataloader: DataLoader, 
                 device: torch.device, config: Dict[str, Any]) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            model: 模型实例
            dataloader: 评估数据加载器
            device: 设备
            config: 评估配置
            
        Returns:
            评估指标字典
        """
        pass
