"""
定义插件系统的接口
所有插件都必须实现对应的接口
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List  # 导入List类型
import torch.nn as nn
from torch.utils.data import DataLoader


class IModel(ABC):
    """模型接口"""
    
    @abstractmethod
    def create_model(self, config: Dict[str, Any]) -> nn.Module:
        """创建模型实例"""
        pass
    
    @abstractmethod
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        pass
    
    @abstractmethod
    def load_from_state_dict(self, model: nn.Module, state_dict: Dict[str, Any]) -> nn.Module:
        """从状态字典加载模型"""
        pass


class IDataset(ABC):
    """数据集接口"""
    
    @abstractmethod
    def create_dataloader(self, config: Dict[str, Any], indices: Optional[List[int]] = None) -> DataLoader:
        """创建数据加载器"""
        pass
    
    @abstractmethod
    def get_data_info(self) -> Dict[str, Any]:
        """获取数据信息"""
        pass

    @abstractmethod
    def get_data_size(self) -> int:
        """获取数据集大小"""
        pass


class ITrainingStrategy(ABC):
    """训练策略接口"""
    
    @abstractmethod
    def train_step(self, model: nn.Module, batch: Any, device, 
                   config: Dict[str, Any], optimizer: Optional[Any] = None) -> Dict[str, float]:
        """执行一个训练步骤"""
        pass
    
    @abstractmethod
    def create_optimizer(self, model: nn.Module, config: Dict[str, Any]) -> nn.Module:
        """创建优化器"""
        pass
    
    @abstractmethod
    def create_loss_fn(self, config: Dict[str, Any]):
        """创建损失函数"""
        pass
    
    @abstractmethod
    def create_scheduler(self, optimizer, config: Dict[str, Any]):
        """创建学习率调度器"""
        pass


class IEvaluator(ABC):
    """评估器接口"""
    
    @abstractmethod
    def evaluate(self, model: nn.Module, dataloader, device) -> Dict[str, float]:
        """执行评估"""
        pass
    
    @abstractmethod
    def get_metrics(self) -> Dict[str, Any]:
        """获取评估指标"""
        pass
