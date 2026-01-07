"""
插件注册表
管理所有已注册的插件
"""
from typing import Dict, Type, Optional, Any
from .interfaces import IModel, IDataset, ITrainingStrategy, IEvaluator


class PluginRegistry:
    """插件注册表，单例模式"""
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            instance = super(PluginRegistry, cls).__new__(cls)
            instance.models: Dict[str, Type[IModel]] = {}
            instance.datasets: Dict[str, Type[IDataset]] = {}
            instance.strategies: Dict[str, Type[ITrainingStrategy]] = {}
            instance.evaluators: Dict[str, Type[IEvaluator]] = {}
            cls._instance = instance
        return cls._instance
    
    def __init__(self):
        # 单例模式下，避免重复初始化
        if not hasattr(self, '_initialized'):
            self._initialized = True
    
    def register_model(self, name: str, plugin_class: Type[IModel]):
        """注册模型插件"""
        self.models[name] = plugin_class
        print(f"[REGISTRY] 注册模型插件: {name}")
    
    def register_dataset(self, name: str, plugin_class: Type[IDataset]):
        """注册数据集插件"""
        self.datasets[name] = plugin_class
        print(f"[REGISTRY] 注册数据集插件: {name}")
    
    def register_strategy(self, name: str, plugin_class: Type[ITrainingStrategy]):
        """注册训练策略插件"""
        self.strategies[name] = plugin_class
        print(f"[REGISTRY] 注册训练策略插件: {name}")
    
    def register_evaluator(self, name: str, plugin_class: Type[IEvaluator]):
        """注册评估器插件"""
        self.evaluators[name] = plugin_class
        print(f"[REGISTRY] 注册评估器插件: {name}")
    
    def get_model(self, name: str) -> Optional[Type[IModel]]:
        """获取模型插件"""
        return self.models.get(name)
    
    def get_dataset(self, name: str) -> Optional[Type[IDataset]]:
        """获取数据集插件"""
        return self.datasets.get(name)
    
    def get_strategy(self, name: str) -> Optional[Type[ITrainingStrategy]]:
        """获取训练策略插件"""
        return self.strategies.get(name)
    
    def get_evaluator(self, name: str) -> Optional[Type[IEvaluator]]:
        """获取评估器插件"""
        return self.evaluators.get(name)
    
    def list_plugins(self) -> Dict[str, list]:
        """列出所有已注册的插件"""
        return {
            "models": list(self.models.keys()),
            "datasets": list(self.datasets.keys()),
            "strategies": list(self.strategies.keys()),
            "evaluators": list(self.evaluators.keys())
        }


# 装饰器函数，用于注册插件
def register_model(name: str):
    """模型插件注册装饰器"""
    def decorator(cls):
        registry = PluginRegistry()
        registry.register_model(name, cls)
        return cls
    return decorator


def register_dataset(name: str):
    """数据集插件注册装饰器"""
    def decorator(cls):
        registry = PluginRegistry()
        registry.register_dataset(name, cls)
        return cls
    return decorator


def register_strategy(name: str):
    """训练策略插件注册装饰器"""
    def decorator(cls):
        registry = PluginRegistry()
        registry.register_strategy(name, cls)
        return cls
    return decorator


def register_evaluator(name: str):
    """评估器插件注册装饰器"""
    def decorator(cls):
        registry = PluginRegistry()
        registry.register_evaluator(name, cls)
        return cls
    return decorator
