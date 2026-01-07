"""
插件注册表
管理所有已注册的插件
"""
from typing import Dict, Type, Optional, Any
from .interfaces import IModel, IDataset, ITrainingStrategy, IEvaluator


class PluginRegistry:
    """插件注册表，单例模式"""
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(PluginRegistry, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        # 使用特殊标志确保只初始化一次
        if not PluginRegistry._initialized:
            self.models: Dict[str, Type[IModel]] = {}
            self.datasets: Dict[str, Type[IDataset]] = {}
            self.strategies: Dict[str, Type[ITrainingStrategy]] = {}
            self.evaluators: Dict[str, Type[IEvaluator]] = {}
            PluginRegistry._initialized = True
    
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


# 模块级的注册表实例，确保装饰器使用同一实例
_global_registry = PluginRegistry()

# 装饰器函数，用于注册插件
def register_model(name: str):
    """模型插件注册装饰器"""
    def decorator(cls):
        # 使用模块级的全局实例，而不是创建新实例
        _global_registry.register_model(name, cls)
        return cls
    return decorator


def register_dataset(name: str):
    """数据集插件注册装饰器"""
    def decorator(cls):
        # 使用模块级的全局实例，而不是创建新实例
        _global_registry.register_dataset(name, cls)
        return cls
    return decorator


def register_strategy(name: str):
    """训练策略插件注册装饰器"""
    def decorator(cls):
        # 使用模块级的全局实例，而不是创建新实例
        _global_registry.register_strategy(name, cls)
        return cls
    return decorator


def register_evaluator(name: str):
    """评估器插件注册装饰器"""
    def decorator(cls):
        # 使用模块级的全局实例，而不是创建新实例
        _global_registry.register_evaluator(name, cls)
        return cls
    return decorator