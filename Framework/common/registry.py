"""
插件注册表
管理所有已注册的插件
"""
import sys
from typing import Dict, Type, Optional, Any
from .interfaces import IModel, IDataset, ITrainingStrategy, IEvaluator


def _get_registry_storage():
    """获取全局注册表存储字典，确保跨模块共享"""
    # 使用 sys.modules 的 __builtin__ 模块来存储全局字典
    # 这样可以确保无论从哪个路径导入，都使用同一个存储
    builtin_module = sys.modules.get('__builtin__', sys.modules.get('builtins'))
    storage_key = '__plugin_registry_instances__'
    
    if not hasattr(builtin_module, storage_key):
        setattr(builtin_module, storage_key, {})
    
    return getattr(builtin_module, storage_key)


class PluginRegistry:
    """插件注册表，真正的跨模块单例模式"""
    _singleton_key = 'PluginRegistry'
    
    def __new__(cls):
        # 使用全局存储字典来确保跨模块共享
        storage = _get_registry_storage()
        if cls._singleton_key not in storage:
            instance = super(PluginRegistry, cls).__new__(cls)
            storage[cls._singleton_key] = instance
        return storage[cls._singleton_key]
    
    @classmethod
    def get_instance(cls):
        """获取单例实例（推荐使用此方法）"""
        return cls()
    
    def __init__(self):
        # 检查是否已经初始化过（通过检查是否有 models 属性）
        if hasattr(self, 'models'):
            return
        
        # 初始化注册表
        self.models: Dict[str, Type[IModel]] = {}
        self.datasets: Dict[str, Type[IDataset]] = {}
        self.strategies: Dict[str, Type[ITrainingStrategy]] = {}
        self.evaluators: Dict[str, Type[IEvaluator]] = {}
    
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


# 模块级的注册表实例，使用 get_instance() 确保跨模块单例
_global_registry = PluginRegistry.get_instance()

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