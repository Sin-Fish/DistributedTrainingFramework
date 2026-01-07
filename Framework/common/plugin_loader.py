"""
插件加载器
自动发现并加载所有插件
"""
import os
import sys
import importlib
from pathlib import Path
from typing import Dict, Any

# 导入全局注册表实例
from .registry import PluginRegistry, _global_registry


def _setup_paths():
    """设置导入路径"""
    current_file = Path(__file__).resolve()
    framework_dir = current_file.parent.parent
    project_root = framework_dir.parent
    
    paths = [str(framework_dir), str(project_root)]
    for path in paths:
        if path not in sys.path:
            sys.path.insert(0, path)


class PluginLoader:
    """插件加载器，负责自动发现和加载插件"""
    
    def __init__(self):
        # 在构造函数中设置路径，确保路径已设置
        _setup_paths()
        # 使用全局注册表实例，而不是创建新的
        self.registry = _global_registry
        self.loaded = False
    
    def load_all_plugins(self, plugin_base_path: str = None):
        """
        加载所有插件
        
        Args:
            plugin_base_path: 插件基础路径，默认为 Framework/plugins
        """
        if self.loaded:
            return
        
        if plugin_base_path is None:
            # 获取当前文件的目录
            current_dir = Path(__file__).parent.parent
            plugin_base_path = current_dir / "plugins"
        else:
            plugin_base_path = Path(plugin_base_path)
        
        # 加载模型插件
        self._load_plugins_from_directory(plugin_base_path / "models", "models")
        
        # 加载数据集插件
        self._load_plugins_from_directory(plugin_base_path / "datasets", "datasets")
        
        # 加载训练策略插件
        self._load_plugins_from_directory(plugin_base_path / "strategies", "strategies")
        
        # 加载评估器插件（如果存在）
        evaluators_path = plugin_base_path / "evaluators"
        if evaluators_path.exists():
            self._load_plugins_from_directory(evaluators_path, "evaluators")
        
        self.loaded = True
        print(f"[PLUGIN_LOADER] 插件加载完成: {self.registry.list_plugins()}")
    
    def _load_plugins_from_directory(self, directory: Path, plugin_type: str):
        """从目录加载插件"""
        if not directory.exists():
            print(f"[PLUGIN_LOADER] 警告: 插件目录不存在: {directory}")
            return
        
        # 确保路径已设置
        _setup_paths()
        
        # 遍历目录中的所有Python文件
        for file_path in directory.glob("*.py"):
            if file_path.name == "__init__.py":
                continue
            
            try:
                # 导入模块以触发装饰器
                # 使用 importlib 来确保模块被正确加载
                relative_path = file_path.relative_to(Path(__file__).parent.parent.parent)
                module_path = ".".join(relative_path.with_suffix("").parts)
                
                # 尝试直接导入模块
                try:
                    importlib.import_module(module_path)
                    print(f"[PLUGIN_LOADER] 已加载插件模块: {module_path}")
                except ImportError:
                    # 如果直接导入失败，尝试Framework.plugins路径
                    framework_module_path = f"Framework.plugins.{plugin_type}.{file_path.stem}"
                    try:
                        importlib.import_module(framework_module_path)
                        print(f"[PLUGIN_LOADER] 已加载插件模块: {framework_module_path}")
                    except ImportError:
                        # 如果都失败了，打印错误
                        print(f"[PLUGIN_LOADER] 无法导入插件模块: {module_path} 或 {framework_module_path}")
                
            except Exception as e:
                print(f"[PLUGIN_LOADER] 加载插件失败 {file_path}: {e}")
                import traceback
                traceback.print_exc()


# 全局插件加载器实例
_plugin_loader = None

def get_plugin_loader() -> PluginLoader:
    """获取全局插件加载器实例"""
    global _plugin_loader
    if _plugin_loader is None:
        _plugin_loader = PluginLoader()
        _plugin_loader.load_all_plugins()
    return _plugin_loader