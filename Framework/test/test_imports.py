"""
测试脚本：检查所有关键导入是否正常
"""
import sys
import os
from pathlib import Path

# 添加路径
current_file = Path(__file__).resolve()
framework_dir = current_file.parent.parent  # Framework目录
project_root = framework_dir.parent  # 项目根目录
sys.path.insert(0, str(framework_dir))
sys.path.insert(0, str(project_root))

def test_imports():
    """测试所有关键模块的导入"""
    errors = []
    
    print("=" * 60)
    print("测试插件系统导入...")
    print("=" * 60)
    
    # 测试插件系统
    try:
        from common.plugin_loader import get_plugin_loader
        from common.registry import PluginRegistry
        from common.config_loader import ConfigLoader
        from common.interfaces import IModel, IDataset, ITrainingStrategy
        print("✓ 插件系统核心模块导入成功")
    except Exception as e:
        errors.append(f"插件系统导入失败: {e}")
        print(f"✗ 插件系统导入失败: {e}")
    
    # 测试插件加载
    try:
        loader = get_plugin_loader()
        plugins = loader.registry.list_plugins()
        print(f"✓ 插件加载成功: {plugins}")
    except Exception as e:
        errors.append(f"插件加载失败: {e}")
        print(f"✗ 插件加载失败: {e}")
    
    # 测试模型插件
    try:
        from plugins.models.unet import UNetModelPlugin
        print("✓ UNet模型插件导入成功")
    except Exception as e:
        errors.append(f"UNet插件导入失败: {e}")
        print(f"✗ UNet插件导入失败: {e}")
    
    # 测试数据集插件
    try:
        from plugins.datasets.mnist import MNISTDatasetPlugin
        from plugins.datasets.cifar10 import CIFAR10DatasetPlugin
        print("✓ 数据集插件导入成功")
    except Exception as e:
        errors.append(f"数据集插件导入失败: {e}")
        print(f"✗ 数据集插件导入失败: {e}")
    
    # 测试训练策略插件
    try:
        from plugins.strategies.diffusion import DiffusionTrainingStrategy
        print("✓ 训练策略插件导入成功")
    except Exception as e:
        errors.append(f"训练策略插件导入失败: {e}")
        print(f"✗ 训练策略插件导入失败: {e}")
    
    # 测试客户端模块
    try:
        from client.plugin_manager import ClientPluginManager
        from client.training import TrainingModule
        print("✓ 客户端模块导入成功")
    except Exception as e:
        errors.append(f"客户端模块导入失败: {e}")
        print(f"✗ 客户端模块导入失败: {e}")
    
    # 测试服务器模块
    try:
        from server.plugin_manager import ServerPluginManager
        print("✓ 服务器模块导入成功")
    except Exception as e:
        errors.append(f"服务器模块导入失败: {e}")
        print(f"✗ 服务器模块导入失败: {e}")
    
    # 测试配置加载
    try:
        import yaml
        config_path = os.path.join("config", "config.yaml")
        if os.path.exists(config_path):
            config = ConfigLoader.load_from_file(config_path)
            print(f"✓ 配置文件加载成功: {config_path}")
        else:
            print(f"⚠ 配置文件不存在: {config_path}")
    except Exception as e:
        errors.append(f"配置加载失败: {e}")
        print(f"✗ 配置加载失败: {e}")
    
    print("=" * 60)
    if errors:
        print(f"发现 {len(errors)} 个错误:")
        for error in errors:
            print(f"  - {error}")
        return False
    else:
        print("✓ 所有测试通过！")
        return True

if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)
