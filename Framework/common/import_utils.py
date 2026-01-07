"""
导入工具 - 统一处理插件导入路径问题
"""
import sys
import os
from pathlib import Path


def setup_import_paths():
    """
    设置导入路径，确保能够导入 Framework 模块
    返回 Framework 目录和项目根目录
    """
    # 获取当前文件的绝对路径
    current_file = Path(__file__).resolve()
    
    # Framework 目录 (common/ 的父目录)
    framework_dir = current_file.parent.parent
    
    # 项目根目录 (Framework/ 的父目录)
    project_root = framework_dir.parent
    
    # 添加到 sys.path (如果不存在)
    paths_to_add = [
        str(framework_dir),   # Framework/
        str(project_root),    # DistributedTrainingFramework/
    ]
    
    for path in paths_to_add:
        if path not in sys.path:
            sys.path.insert(0, path)
    
    return framework_dir, project_root


def safe_import(module_name: str, fallback_names: list = None):
    """
    安全导入模块，尝试多种导入方式
    
    Args:
        module_name: 首选模块名 (如 "Framework.common.interfaces")
        fallback_names: 备选模块名列表 (如 ["common.interfaces"])
    
    Returns:
        导入的模块
    """
    if fallback_names is None:
        fallback_names = []
    
    # 确保路径已设置
    setup_import_paths()
    
    # 尝试所有导入方式
    import_names = [module_name] + fallback_names
    
    last_error = None
    for name in import_names:
        try:
            # 使用 __import__ 进行导入
            parts = name.split('.')
            module = __import__(name, fromlist=[parts[-1]])
            return module
        except ImportError as e:
            last_error = e
            continue
    
    raise ImportError(f"无法导入模块 {module_name}，已尝试: {import_names}. 错误: {last_error}")


# 自动设置路径
FRAMEWORK_DIR, PROJECT_ROOT = setup_import_paths()
