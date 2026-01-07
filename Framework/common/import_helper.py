"""
导入辅助工具
统一处理插件和模块的导入路径问题
"""
import sys
import os
from pathlib import Path


def setup_framework_path():
    """
    设置 Framework 目录到 Python 路径
    支持多种运行方式：
    1. 从 Framework/ 目录运行
    2. 从项目根目录运行
    3. 作为包导入
    """
    # 获取当前文件所在目录（common/）
    current_file = Path(__file__).resolve()
    framework_dir = current_file.parent.parent  # Framework/
    project_root = framework_dir.parent  # DistributedTrainingFramework/
    
    paths_to_add = [
        str(framework_dir),  # Framework/
        str(project_root),   # 项目根目录
    ]
    
    for path in paths_to_add:
        if path not in sys.path and os.path.exists(path):
            sys.path.insert(0, path)
    
    return framework_dir, project_root


# 自动设置路径
FRAMEWORK_DIR, PROJECT_ROOT = setup_framework_path()


def import_from_framework(module_path: str):
    """
    从 Framework 目录导入模块
    
    Args:
        module_path: 模块路径，如 "common.interfaces" 或 "Framework.common.interfaces"
    
    Returns:
        导入的模块
    """
    # 尝试多种导入方式
    import_methods = [
        lambda: __import__(module_path, fromlist=['']),
        lambda: __import__(f"Framework.{module_path}", fromlist=['']),
        lambda: __import__(module_path.replace("Framework.", ""), fromlist=[''])
    ]
    
    last_error = None
    for method in import_methods:
        try:
            return method()
        except ImportError as e:
            last_error = e
            continue
    
    raise ImportError(f"无法导入模块 {module_path}: {last_error}")
