# 插件模块
# 自动加载所有插件
import sys
import os
from pathlib import Path

# 添加Framework目录到路径
current_dir = Path(__file__).parent.parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

# 导入所有插件模块以触发注册
try:
    from . import models
    from . import datasets
    from . import strategies
except ImportError as e:
    print(f"[PLUGINS] 警告: 导入插件时出错: {e}")
