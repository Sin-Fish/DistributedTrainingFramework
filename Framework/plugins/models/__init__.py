# 模型插件模块
# 自动导入所有模型插件以触发注册
try:
    from . import unet
except ImportError as e:
    print(f"[PLUGINS MODELS] 警告: 导入 unet 插件时出错: {e}")

try:
    from . import simple_unet
except ImportError as e:
    print(f"[PLUGINS MODELS] 警告: 导入 simple_unet 插件时出错: {e}")

try:
    from . import vgg9
except ImportError as e:
    print(f"[PLUGINS MODELS] 警告: 导入 vgg9 插件时出错: {e}")
