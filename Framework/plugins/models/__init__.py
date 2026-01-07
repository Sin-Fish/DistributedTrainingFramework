# 模型插件模块
# 自动导入所有模型插件以触发注册
try:
    from . import unet
except ImportError as e:
    print(f"[PLUGINS MODELS] 警告: 导入模型插件时出错: {e}")
