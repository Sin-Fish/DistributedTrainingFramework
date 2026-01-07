# 训练策略插件模块
# 自动导入所有训练策略插件以触发注册
try:
    from . import diffusion
except ImportError as e:
    print(f"[PLUGINS STRATEGIES] 警告: 导入训练策略插件时出错: {e}")
