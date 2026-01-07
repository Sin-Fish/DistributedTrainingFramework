# 数据集插件模块
# 自动导入所有数据集插件以触发注册
try:
    from . import mnist
    from . import cifar10
    from . import anime
except ImportError as e:
    print(f"[PLUGINS DATASETS] 警告: 导入数据集插件时出错: {e}")
