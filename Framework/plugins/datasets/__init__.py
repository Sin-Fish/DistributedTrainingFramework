# 数据集插件模块
# 自动导入所有数据集插件以触发注册
# 注意：如果某些依赖缺失，跳过该插件但继续加载其他插件

try:
    from . import mnist
except ImportError as e:
    print(f"[PLUGINS DATASETS] 警告: 导入 mnist 插件失败: {e}")

try:
    from . import cifar10
except ImportError as e:
    print(f"[PLUGINS DATASETS] 警告: 导入 cifar10 插件失败: {e}")

try:
    from . import anime
except ImportError as e:
    print(f"[PLUGINS DATASETS] 警告: 导入 anime 插件失败: {e}")
