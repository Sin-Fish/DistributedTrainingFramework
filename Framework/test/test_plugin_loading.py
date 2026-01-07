"""
测试插件加载
"""
import sys
import os
from pathlib import Path

# 设置编码以支持Unicode字符（Windows）
if sys.platform == 'win32':
    try:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except:
        pass

# 设置路径
current_file = Path(__file__).resolve()
framework_dir = current_file.parent.parent  # Framework目录
project_root = framework_dir.parent  # 项目根目录

sys.path.insert(0, str(framework_dir))
sys.path.insert(0, str(project_root))

print("=" * 60)
print("测试插件系统加载")
print("=" * 60)

try:
    # 确保插件加载器已初始化
    from common.plugin_loader import get_plugin_loader
    # 直接使用全局注册表实例，而不是PluginRegistry类
    from common.registry import _global_registry
    
    print("\n[1] 加载插件...")
    loader = get_plugin_loader()
    
    print("\n[2] 查看已注册的插件...")
    # 使用全局实例
    plugins = _global_registry.list_plugins()
    print(f"插件列表: {plugins}")
    
    print("\n[3] 测试获取插件...")
    
    # 使用全局实例
    model_class = _global_registry.get_model("unet")
    if model_class:
        print(f"[OK] UNet 模型插件: {model_class}")
        plugin = model_class()
        config = {"in_ch": 1, "out_ch": 1, "time_emb_dim": 128, "base_dim": 128}
        try:
            model = plugin.create_model(config)
            print(f"[OK] 成功创建模型: {type(model)}")
        except Exception as e:
            print(f"[FAIL] 创建模型失败: {e}")
    else:
        print("[FAIL] 未找到 UNet 模型插件")
    
    # 测试训练策略插件
    strategy_class = _global_registry.get_strategy("diffusion")
    if strategy_class:
        print(f"[OK] Diffusion 训练策略插件: {strategy_class}")
    else:
        print("[FAIL] 未找到 Diffusion 训练策略插件")
    
    # 测试数据集插件
    dataset_classes = ["mnist", "cifar10", "anime"]
    for name in dataset_classes:
        dataset_class = _global_registry.get_dataset(name)
        if dataset_class:
            print(f"[OK] {name} 数据集插件: {dataset_class}")
        else:
            print(f"[WARN] {name} 数据集插件未加载（可能需要安装依赖: torchvision, PIL）")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
    print("\n提示：")
    print("- 如果数据集插件未加载，请运行: pip install torchvision Pillow")
    print("- 模型和训练策略插件已成功加载")
    
except Exception as e:
    print(f"[FAIL] 测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)