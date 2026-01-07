"""
测试项目启动
检查所有关键组件是否能正常导入和初始化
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
print("项目启动检查")
print("=" * 60)

errors = []
warnings = []

# 1. 检查服务器导入
print("\n[1] 检查服务器模块...")
try:
    from server.server import start_server
    print("  [OK] 服务器模块导入成功")
except Exception as e:
    errors.append(f"服务器导入失败: {e}")
    print(f"  [FAIL] 服务器模块导入失败: {e}")

# 2. 检查客户端导入
print("\n[2] 检查客户端模块...")
try:
    from client.client import DistributedClient
    print("  [OK] 客户端模块导入成功")
except Exception as e:
    errors.append(f"客户端导入失败: {e}")
    print(f"  [FAIL] 客户端模块导入失败: {e}")

# 3. 检查插件系统
print("\n[3] 检查插件系统...")
try:
    from common.plugin_loader import get_plugin_loader
    loader = get_plugin_loader()
    plugins = loader.registry.list_plugins()
    print(f"  [OK] 插件系统正常")
    print(f"    已加载插件: {plugins}")
except Exception as e:
    errors.append(f"插件系统失败: {e}")
    print(f"  [FAIL] 插件系统失败: {e}")

# 4. 检查配置文件
print("\n[4] 检查配置文件...")
config_path = framework_dir / "config" / "config.yaml"
if config_path.exists():
    print(f"  [OK] 配置文件存在: {config_path}")
    try:
        from common.config_loader import ConfigLoader
        config = ConfigLoader.load_from_file(str(config_path))
        print(f"  [OK] 配置文件可以正常加载")
    except Exception as e:
        warnings.append(f"配置文件加载失败: {e}")
        print(f"  [WARN] 配置文件加载失败: {e}")
else:
    warnings.append(f"配置文件不存在: {config_path}")
    print(f"  [WARN] 配置文件不存在: {config_path}")

# 5. 检查数据目录
print("\n[5] 检查数据目录...")
data_dir = project_root / "data"
if data_dir.exists():
    print(f"  [OK] 数据目录存在: {data_dir}")
else:
    warnings.append(f"数据目录不存在: {data_dir}")
    print(f"  [WARN] 数据目录不存在: {data_dir} (可以运行时创建)")

# 6. 检查依赖
print("\n[6] 检查关键依赖...")
dependencies = {
    "torch": "PyTorch",
    "torchvision": "torchvision",
    "fastapi": "FastAPI",
    "uvicorn": "Uvicorn",
    "numpy": "NumPy",
    "PIL": "Pillow",
    "yaml": "PyYAML",
}

for module, name in dependencies.items():
    try:
        __import__(module)
        print(f"  [OK] {name} 已安装")
    except ImportError:
        errors.append(f"{name} 未安装")
        print(f"  [FAIL] {name} 未安装")

# 7. 测试服务器初始化（不启动）
print("\n[7] 测试服务器初始化...")
try:
    from server.api import DistributedServerAPI
    server = DistributedServerAPI()
    print("  [OK] 服务器可以初始化")
except Exception as e:
    errors.append(f"服务器初始化失败: {e}")
    print(f"  [FAIL] 服务器初始化失败: {e}")

# 8. 测试客户端初始化（不连接）
print("\n[8] 测试客户端初始化...")
try:
    from client.client import DistributedClient
    # 使用一个不存在的服务器URL，只测试初始化
    client = DistributedClient(
        server_url="http://localhost:9999",  # 不存在的服务器
        client_id="test_client"
    )
    print("  [OK] 客户端可以初始化")
except Exception as e:
    errors.append(f"客户端初始化失败: {e}")
    print(f"  [FAIL] 客户端初始化失败: {e}")

# 总结
print("\n" + "=" * 60)
print("检查总结")
print("=" * 60)

if errors:
    print(f"\n❌ 发现 {len(errors)} 个错误:")
    for error in errors:
        print(f"  - {error}")
else:
    print("\n✓ 没有发现错误")

if warnings:
    print(f"\n⚠️  发现 {len(warnings)} 个警告:")
    for warning in warnings:
        print(f"  - {warning}")
else:
    print("\n✓ 没有警告")

if not errors:
    print("\n[SUCCESS] 项目可以正常启动！")
    print("\n启动命令:")
    print("  服务器: python Framework/run_server.py")
    print("  客户端: python Framework/run_client.py --server-url http://localhost:8000")
else:
    print("\n[ERROR] 请先修复上述错误后再启动项目")
    sys.exit(1)
