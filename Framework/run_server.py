"""
服务器启动脚本
自动设置路径并启动服务器
"""
import sys
import os
from pathlib import Path

# 设置路径
current_file = Path(__file__).resolve()
framework_dir = current_file.parent
project_root = framework_dir.parent

sys.path.insert(0, str(framework_dir))
sys.path.insert(0, str(project_root))

# 导入并运行服务器
from server.server import start_server
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动分布式训练服务器")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    args = parser.parse_args()
    
    # 处理配置文件路径
    if args.config:
        # 如果提供了配置路径，使用提供的路径
        config_path = args.config
        # 如果是相对路径，转换为绝对路径（相对于 framework_dir）
        if not os.path.isabs(config_path):
            config_path = os.path.join(framework_dir, config_path)
    else:
        # 默认配置文件路径（容器内路径）
        config_path = os.path.join(framework_dir, "config", "config.yaml")
    
    # 确保配置文件存在
    if not os.path.exists(config_path):
        # 尝试其他可能的路径
        alt_paths = [
            os.path.join(framework_dir, "config", "config.yaml"),
            "/app/Framework/config/config.yaml",
            os.path.join(os.path.dirname(__file__), "config", "config.yaml")
        ]
        for alt_path in alt_paths:
            if os.path.exists(alt_path):
                config_path = alt_path
                print(f"[SERVER] 使用备用配置文件路径: {config_path}")
                break
        else:
            print(f"[SERVER] 警告: 配置文件不存在: {config_path}")
            print(f"[SERVER] 将尝试使用默认配置或环境变量配置")
    
    start_server(
        host=args.host,
        port=args.port,
        config_path=config_path if os.path.exists(config_path) else None
    )
