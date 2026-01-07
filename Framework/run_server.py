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
    
    config_path = args.config or os.path.join(framework_dir, "config", "config.yaml")
    
    start_server(
        host=args.host,
        port=args.port,
        config_path=config_path
    )
