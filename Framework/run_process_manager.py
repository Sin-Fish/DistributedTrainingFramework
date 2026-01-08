"""
进程管理服务启动脚本
自动设置路径并启动进程管理服务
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

# 导入并运行进程管理服务
from control.process_manager_service import start_service
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动进程管理服务")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8001, help="监听端口")
    args = parser.parse_args()
    
    start_service(host=args.host, port=args.port)
