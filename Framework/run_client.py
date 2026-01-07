"""
客户端启动脚本
自动设置路径并启动客户端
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

# 导入并运行客户端
import argparse
from client.client import DistributedClient

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动分布式训练客户端")
    parser.add_argument("--server-url", type=str, default=None, help="服务器地址")
    parser.add_argument("--client-id", type=str, default=None, help="客户端ID")
    parser.add_argument("--data-path", type=str, default=None, help="数据路径")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--privacy-level", type=str, default="medium", help="隐私级别")
    args = parser.parse_args()
    
    config_path = args.config or os.path.join(framework_dir, "config", "config.yaml")
    server_url = args.server_url or os.getenv("SERVER_URL", "http://localhost:8000")
    
    # 创建客户端
    client = DistributedClient(
        server_url=server_url,
        client_id=args.client_id,
        data_path=args.data_path,
        privacy_level=args.privacy_level
    )
    
    # 加载配置
    client.load_config(config_path=config_path)
    
    # 运行完整流程
    client.run_full_pipeline(data_path=args.data_path)
