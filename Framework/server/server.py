import asyncio
import argparse
from api import DistributedServerAPI

# ==================== 启动服务器 ====================
def start_server(host="0.0.0.0", port=8000, config_path: str = None):
    """
    启动分布式训练服务器
    
    Args:
        host: 监听地址
        port: 监听端口
        config_path: 配置文件路径（可选）
    """
    server = DistributedServerAPI()
    
    # 加载服务器配置
    if config_path:
        server.core.load_config(config_path=config_path)
    else:
        server.core.load_config()
    
    print(f"""
    ╔══════════════════════════════════════╗
    ║    分布式训练服务器启动成功!         ║
    ╠══════════════════════════════════════╣
    ║ 地址: http://{host}:{port}           ║
    ║ 监控间隔: {server.core.status_check_interval}秒  ║
    ╚══════════════════════════════════════╝
    """)
    
    # 启动FastAPI服务器
    import uvicorn
    print(">>> 即将启动 uvicorn <<<", flush=True)
    uvicorn.run(
        server.app, 
        host=host, 
        port=port,
        log_level="info"
    )

if __name__ == "__main__":
    # 可以在此处通过命令行参数配置
    parser = argparse.ArgumentParser(description="启动分布式训练服务器")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    args = parser.parse_args()
    
    start_server(
        host=args.host,
        port=args.port,
        config_path=args.config
    )