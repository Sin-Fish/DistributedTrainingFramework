"""
独立的进程管理服务
负责启动、停止和管理训练服务器和客户端进程
"""
import sys
from pathlib import Path

# 设置路径，确保可以导入 server.process_manager
current_file = Path(__file__).resolve()
framework_dir = current_file.parent.parent
project_root = framework_dir.parent

sys.path.insert(0, str(framework_dir))
sys.path.insert(0, str(project_root))

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from server.process_manager import get_process_manager

# 创建 FastAPI 应用
app = FastAPI(
    title="进程管理服务",
    description="独立的进程管理服务，负责管理训练服务器和客户端进程",
    version="1.0"
)

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源，生产环境应该限制为特定域名
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有 HTTP 方法
    allow_headers=["*"],  # 允许所有请求头
)

# 获取进程管理器实例
process_manager = get_process_manager()


@app.get("/")
async def root():
    """服务根路径"""
    return {
        "service": "进程管理服务",
        "status": "运行中",
        "managed_processes": len(process_manager.processes)
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "healthy"}


# ==================== 服务器进程管理 ====================

@app.post("/api/process/server/start")
async def start_server_process(
    host: str = Query("0.0.0.0", description="监听地址"),
    port: int = Query(8000, description="监听端口"),
    config_path: Optional[str] = Query(None, description="配置文件路径")
):
    """启动训练服务器进程"""
    try:
        result = process_manager.start_server(host=host, port=port, config_path=config_path)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"启动服务器失败: {str(e)}")


@app.post("/api/process/server/stop")
async def stop_server_process():
    """停止训练服务器进程"""
    try:
        result = process_manager.stop_process("server")
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"停止服务器失败: {str(e)}")


# ==================== 客户端进程管理 ====================

@app.post("/api/process/client/start")
async def start_client_process(
    client_id: str = Query(..., description="客户端ID"),
    server_url: str = Query(..., description="服务器地址"),
    data_path: Optional[str] = Query(None, description="数据路径"),
    config_path: Optional[str] = Query(None, description="配置文件路径")
):
    """启动客户端进程"""
    try:
        result = process_manager.start_client(
            client_id=client_id,
            server_url=server_url,
            data_path=data_path,
            config_path=config_path
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"启动客户端失败: {str(e)}")


@app.post("/api/process/client/stop")
async def stop_client_process(client_id: str = Query(..., description="客户端ID")):
    """停止客户端进程"""
    try:
        result = process_manager.stop_process(client_id)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"停止客户端失败: {str(e)}")


# ==================== 进程查询 ====================

@app.get("/api/process/list")
async def list_processes():
    """列出所有管理的进程"""
    try:
        processes = process_manager.list_processes()
        return {"processes": processes}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取进程列表失败: {str(e)}")


@app.get("/api/process/status")
async def get_process_status(process_id: str = Query(..., description="进程ID")):
    """获取进程状态"""
    try:
        status = process_manager.get_process_status(process_id)
        if status is None:
            raise HTTPException(status_code=404, detail="进程未找到")
        return status
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取进程状态失败: {str(e)}")


def start_service(host: str = "0.0.0.0", port: int = 8001):
    """
    启动进程管理服务
    
    Args:
        host: 监听地址
        port: 监听端口（默认8001，避免与训练服务器冲突）
    """
    print(f"""
    ╔══════════════════════════════════════╗
    ║    进程管理服务启动成功!             ║
    ╠══════════════════════════════════════╣
    ║ 地址: http://{host}:{port}           ║
    ║ 服务: 进程管理                       ║
    ╚══════════════════════════════════════╝
    """)
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="启动进程管理服务")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8001, help="监听端口")
    args = parser.parse_args()
    
    start_service(host=args.host, port=args.port)
