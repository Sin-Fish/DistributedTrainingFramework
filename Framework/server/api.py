from datetime import datetime, timedelta
import os
import json
import asyncio
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Any
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import numpy as np
import requests

from .models import ClientRegister, ClientStatus, DataSubmission, ModelUpdate
from .core import DistributedServerCore


class DistributedServerAPI:
    def __init__(self):
        self.app = FastAPI(title="分布式训练服务器", version="1.0")
        self.core = DistributedServerCore()
        
        # 添加启动和关闭事件处理器
        @self.app.on_event("startup")
        async def startup_event():
            # 启动状态监控任务
            asyncio.create_task(self.core.status_monitor())
        
        # 初始化API路由
        self.setup_routes()
    
    def setup_routes(self):
        """设置所有API路由"""
        
        @self.app.get("/")
        async def root():
            return {
                "service": "分布式训练服务器",
                "status": "运行中",
                "client_count": len(self.core.client_registry),
                "training_queue_size": len(self.core.training_queue),
                "model_updates_count": len(self.core.model_updates)
            }
        
        @self.app.get("/api/system/status")
        async def get_system_status():
            """获取系统详细状态"""
            # 计算聚合后的指标（如果有模型更新）
            aggregated_loss = 0.0
            aggregated_accuracy = 0.0
            current_round = 0
            
            if self.core.model_updates:
                # 从最新的模型更新中获取指标
                total_loss = 0.0
                total_accuracy = 0.0
                total_weight = 0
                for update in self.core.model_updates:
                    metadata = update.get("metadata", {})
                    loss = metadata.get("loss", 0)
                    accuracy = metadata.get("accuracy", 0)
                    data_size = update.get("data_size", 0)
                    if data_size > 0:
                        total_loss += loss * data_size
                        total_accuracy += accuracy * data_size
                        total_weight += data_size
                        current_round = max(current_round, metadata.get("round", 0))
                
                if total_weight > 0:
                    aggregated_loss = total_loss / total_weight
                    aggregated_accuracy = total_accuracy / total_weight
            
            return {
                "status": "running",
                "client_count": len(self.core.client_registry),
                "training_queue_size": len(self.core.training_queue),
                "model_updates_count": len(self.core.model_updates),
                "aggregated_loss": aggregated_loss,
                "aggregated_accuracy": aggregated_accuracy,
                "current_round": current_round
            }
        
        @self.app.post("/api/client/register")
        async def client_register(req: ClientRegister):
            """客户端报到接口"""
            return await self.core.handle_client_register(req)
        
        @self.app.post("/api/client/status")
        async def update_status(status: ClientStatus):
            """客户端状态上报接口"""
            return await self.core.handle_status_update(status)
        
        @self.app.post("/api/data/collect")
        async def collect_data(submission: DataSubmission):
            """数据征收接口"""
            return await self.core.handle_data_collection(submission)
        
        @self.app.get("/api/training/start")
        async def start_training():
            """启动训练（管理员接口）"""
            return await self.core.initiate_training()
        
        @self.app.get("/api/training/wait")
        async def wait_for_training_start(client_id: str = Query(..., description="客户端ID")):
            """客户端等待训练开始指令（长轮询）"""
            # 检查客户端是否已注册
            if client_id not in self.core.client_registry:
                raise HTTPException(status_code=404, detail="客户端未注册")
            
            # 检查客户端是否在训练队列中
            if client_id not in self.core.training_queue:
                raise HTTPException(status_code=400, detail="客户端不在训练队列中")
            
            # 获取客户端的训练开始事件
            event = self.core.training_start_events.get(client_id)
            if not event:
                raise HTTPException(status_code=500, detail="客户端事件未初始化")
            
            # 等待事件被设置（最多等待60秒，给服务器足够时间计算数据分片）
            try:
                await asyncio.wait_for(event.wait(), timeout=60.0)
                
                # 从客户端注册信息中获取训练信息（包含数据分片）
                client_info = self.core.client_registry.get(client_id, {})
                training_info = client_info.get("training_info", {})
                
                if not training_info:
                    print(f"[SERVER] 警告: 客户端 {client_id} 的训练信息未找到，返回空信息")
                    training_info = {}
                
                # 返回训练信息（包含数据分片）
                return {
                    "status": "training_start",
                    "message": "训练已开始，请开始本地训练",
                    "training_info": training_info
                }
            except asyncio.TimeoutError:
                # 超时返回
                return {
                    "status": "timeout",
                    "message": "等待训练指令超时"
                }
        
        @self.app.get("/api/client/readiness-check")
        async def readiness_check(client_id: str = Query(..., description="客户端ID")):
            """服务器检查客户端就位状态的端点"""
            # 检查客户端是否已注册
            if client_id not in self.core.client_registry:
                raise HTTPException(status_code=404, detail="客户端未注册")
            
            # 检查客户端是否在训练队列中
            if client_id not in self.core.training_queue:
                raise HTTPException(status_code=400, detail="客户端不在训练队列中")
            
            # 获取客户端的就位检查事件
            event = self.core.readiness_check_events.get(client_id)
            if not event:
                raise HTTPException(status_code=500, detail="客户端就位检查事件未初始化")
            
            # 设置事件，表示服务器发起就位检查
            event.set()
            
            return {
                "status": "ready_check_initiated",
                "message": f"已向客户端 {client_id} 发送就位检查信号",
            }
        
        @self.app.get("/api/client/wait-readiness-check")
        async def wait_for_readiness_check(client_id: str = Query(..., description="客户端ID")):
            """客户端等待服务器发起就位检查（长轮询）"""
            # 检查客户端是否已注册
            if client_id not in self.core.client_registry:
                raise HTTPException(status_code=404, detail="客户端未注册")
            
            # 检查客户端是否在训练队列中
            if client_id not in self.core.training_queue:
                raise HTTPException(status_code=400, detail="客户端不在训练队列中")
            
            # 获取客户端的就位检查事件
            event = self.core.readiness_check_events.get(client_id)
            if not event:
                raise HTTPException(status_code=500, detail="客户端就位检查事件未初始化")
            
            # 等待事件被设置（最多等待60秒，给服务器足够时间发起训练）
            try:
                await asyncio.wait_for(event.wait(), timeout=360.0)
                
                # 返回就位检查信息
                return {
                    "status": "ready_check",
                    "message": f"客户端 {client_id} 进行就位检查",
                }
            except asyncio.TimeoutError:
                # 超时返回
                return {
                    "status": "timeout",
                    "message": "等待就位检查指令超时"
                }
        
        @self.app.post("/api/client/confirm-readiness")
        async def confirm_readiness(client_id: str = Query(..., description="客户端ID")):
            """客户端确认就位状态"""
            # 检查客户端是否已注册
            if client_id not in self.core.client_registry:
                raise HTTPException(status_code=404, detail="客户端未注册")
            
            # 检查客户端是否在训练队列中
            if client_id not in self.core.training_queue:
                raise HTTPException(status_code=400, detail="客户端不在训练队列中")
            
            # 标记客户端已确认就位
            self.core.client_registry[client_id]["readiness_confirmed"] = True
            self.core.client_registry[client_id]["readiness_confirmed_at"] = datetime.now().isoformat()
            
            return {
                "status": "confirmed",
                "message": f"客户端 {client_id} 就位确认成功"
            }
        
        @self.app.post("/api/model/update")
        async def submit_update(update: ModelUpdate):
            """接收模型更新"""
            return await self.core.handle_model_update(update)
        
        @self.app.get("/api/system/clients")
        async def get_clients():
            """获取所有客户端状态"""
            return self.core.client_registry
        
        @self.app.post("/api/training/aggregate")
        async def aggregate_models():
            """手动触发模型聚合"""
            return await self.core.perform_distributed_aggregation()
        
        @self.app.get("/api/data/download-shard")
        async def download_data_shard(client_id: str = Query(..., description="客户端ID")):
            """客户端下载数据分片"""
            from fastapi.responses import FileResponse
            import os
            
            # 检查客户端是否已注册
            if client_id not in self.core.client_registry:
                raise HTTPException(status_code=404, detail="客户端未注册")
            
            # 获取客户端的数据分片路径
            client_info = self.core.client_registry.get(client_id, {})
            training_info = client_info.get("training_info", {})
            data_shards = training_info.get("data_shards", {})
            client_shard = data_shards.get(client_id, {})
            
            shard_path = client_shard.get("shard_path")
            if not shard_path or not os.path.exists(shard_path):
                raise HTTPException(status_code=404, detail="数据分片未找到")
            
            # 返回文件
            return FileResponse(
                shard_path,
                media_type='application/octet-stream',
                filename=os.path.basename(shard_path)
            )
        
        # ==================== 进程管理API ====================
        @self.app.post("/api/process/server/start")
        async def start_server_process(
            host: str = Query("0.0.0.0", description="监听地址"),
            port: int = Query(8000, description="监听端口"),
            config_path: Optional[str] = Query(None, description="配置文件路径")
        ):
            """启动服务器进程"""
            from server.process_manager import get_process_manager
            
            manager = get_process_manager()
            result = manager.start_server(host=host, port=port, config_path=config_path)
            return result
        
        @self.app.post("/api/process/server/stop")
        async def stop_server_process():
            """停止服务器进程"""
            from server.process_manager import get_process_manager
            
            manager = get_process_manager()
            result = manager.stop_process("server")
            return result
        
        @self.app.post("/api/process/client/start")
        async def start_client_process(
            client_id: str = Query(..., description="客户端ID"),
            server_url: str = Query(..., description="服务器地址"),
            data_path: Optional[str] = Query(None, description="数据路径"),
            config_path: Optional[str] = Query(None, description="配置文件路径")
        ):
            """启动客户端进程"""
            from server.process_manager import get_process_manager
            
            manager = get_process_manager()
            result = manager.start_client(
                client_id=client_id,
                server_url=server_url,
                data_path=data_path,
                config_path=config_path
            )
            return result
        
        @self.app.post("/api/process/client/stop")
        async def stop_client_process(client_id: str = Query(..., description="客户端ID")):
            """停止客户端进程"""
            from server.process_manager import get_process_manager
            
            manager = get_process_manager()
            result = manager.stop_process(client_id)
            return result
        
        @self.app.get("/api/process/list")
        async def list_processes():
            """列出所有进程"""
            from server.process_manager import get_process_manager
            
            manager = get_process_manager()
            processes = manager.list_processes()
            return {"processes": processes}
        
        @self.app.get("/api/process/status")
        async def get_process_status(process_id: str = Query(..., description="进程ID")):
            """获取进程状态"""
            from server.process_manager import get_process_manager
            
            manager = get_process_manager()
            status = manager.get_process_status(process_id)
            if status is None:
                raise HTTPException(status_code=404, detail="进程未找到")
            return status
        