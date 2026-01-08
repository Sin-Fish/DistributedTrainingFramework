from datetime import datetime, timedelta
import os
import json
import asyncio
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Any
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import requests

from .models import ClientRegister, ClientStatus, DataSubmission, ModelUpdate
from .core import DistributedServerCore


class DistributedServerAPI:
    def __init__(self):
        self.app = FastAPI(title="分布式训练服务器", version="1.0")
        self.core = DistributedServerCore()
        
        # 配置 CORS
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],  # 允许所有来源，生产环境应该限制为特定域名
            allow_credentials=True,
            allow_methods=["*"],  # 允许所有 HTTP 方法
            allow_headers=["*"],  # 允许所有请求头
        )
        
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
            """服务器健康检查端点"""
            return {
                "service": "分布式训练服务器",
                "status": "运行中",
                "client_count": len(self.core.client_registry),
                "training_queue_size": len(self.core.training_queue),
                "model_updates_count": len(self.core.model_updates),
                "registered_clients": list(self.core.client_registry.keys()),
                "training_queue": list(self.core.training_queue)
            }
        
        @self.app.get("/health")
        async def health_check():
            """健康检查端点"""
            return {
                "status": "healthy",
                "service": "分布式训练服务器",
                "timestamp": datetime.now().isoformat()
            }
        
        @self.app.get("/api/system/status")
        async def get_system_status():
            """获取系统详细状态"""
            try:
                # 基本验证：确保 core 对象存在
                if not hasattr(self, 'core') or self.core is None:
                    return {
                        "status": "error",
                        "error": "服务器核心对象未初始化",
                        "client_count": 0,
                        "training_queue_size": 0,
                        "training_queue": [],
                        "registered_clients": [],
                        "clients_info": [],
                        "model_updates_count": 0,
                        "aggregated_loss": 0.0,
                        "aggregated_accuracy": 0.0,
                        "current_round": 0
                    }
                
                # 计算聚合后的指标（如果有模型更新）
                aggregated_loss = 0.0
                aggregated_accuracy = 0.0
                current_round = 0
                
                # 获取客户端状态信息
                clients_info = []
                try:
                    for client_id, client_info in self.core.client_registry.items():
                        # 只提取可序列化的字段，避免访问 training_info 等可能包含不可序列化对象的字段
                        status = client_info.get("status", "unknown")
                        in_queue = client_info.get("in_queue", False)
                        registered_at = client_info.get("registered_at")
                        last_seen = client_info.get("last_seen")
                        
                        # 根据状态和队列信息确定显示状态
                        # 状态优先级：训练中 > 等待调度 > 注册中 > 未入列 > 其他
                        display_status = status
                        if status == "training":
                            display_status = "训练中"
                        elif status == "ready" or (status == "idle" and in_queue):
                            display_status = "等待调度"
                        elif status == "idle" and not in_queue:
                            # 检查是否刚注册（注册时间在最近1分钟内）
                            display_status = "未入列"  # 默认状态
                            if registered_at:
                                try:
                                    # 简化时间解析：只提取日期和时间部分，忽略时区
                                    reg_str = registered_at.split('+')[0].split('.')[0].split('T')
                                    if len(reg_str) == 2:
                                        date_part, time_part = reg_str
                                        reg_time = datetime.strptime(f"{date_part} {time_part}", "%Y-%m-%d %H:%M:%S")
                                        now = datetime.now()
                                        time_diff = (now - reg_time).total_seconds()
                                        if 0 <= time_diff < 60:  # 1分钟内且不是未来时间
                                            display_status = "注册中"
                                except Exception:
                                    # 如果时间解析失败，使用默认状态（未入列）
                                    pass
                        elif status == "finished":
                            display_status = "已完成"
                        elif status == "offline" or status == "unresponsive":
                            display_status = "离线"
                        else:
                            display_status = status
                        
                        client_data = {
                            "id": client_id,
                            "status": status,
                            "display_status": display_status,  # 用于前端显示的状态
                            "in_queue": in_queue,
                            "dataset_type": client_info.get("dataset_type"),
                            "sample_count": client_info.get("sample_count", 0),
                            "registered_at": registered_at,
                            "last_seen": last_seen,
                            "training_round": client_info.get("training_round", 0),
                            "progress": client_info.get("progress", 0.0),
                            "loss": client_info.get("loss"),
                            "accuracy": client_info.get("accuracy"),
                            "epoch": client_info.get("epoch", 0)
                        }
                        clients_info.append(client_data)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"[SERVER] 警告: 构建客户端信息时出错: {e}")
                    clients_info = []
                
                # 计算聚合指标
                try:
                    if self.core.model_updates:
                        total_loss = 0.0
                        total_accuracy = 0.0
                        total_weight = 0
                        for update in self.core.model_updates:
                            metadata = update.get("metadata", {})
                            if isinstance(metadata, dict):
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
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"[SERVER] 警告: 计算聚合指标时出错: {e}")
                
                # 安全地获取训练队列列表
                try:
                    training_queue_list = list(self.core.training_queue)
                except Exception as e:
                    print(f"[SERVER] 警告: 获取训练队列时出错: {e}")
                    training_queue_list = []
                
                # 安全地获取注册客户端列表
                try:
                    registered_clients_list = [c["id"] for c in clients_info] if clients_info else []
                except Exception as e:
                    print(f"[SERVER] 警告: 获取注册客户端列表时出错: {e}")
                    registered_clients_list = []
                
                return {
                    "status": "running",
                    "client_count": len(self.core.client_registry),
                    "training_queue_size": len(self.core.training_queue),
                    "training_queue": training_queue_list,
                    "registered_clients": registered_clients_list,
                    "clients_info": clients_info,
                    "model_updates_count": len(self.core.model_updates),
                    "aggregated_loss": aggregated_loss,
                    "aggregated_accuracy": aggregated_accuracy,
                    "current_round": current_round
                }
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[SERVER] 错误: 获取系统状态时发生异常: {e}")
                # 即使出错也返回基本状态信息
                return {
                    "status": "error",
                    "error": str(e),
                    "client_count": len(self.core.client_registry) if hasattr(self.core, 'client_registry') else 0,
                    "training_queue_size": len(self.core.training_queue) if hasattr(self.core, 'training_queue') else 0,
                    "training_queue": [],
                    "registered_clients": [],
                    "clients_info": [],
                    "model_updates_count": 0,
                    "aggregated_loss": 0.0,
                    "aggregated_accuracy": 0.0,
                    "current_round": 0
                }
        
        @self.app.post("/api/client/resurrect")
        async def client_resurrect(client_id: str = Query(..., description="要复活的客户端ID")):
            """客户端复活请求"""
            try:
                result = await self.core.handle_client_resurrect(client_id)
                return result
            except Exception as e:
                import traceback
                traceback.print_exc()
                raise HTTPException(status_code=500, detail=f"处理复活请求时出错: {str(e)}")
        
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
            try:
                return await self.core.initiate_training()
            except HTTPException:
                raise
            except Exception as e:
                import traceback
                traceback.print_exc()
                raise HTTPException(status_code=500, detail=f"启动训练失败: {str(e)}")
        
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
            clients_list = []
            try:
                for client_id, client_info in self.core.client_registry.items():
                    # 只返回可序列化的字段，排除 asyncio.Event 等不可序列化的对象
                    status = client_info.get("status", "unknown")
                    in_queue = client_info.get("in_queue", False)
                    
                    # 根据状态和队列信息确定显示状态
                    display_status = status
                    if status == "idle" and not in_queue:
                        display_status = "未入列"
                    elif status == "idle" and in_queue:
                        display_status = "等待调度"
                    elif status == "ready":
                        display_status = "等待调度"
                    elif status == "training":
                        display_status = "训练中"
                    elif status == "unresponsive":
                        display_status = "未响应"
                    
                    client_data = {
                        "id": client_id,
                        "status": status,
                        "display_status": display_status,  # 用于前端显示的状态
                        "data_fingerprint": client_info.get("data_fingerprint", ""),
                        "sample_count": client_info.get("sample_count", 0),
                        "dataset_type": client_info.get("dataset_type"),
                        "registered_at": client_info.get("registered_at"),
                        "last_seen": client_info.get("last_seen"),
                        "in_queue": in_queue,
                        "training_round": client_info.get("training_round", 0),
                        "loss": client_info.get("loss"),
                        "accuracy": client_info.get("accuracy"),
                        "epoch": client_info.get("epoch", 0),
                        "progress": client_info.get("progress", 0.0)
                    }
                    clients_list.append(client_data)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[SERVER] 错误: 获取客户端列表时发生异常: {e}")
            return clients_list
        
        @self.app.post("/api/training/aggregate")
        async def aggregate_models():
            """手动触发模型聚合"""
            return await self.core.perform_distributed_aggregation()
        
        @self.app.get("/api/data/download-shard")
        async def download_data_shard(client_id: str = Query(..., description="客户端ID")):
            """客户端下载数据分片"""
            from fastapi.responses import FileResponse
            from fastapi import Response
            import os
            
            # 检查客户端是否已注册（包括备用客户端）
            client_info = None
            if client_id in self.core.client_registry:
                client_info = self.core.client_registry[client_id]
            elif client_id in self.core.backup_client_registry:
                client_info = self.core.backup_client_registry[client_id]
            
            if not client_info:
                raise HTTPException(status_code=404, detail="客户端未注册")
            
            # 获取客户端的数据分片路径
            training_info = client_info.get("training_info", {})
            data_shards = training_info.get("data_shards", {})
            client_shard = data_shards.get(client_id, {})
            
            shard_path = client_shard.get("shard_path")
            if not shard_path:
                # 尝试从data_shard字段获取
                shard_path = client_info.get("data_shard", {}).get("shard_path")
            
            if not shard_path or not os.path.exists(shard_path):
                raise HTTPException(status_code=404, detail=f"数据分片未找到: {shard_path}")
            
            print(f"[SERVER] 客户端 {client_id} 请求下载数据分片: {shard_path}")
            
            # 返回文件，启用流式传输
            return FileResponse(
                shard_path,
                media_type='application/octet-stream',
                filename=os.path.basename(shard_path),
                headers={
                    "Content-Disposition": f"attachment; filename={os.path.basename(shard_path)}"
                }
            )
        