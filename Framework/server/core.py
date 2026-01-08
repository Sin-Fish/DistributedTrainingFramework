import os
import asyncio
import json
import hashlib
import time
import pickle
import subprocess
import sys
from datetime import datetime
from typing import Dict, List, Optional, Any
from collections import defaultdict, deque

import numpy as np
from fastapi import HTTPException, status
from fastapi.responses import JSONResponse

# 机器学习相关导入（延迟导入）
from .models import ModelUpdate, ClientStatus
import sys
import os
from pathlib import Path

# 设置导入路径
current_file = Path(__file__).resolve()
framework_dir = current_file.parent.parent
project_root = framework_dir.parent
sys.path.insert(0, str(framework_dir))
sys.path.insert(0, str(project_root))

try:
    from Framework.common.plugin_loader import get_plugin_loader
    from Framework.common.config_loader import ConfigLoader
    from Framework.server.plugin_manager import ServerPluginManager
except ImportError:
    from common.plugin_loader import get_plugin_loader
    from common.config_loader import ConfigLoader
    from server.plugin_manager import ServerPluginManager


class DistributedServerCore:
    def __init__(self):
        # 状态管理
        self.client_registry: Dict[str, Dict] = {}  # 客户端注册表
        self.training_queue: deque = deque()  # 训练队列
        self.status_check_interval = 10  # 状态检查间隔(秒)
        
        # 分布式训练状态
        self.global_model = None  # 全局模型（分布式训练中通常只有一个模型）
        self.model_updates: List[Dict] = []  # 模型更新池（存储所有客户端的更新）
        
        # 插件系统
        get_plugin_loader()  # 加载所有插件
        self.plugin_manager: Optional[ServerPluginManager] = None
        self.config: Optional[Dict] = None
        
        # 训练状态跟踪
        self.training_start_events: Dict[str, asyncio.Event] = {}  # 用于跟踪客户端训练开始事件
        self.readiness_check_events: Dict[str, asyncio.Event] = {}  # 用于跟踪客户端就位检查事件
        
        # 跟踪客户端训练完成状态
        self.client_training_status: Dict[str, str] = {}  # 跟踪客户端当前状态（training/finished等）
        
        # 跟踪已标记为离线的客户端，避免重复打印
        self.offline_clients: set = set()
        
        # 跟踪客户端超时次数，多次超时后移除客户端
        self.client_timeout_counts: Dict[str, int] = {}
        
        # 备用客户端池管理
        self.backup_client_pool: deque = deque()  # 备用客户端ID列表（使用deque支持popleft）
        self.backup_client_registry: Dict[str, Dict] = {}  # 备用客户端注册信息
        self.client_backup_mapping: Dict[str, str] = {}  # 原客户端 -> 备用客户端映射
        self.backup_client_mapping: Dict[str, str] = {}  # 备用客户端 -> 原客户端映射
        self.backup_training_states: Dict[str, Dict] = {}  # 备用客户端的训练状态（用于复活时恢复）
        
        # 状态监控任务 - 将在 start() 中启动
        self.monitor_task: Optional[asyncio.Task] = None

    def load_config(self, config_path: Optional[str] = None, config_dict: Optional[Dict] = None):
        """
        加载配置
        
        Args:
            config_path: 配置文件路径（YAML格式）
            config_dict: 配置字典（如果提供，将使用此配置）
        """
        try:
            from Framework.common.config_loader import ConfigLoader
        except ImportError:
            from common.config_loader import ConfigLoader
        
        if config_dict is not None:
            self.config = config_dict
        elif config_path:
            # 检查配置文件是否存在
            if not os.path.exists(config_path):
                print(f"[CORE] 警告: 配置文件不存在: {config_path}")
                # 尝试查找备用路径（容器内路径）
                alt_paths = [
                    "/app/Framework/config/config.yaml",  # Docker 容器内路径
                    os.path.join(os.path.dirname(__file__), "..", "..", "config", "config.yaml"),  # 相对路径
                    os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml"),  # 备用相对路径
                ]
                found = False
                for alt_path in alt_paths:
                    abs_alt_path = os.path.abspath(alt_path)
                    if os.path.exists(abs_alt_path):
                        print(f"[CORE] 使用备用配置文件路径: {abs_alt_path}")
                        self.config = ConfigLoader.load_from_file(abs_alt_path)
                        found = True
                        break
                
                if not found:
                    print("[CORE] 未找到配置文件，尝试使用环境变量或默认配置")
                    env_config = ConfigLoader.load_from_env()
                    if env_config:
                        self.config = env_config
                    else:
                        self.config = self._get_default_config()
                        print("[CORE] 使用默认配置")
            else:
                self.config = ConfigLoader.load_from_file(config_path)
        else:
            # 尝试从默认路径加载（按优先级）
            default_config_paths = [
                "/app/Framework/config/config.yaml",  # Docker 容器内路径（最高优先级）
                os.path.join(os.path.dirname(__file__), "..", "..", "config", "config.yaml"),  # 相对路径
                os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml"),  # 备用相对路径
            ]
            
            found = False
            for default_config_path in default_config_paths:
                abs_path = os.path.abspath(default_config_path)
                if os.path.exists(abs_path):
                    self.config = ConfigLoader.load_from_file(abs_path)
                    print(f"[CORE] 从默认路径加载配置: {abs_path}")
                    found = True
                    break
            
            if not found:
                # 使用环境变量或默认配置
                env_config = ConfigLoader.load_from_env()
                if env_config:
                    self.config = env_config
                else:
                    self.config = self._get_default_config()
                    print("[CORE] 使用默认配置")
        
        # 初始化插件管理器
        self.plugin_manager = ServerPluginManager(self.config)
        
        print("[CORE] 配置加载完成")

    # ==================== 核心业务逻辑 ====================
    async def handle_client_register(self, req):
        """处理客户端报到"""
        client_id = req.client_id
        
        # 检查是否已注册
        if client_id in self.client_registry:
            # 更新指纹和报到时间
            self.client_registry[client_id].update({
                "last_heartbeat": time.time(),
                "data_fingerprint": req.data_fingerprint,
                "status": "idle",
                "last_seen": datetime.now().isoformat(),
                "dataset_type": getattr(req, 'dataset_type', self.client_registry[client_id].get("dataset_type")),
                "sample_count": req.sample_count
            })
            
            # 如果客户端不在训练队列中，重新加入
            if not self.client_registry[client_id].get("in_queue", False):
                if client_id not in self.training_queue:
                    self.training_queue.append(client_id)
                    self.client_registry[client_id]["in_queue"] = True
                    print(f"[SERVER] 客户端 {client_id} 重新加入训练队列")
            
            return {"status": "updated", "client_id": client_id, "queue_position": len(self.training_queue)}
        
        # 新客户端注册
        client_info = {
            "id": client_id,
            "data_fingerprint": req.data_fingerprint,
            "sample_count": req.sample_count,
            "dataset_type": getattr(req, 'dataset_type', None),  # 数据集类型（如果是插件数据集）
            "status": "idle",  # 初始状态为 idle，表示已注册但未入列
            "registered_at": datetime.now().isoformat(),
            "last_heartbeat": time.time(),
            "last_seen": datetime.now().isoformat(),
            "training_round": 0,
            "in_queue": False,
            "progress": 0.0
        }
        
        self.client_registry[client_id] = client_info
        
        # 为客户端创建训练开始事件和就位检查事件
        self.training_start_events[client_id] = asyncio.Event()
        self.readiness_check_events[client_id] = asyncio.Event()
        
        # 验证数据格式（对于插件数据集，sample_count 可能为 0，由服务器统一计算）
        if req.dataset_type is None and req.sample_count < 100:
            # 只有使用用户行为数据时才检查样本数
            return JSONResponse(
                status_code=status.HTTP_206_PARTIAL_CONTENT,
                content={
                    "status": "warning",
                    "message": "数据量较少，可能影响训练效果",
                    "client_id": client_id
                }
            )
        
        # 如果是插件数据集，记录日志
        if req.dataset_type:
            print(f"[SERVER] 客户端 {client_id} 使用插件数据集: {req.dataset_type} (数据由服务器统一分发)")
        
        # 检查是否是备用客户端注册
        is_backup = client_id.startswith("backup_") or "backup" in client_id.lower()
        if is_backup:
            # 备用客户端不自动加入训练队列，只加入备用池
            self.backup_client_pool.append(client_id)
            self.backup_client_registry[client_id] = client_info
            client_info["is_backup"] = True
            print(f"[SERVER] 备用客户端 {client_id} 注册成功，已加入备用池（当前备用池大小: {len(self.backup_client_pool)}）")
            return {
                "status": "registered", 
                "client_id": client_id,
                "is_backup": True,
                "backup_pool_size": len(self.backup_client_pool)
            }
        
        # 普通客户端自动加入训练队列
        if not client_info["in_queue"]:
            self.training_queue.append(client_id)
            client_info["in_queue"] = True
        
        print(f"[SERVER] 客户端 {client_id} 报到成功，样本数: {req.sample_count}")
        return {
            "status": "registered", 
            "client_id": client_id, 
            "queue_position": len(self.training_queue)
        }
    
    async def handle_status_update(self, status_update: ClientStatus):
        """处理客户端状态更新"""
        client_id = status_update.client_id
        
        if client_id not in self.client_registry:
            raise HTTPException(status_code=404, detail="客户端未注册")
        
        client = self.client_registry[client_id]
        client["status"] = status_update.status
        client["last_heartbeat"] = time.time()
        client["last_seen"] = datetime.now().isoformat()
        
        if status_update.progress is not None:
            client["progress"] = status_update.progress
        
        # 如果训练完成或中断，从队列中移除
        if status_update.status in ["finished", "interrupted", "offline"]:
            client["in_queue"] = False
            if client_id in self.training_queue:
                self.training_queue.remove(client_id)
            
            # 检查是否所有客户端都已完成训练和模型上传
            if status_update.status == "finished":
                await self.check_all_clients_finished()
        
        print(f"[SERVER] 客户端 {client_id} 状态更新: {status_update.status}")
        return {"status": "updated"}
    
    async def check_all_clients_finished(self):
        """检查是否所有客户端都已完成训练和模型上传，如果是则触发聚合"""
        # 检查是否所有注册的客户端都处于完成或离线状态
        all_registered_clients = set(self.client_registry.keys())
        active_clients = set()  # 仍在训练或活动中的客户端
        
        for client_id in all_registered_clients:
            client_status = self.client_registry[client_id].get("status", "unknown")
            # 如果客户端状态不是finished或offline，则认为仍在活动
            if client_status not in ["finished", "offline", "interrupted"]:
                active_clients.add(client_id)
        
        # 如果没有活动的客户端且收到更新，开始聚合
        if len(active_clients) == 0 and len(self.model_updates) > 0:
            print(f"[SERVER] 所有客户端都已完成或离线，开始聚合，收到 {len(self.model_updates)} 个模型更新")
            await self.perform_distributed_aggregation()
        elif len(active_clients) > 0:
            print(f"[SERVER] 尚有 {len(active_clients)} 个活跃客户端，继续等待...")
    
    async def handle_data_collection(self, submission):
        """处理数据征收请求"""
        client_id = submission.client_id
        
        if client_id not in self.client_registry:
            raise HTTPException(status_code=404, detail="客户端未注册")
        
        # 存储高频行为数据
        self.client_registry[client_id]["high_freq_data"] = submission.high_freq_actions
        self.client_registry[client_id]["data_submitted"] = True
        self.client_registry[client_id]["submitted_at"] = datetime.now().isoformat()
        
        print(f"[SERVER] 收到客户端 {client_id} 的高频数据，数量: {len(submission.high_freq_actions)}")
        
        return {"status": "collected", "action_count": len(submission.high_freq_actions)}
    
    async def handle_client_failure(self, client_id: str):
        """处理客户端故障（离线）"""
        print(f"[SERVER] 处理客户端 {client_id} 故障...")

        if client_id not in self.client_registry:
            print(f"[SERVER] 客户端 {client_id} 未注册，无需处理故障")
            return

        original_client_info = self.client_registry[client_id]
        
        # 检查是否有备用客户端可用
        if not self.backup_client_pool:
            print(f"[SERVER] ❌ 没有可用的备用客户端来替代 {client_id}")
            return
        
        backup_client_id = self.backup_client_pool.popleft()  # 从池中取出一个备用客户端
        
        # 检查备用客户端是否在注册表中
        if backup_client_id not in self.backup_client_registry:
            print(f"[SERVER] ❌ 备用客户端 {backup_client_id} 不在注册表中")
            # 将备用客户端放回池中
            self.backup_client_pool.append(backup_client_id)
            return
        
        backup_client_info = self.backup_client_registry[backup_client_id]
        
        print(f"[SERVER] 备用客户端 {backup_client_id} 将替代 {client_id}")

        # 建立映射关系
        self.client_backup_mapping[client_id] = backup_client_id
        self.backup_client_mapping[backup_client_id] = client_id
        backup_client_info["original_client_id"] = client_id

        # 转移数据分片和训练信息
        if "training_info" in original_client_info:
            backup_client_info["training_info"] = original_client_info["training_info"].copy()
            print(f"[SERVER] 已将 {client_id} 的训练信息转移给备用客户端 {backup_client_id}")
        
        # 将备用客户端加入训练队列并标记为训练中
        backup_client_info["status"] = "training"
        backup_client_info["in_queue"] = True
        if backup_client_id not in self.training_queue:
            self.training_queue.append(backup_client_id)
        
        # 为备用客户端创建训练开始事件（如果还没有）
        if backup_client_id not in self.training_start_events:
            self.training_start_events[backup_client_id] = asyncio.Event()
        
        # 触发备用客户端开始训练
        self.training_start_events[backup_client_id].set()
        
        print(f"[SERVER] 备用客户端 {backup_client_id} 已激活并开始训练，替代 {client_id}")
    
    async def initiate_training(self):
        """启动分布式训练"""
        try:
            # 在开始训练前，自动创建备用客户端
            await self.ensure_backup_clients()
            
            registered_clients = list(self.client_registry.keys())
            queue_clients = list(self.training_queue)
            
            if len(self.training_queue) == 0:
                if len(registered_clients) == 0:
                    raise HTTPException(
                        status_code=400, 
                        detail="训练队列为空，且没有已注册的客户端。请先启动客户端并确保客户端已成功注册。"
                    )
                else:
                    # 如果客户端已注册但不在队列中，尝试重新加入队列
                    print(f"[SERVER] 警告: 训练队列为空，但已有 {len(registered_clients)} 个客户端注册。尝试重新加入队列...")
                    for client_id in registered_clients:
                        if client_id not in self.training_queue:
                            self.training_queue.append(client_id)
                            if client_id in self.client_registry:
                                self.client_registry[client_id]["in_queue"] = True
                    print(f"[SERVER] 已将 {len(self.training_queue)} 个客户端重新加入训练队列")
                    
                    # 如果重新加入后队列仍为空，说明有问题
                    if len(self.training_queue) == 0:
                        raise HTTPException(
                            status_code=400,
                            detail=f"训练队列为空。已注册的客户端数量: {len(registered_clients)}。客户端ID列表: {registered_clients}。请确保客户端已启动并成功注册到服务器。如果客户端已启动，请检查客户端日志确认注册是否成功。"
                        )
            
            print(f"[SERVER] 启动分布式训练，参与客户端: {len(self.training_queue)}")
            
            # 检查所有客户端的就位状态
            ready_clients = await self.check_client_readiness()
            
            if len(ready_clients) == 0:
                raise HTTPException(
                    status_code=400, 
                    detail="没有就位的客户端，无法开始训练。请确保客户端已注册并处于就绪状态。"
                )
            
            # 重置模型更新池
            self.model_updates.clear()
            
            # 准备训练指令（包含模型和训练配置）
            # 如果服务器有配置，发送配置信息；否则发送模型类型
            if self.config is None:
                self.config = self._get_default_config()
            
            model_config = ConfigLoader.get_model_config(self.config)
            training_config = ConfigLoader.get_training_config(self.config)
            
            training_info = {
                "model_type": model_config.get("type", "unet"),
                "model_config": model_config.get("config", {}),
                "training_config": training_config.get("config", {}),
                "clients": ready_clients
            }
            
            # 初始化插件管理器（如果还未初始化）
            if self.plugin_manager is None:
                self.plugin_manager = ServerPluginManager(self.config)
            
            # 计算数据分片：根据客户端数量均分数据集
            dataset_config = ConfigLoader.get_dataset_config(self.config)
            dataset_type = dataset_config.get("type")
            
            if not dataset_type:
                raise HTTPException(
                    status_code=500,
                    detail="配置文件中未指定数据集类型。请在配置文件中设置 dataset.type"
                )
            
            # 获取数据集总大小
            try:
                dataset_size = self._get_dataset_size(dataset_type, dataset_config.get("config", {}))
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"获取数据集大小失败: {str(e)}"
                )
            
            if dataset_size == 0:
                raise HTTPException(
                    status_code=500,
                    detail=f"数据集大小为0，无法分配数据分片"
                )
            
            # 计算每个客户端的数据分片
            num_clients = len(ready_clients)
            data_shards = self._calculate_data_shards(dataset_size, num_clients)
            
            print(f"[SERVER] 数据集总大小: {dataset_size}, 客户端数量: {num_clients}")
            for i, (client_id, shard) in enumerate(zip(ready_clients, data_shards)):
                print(f"[SERVER] 客户端 {client_id}: 数据索引 {shard['start']}-{shard['end']} (共 {shard['size']} 个样本)")
            
            # 为每个客户端分配数据分片，并提取实际数据
            print(f"[SERVER] 开始为 {len(ready_clients)} 个客户端提取数据分片...")
            client_data_shards = {}
            for idx, (client_id, shard) in enumerate(zip(ready_clients, data_shards), 1):
                try:
                    print(f"[SERVER] [{idx}/{len(ready_clients)}] 正在为客户端 {client_id} 提取数据分片...")
                    indices = list(range(shard["start"], shard["end"]))
                    # 提取实际数据分片（保存到临时文件）
                    shard_path = await self._extract_data_shard(
                        dataset_type, 
                        dataset_config.get("config", {}), 
                        indices, 
                        client_id
                    )
                    client_data_shards[client_id] = {
                        "indices": indices,
                        "size": shard["size"],
                        "shard_path": shard_path  # 数据分片文件路径
                    }
                    print(f"[SERVER] [{idx}/{len(ready_clients)}] ✓ 客户端 {client_id} 数据分片提取完成")
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    raise HTTPException(
                        status_code=500,
                        detail=f"为客户端 {client_id} 提取数据分片失败: {str(e)}"
                    )
            
            print(f"[SERVER] ✓ 所有客户端数据分片提取完成")
            
            # 更新训练信息，包含数据分片
            training_info["data_shards"] = client_data_shards
            
            # 更新客户端状态
            for client_id in ready_clients:
                if client_id in self.client_registry:
                    self.client_registry[client_id]["status"] = "training"
                    self.client_registry[client_id]["progress"] = 0.0
                    if "training_round" not in self.client_registry[client_id]:
                        self.client_registry[client_id]["training_round"] = 0
                    self.client_registry[client_id]["training_round"] += 1
                    # 存储训练信息（包含数据分片）
                    self.client_registry[client_id]["training_info"] = training_info
                    # 存储数据分片信息（向后兼容）
                    self.client_registry[client_id]["data_shard"] = client_data_shards[client_id]
            
            # 主动向所有就位的客户端发送训练开始指令
            await self.notify_clients_training_start(training_info)
            
            return {
                "status": "training_started",
                "client_count": len(ready_clients),
                "training_info": training_info
            }
        except HTTPException:
            raise
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"启动训练时发生错误: {str(e)}"
            )
    
    async def check_client_readiness(self) -> List[str]:
        """检查客户端就位状态"""
        print(f"[SERVER] 检查 {len(self.training_queue)} 个客户端的就位状态...")
        
        ready_clients = []
        unresponsive_clients = []
        
        # 清除之前的所有就位确认状态
        for client_id in self.client_registry:
            if "readiness_confirmed" in self.client_registry[client_id]:
                del self.client_registry[client_id]["readiness_confirmed"]
            if "readiness_confirmed_at" in self.client_registry[client_id]:
                del self.client_registry[client_id]["readiness_confirmed_at"]
        
        # 为每个客户端重置就位检查事件
        for client_id in list(self.training_queue):
            if client_id in self.readiness_check_events:
                self.readiness_check_events[client_id].clear()
        
        # 向所有客户端发送就位检查请求（通过设置事件，触发客户端的长轮询响应）
        for client_id in list(self.training_queue):
            print(f"[SERVER] 检查客户端 {client_id} 就位状态...")
            
            # 设置事件，通知客户端进行就位检查
            if client_id in self.readiness_check_events:
                self.readiness_check_events[client_id].set()
                print(f"[SERVER] 已向客户端 {client_id} 发送就位检查信号")
        
        # 等待客户端响应（最多等待30秒）
        print("[SERVER] 等待客户端响应就位检查...")
        await asyncio.sleep(30.0)
        
        # 检查哪些客户端已经确认就位
        for client_id in list(self.training_queue):
            client_info = self.client_registry.get(client_id, {})
            
            # 检查客户端是否确认了就位
            if client_info.get("readiness_confirmed", False):
                ready_clients.append(client_id)
                print(f"[SERVER] 客户端 {client_id} 已确认就位")
                
                # 更新客户端状态为就绪
                if client_id in self.client_registry:
                    self.client_registry[client_id]["status"] = "ready"
            else:
                print(f"[SERVER] 客户端 {client_id} 未响应就位检查，从队列中移除")
                unresponsive_clients.append(client_id)
                if client_id in self.training_queue:
                    self.training_queue.remove(client_id)
                if client_id in self.client_registry:
                    self.client_registry[client_id]["in_queue"] = False
                    self.client_registry[client_id]["status"] = "offline"
        
        print(f"[SERVER] 就位检查完成: {len(ready_clients)} 个客户端就位, {len(unresponsive_clients)} 个客户端无响应")
        return ready_clients
    
    async def notify_clients_training_start(self, training_info: Dict):
        """主动向所有客户端发送训练开始指令"""
        print(f"[SERVER] 向 {len(training_info['clients'])} 个客户端发送训练开始指令...")
        
        # 为每个客户端设置训练开始事件，并存储训练信息
        for client_id in training_info['clients']:
            if client_id in self.client_registry:
                # 存储该客户端的训练信息（包含数据分片）
                client_training_info = {
                    "model_type": training_info.get("model_type"),
                    "model_config": training_info.get("model_config", {}),
                    "training_config": training_info.get("training_config", {}),
                    "data_shards": training_info.get("data_shards", {}),
                }
                # 为该客户端存储其专属的训练信息
                self.client_registry[client_id]["training_info"] = client_training_info
                
                if client_id in self.training_start_events:
                    # 设置事件，通知客户端训练已开始
                    self.training_start_events[client_id].set()
                    print(f"[SERVER] 已通知客户端 {client_id} 开始训练（包含数据分片信息）")
        
        print(f"[SERVER] 训练开始指令已发送给所有客户端")

    async def handle_model_update(self, update: ModelUpdate):
        """处理模型更新"""
        client_id = update.client_id
        
        # 检查是否是备用客户端（可能不在主注册表中）
        if client_id not in self.client_registry:
            # 检查是否是备用客户端
            if client_id in self.backup_client_registry:
                client_info = self.backup_client_registry[client_id]
            else:
                raise HTTPException(status_code=404, detail="客户端未注册")
        else:
            client_info = self.client_registry[client_id]
        
        # 从metadata中提取训练指标并更新到客户端注册信息
        metadata = update.metadata or {}
        
        # 更新客户端的训练指标
        if "round" in metadata:
            client_info["training_round"] = max(client_info.get("training_round", 0), metadata["round"])
        if "epochs" in metadata:
            client_info["epoch"] = metadata.get("epochs", client_info.get("epoch", 0))
        if "loss" in metadata:
            client_info["loss"] = metadata["loss"]
        if "accuracy" in metadata:
            client_info["accuracy"] = metadata["accuracy"]
        
        # 如果是备用客户端正在训练，保存训练状态用于复活
        if client_id in self.backup_client_mapping:
            original_client_id = self.backup_client_mapping[client_id]
            self.backup_training_states[client_id] = {
                "model_state_dict": update.model_state_dict,
                "metadata": metadata,
                "data_size": update.data_size,
                "timestamp": time.time()
            }
            print(f"[SERVER] 已保存备用客户端 {client_id} 的训练状态（用于原客户端 {original_client_id} 复活）")
        
        # 保存模型更新（分布式训练中不再区分原型，只有一个模型）
        # 使用原客户端ID（如果是备用客户端）
        actual_client_id = self.backup_client_mapping.get(client_id, client_id)
        self.model_updates.append({
            "client_id": actual_client_id,
            "model_state_dict": update.model_state_dict,
            "data_size": update.data_size,
            "metadata": update.metadata
        })
        
        print(f"[SERVER] 收到客户端 {client_id} 的模型更新，数据量: {update.data_size}")
        print(f"[SERVER] 当前已收到 {len(self.model_updates)} 个模型更新")
        
        return {"status": "received", "update_id": client_id}
    
    
    async def perform_distributed_aggregation(self):
        """执行分布式训练的模型聚合（加权平均）"""
        print("[SERVER] 执行模型聚合...")
        
        if not self.model_updates:
            print("[SERVER] 没有模型更新可用于聚合")
            return {"status": "no_updates"}
        
        # 使用插件管理器进行模型聚合
        if self.plugin_manager is None:
            # 如果还未初始化，从训练信息中获取配置或使用默认配置
            if self.config is None:
                self.config = self._get_default_config()
            self.plugin_manager = ServerPluginManager(self.config)
        
        # 执行聚合
        try:
            aggregated_state = self.plugin_manager.aggregate_models(self.model_updates, self.config)
            
            # 更新全局模型
            self.global_model = self.plugin_manager.get_global_model()
            
            # 清空模型更新
            update_count = len(self.model_updates)
            self.model_updates.clear()
            
            print(f"[SERVER] 模型聚合完成，聚合了 {update_count} 个客户端的模型更新")
            
            # 保存聚合后的模型
            self.save_aggregated_models()
            
            return {
                "status": "aggregated",
                "model_updates_count": update_count
            }
        except Exception as e:
            print(f"[SERVER] 模型聚合失败: {e}")
            import traceback
            traceback.print_exc()
            return {"status": "error", "message": str(e)}
    
    def _get_dataset_size(self, dataset_type: str, dataset_config: Dict[str, Any]) -> int:
        """
        获取数据集总大小
        
        Args:
            dataset_type: 数据集类型（如 "mnist"）
            dataset_config: 数据集配置
            
        Returns:
            数据集大小
        """
        if self.plugin_manager is None:
            # 如果插件管理器未初始化，创建一个临时实例来获取数据集大小
            if self.config is None:
                self.config = self._get_default_config()
            temp_manager = ServerPluginManager(self.config)
        else:
            temp_manager = self.plugin_manager
        
        try:
            # 获取数据集插件并创建临时数据加载器以获取大小
            dataset_class = temp_manager.registry.get_dataset(dataset_type)
            if dataset_class:
                dataset_instance = dataset_class()
                # 创建临时数据加载器（不使用分片）
                temp_dataloader = dataset_instance.create_dataloader(dataset_config)
                return len(temp_dataloader.dataset)
        except Exception as e:
            print(f"[SERVER] 警告: 无法获取数据集大小: {e}")
        
        # 默认值（根据数据集类型）
        default_sizes = {
            "mnist": 60000,
            "cifar10": 50000,
            "anime": 10000  # 示例值
        }
        return default_sizes.get(dataset_type, 10000)
    
    async def _extract_data_shard(self, dataset_type: str, dataset_config: Dict[str, Any], 
                                   indices: List[int], client_id: str) -> str:
        """
        提取数据分片并保存到临时文件
        
        Args:
            dataset_type: 数据集类型
            dataset_config: 数据集配置
            indices: 数据索引列表
            client_id: 客户端ID
            
        Returns:
            数据分片文件路径
        """
        import pickle
        import os
        from pathlib import Path
        import asyncio
        
        # 创建临时目录存储数据分片
        shards_dir = Path(__file__).parent.parent.parent / "data_shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        
        # 优先使用"连续数组打包"格式，避免 per-sample Python 对象导致内存暴涨
        # MNIST / CIFAR10 都能直接拿到 raw uint8 数据，体积小且易序列化
        shard_filename = f"{dataset_type}_{client_id}_{indices[0]}_{indices[-1]}.pkl"
        shard_path = shards_dir / shard_filename

        # 检查文件是否已存在
        if shard_path.exists():
            file_size_mb = os.path.getsize(shard_path) / (1024 * 1024)
            print(f"[SERVER] 数据分片已存在，跳过提取: {shard_path} ({file_size_mb:.2f} MB)")
            return str(shard_path)

        shard_payload = None
        try:
            if dataset_type in ("mnist", "cifar10"):
                from torchvision import datasets as tv_datasets
                import numpy as np
                root = dataset_config.get("root", "./data")
                
                print(f"[SERVER] 正在加载 {dataset_type} 数据集（可能需要下载）...")

                # 将同步的数据集加载操作放到线程池中执行，避免阻塞事件循环
                loop = asyncio.get_event_loop()
                
                def load_dataset():
                    if dataset_type == "mnist":
                        ds = tv_datasets.MNIST(root=root, train=True, download=True, transform=None)
                        # ds.data: torch.uint8 [N, 28, 28], ds.targets: torch.int64 [N]
                        images = ds.data[indices].numpy().astype(np.uint8, copy=False)
                        labels = ds.targets[indices].numpy().astype(np.int64, copy=False)
                        data_info = {"channels": 1, "dataset_type": "image", "raw_shape": [28, 28]}
                    else:
                        ds = tv_datasets.CIFAR10(root=root, train=True, download=True, transform=None)
                        # ds.data: np.uint8 [N, 32, 32, 3], ds.targets: list[int]
                        images = np.asarray(ds.data)[indices].astype(np.uint8, copy=False)
                        labels = np.asarray(ds.targets, dtype=np.int64)[indices]
                        data_info = {"channels": 3, "dataset_type": "image", "raw_shape": [32, 32]}
                    return images, labels, data_info
                
                # 在线程池中执行数据集加载
                images, labels, data_info = await loop.run_in_executor(None, load_dataset)
                
                print(f"[SERVER] 数据集加载完成，正在打包数据分片...")

                shard_payload = {
                    "format": "tensor_pack_v1",
                    "dataset_type": dataset_type,
                    "indices": indices,
                    "images": images,
                    "labels": labels,
                    "data_info": data_info,
                }
        except Exception as e:
            print(f"[SERVER] 警告: 使用连续数组打包失败，将回退到逐样本导出: {e}")

        if shard_payload is None:
            # 回退：逐样本导出（兼容 Anime 等自定义数据集）
            print(f"[SERVER] 使用回退模式提取数据分片（逐样本导出）...")
            import numpy as np
            
            # 将数据集加载操作放到线程池中执行
            loop = asyncio.get_event_loop()
            
            def load_dataset_samples():
                # 获取数据集插件
                dataset_class = self.plugin_manager.registry.get_dataset(dataset_type)
                if dataset_class is None:
                    raise ValueError(f"未找到数据集插件: {dataset_type}")

                dataset_instance = dataset_class()
                full_dataloader = dataset_instance.create_dataloader(dataset_config, indices=None)
                full_dataset = full_dataloader.dataset

                shard_data = []
                print(f"[SERVER] 开始提取数据分片(回退模式)，共 {len(indices)} 个样本...")
                for i, idx in enumerate(indices):
                    try:
                        data_item = full_dataset[idx]
                        if isinstance(data_item, tuple):
                            image, label = data_item
                            if hasattr(image, 'cpu'):
                                image = image.cpu().numpy()
                            if hasattr(label, 'cpu'):
                                label = label.cpu().numpy() if hasattr(label, 'numpy') else label.item()
                            shard_data.append((image, label))
                        else:
                            if hasattr(data_item, 'cpu'):
                                shard_data.append(data_item.cpu().numpy())
                            else:
                                shard_data.append(data_item)
                        if (i + 1) % 1000 == 0:
                            print(f"[SERVER] 已提取 {i + 1}/{len(indices)} 个样本...")
                    except Exception as e:
                        print(f"[SERVER] 警告: 提取索引 {idx} 的数据时出错: {e}")
                
                return shard_data, dataset_instance.get_data_info()
            
            # 在线程池中执行数据集加载
            shard_data, data_info = await loop.run_in_executor(None, load_dataset_samples)

            shard_payload = {
                "format": "sample_list_v1",
                "dataset_type": dataset_type,
                "indices": indices,
                "data": shard_data,
                "data_info": data_info,
            }

        with open(shard_path, 'wb') as f:
            pickle.dump(shard_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        file_size_mb = os.path.getsize(shard_path) / (1024 * 1024)
        sample_cnt = len(indices)
        fmt = shard_payload.get("format", "unknown") if isinstance(shard_payload, dict) else "unknown"
        print(f"[SERVER] ✓ 已提取数据分片: {shard_path} (样本: {sample_cnt}, 格式: {fmt}, {file_size_mb:.2f} MB)")
        return str(shard_path)
    
    def _calculate_data_shards(self, dataset_size: int, num_clients: int) -> List[Dict[str, int]]:
        """
        计算数据分片，将数据集均分给多个客户端
        
        Args:
            dataset_size: 数据集总大小
            num_clients: 客户端数量
            
        Returns:
            数据分片列表，每个元素包含 start, end, size
        """
        shards = []
        samples_per_client = dataset_size // num_clients
        remainder = dataset_size % num_clients
        
        start = 0
        for i in range(num_clients):
            # 前 remainder 个客户端多分配一个样本
            size = samples_per_client + (1 if i < remainder else 0)
            end = start + size
            
            shards.append({
                "start": start,
                "end": end,
                "size": size
            })
            
            start = end
        
        return shards
    
    def _get_default_config(self) -> Dict:
        """获取默认配置"""
        return {
            "model": {
                "type": "unet",
                "config": {
                    "in_ch": 1,
                    "out_ch": 1,
                    "time_emb_dim": 128,
                    "base_dim": 128
                }
            }
        }
    
    def save_aggregated_models(self):
        """保存聚合后的模型"""
        import os
        import pickle
        from datetime import datetime
        
        # 创建模型保存目录
        models_dir = "./aggregated_models"
        os.makedirs(models_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{models_dir}/aggregated_models_{timestamp}.pkl"
        
        # 准备保存的数据（分布式训练只需要保存全局模型）
        save_data = {
            "model": self.global_model.state_dict() if self.global_model is not None else None,
            "timestamp": timestamp
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"[SERVER] 聚合模型已保存到: {filename}")
    
    async def get_model_info(self):
        """获取模型信息"""
        return {
            "client_count": len(self.client_registry),
            "training_queue_size": len(self.training_queue),
            "global_model_available": self.global_model is not None
        }
    
    async def start(self):
        """启动服务器异步服务"""
        if self.monitor_task is None or self.monitor_task.done():
            self.monitor_task = asyncio.create_task(self.status_monitor())
            print("[SERVER] 状态监控任务已启动")

    async def stop(self):
        """停止服务器异步服务"""
        if self.monitor_task and not self.monitor_task.done():
            self.monitor_task.cancel()
            try:
                await self.monitor_task
            except asyncio.CancelledError:
                pass
            finally:
                self.monitor_task = None
        print("[SERVER] 状态监控任务已停止")

    async def status_monitor(self):
        """监控客户端状态"""
        while True:
            try:
                current_time = time.time()
                
                # 创建客户端副本以避免运行时修改错误
                clients_copy = dict(self.client_registry)
                
                # 检查超时的客户端
                for client_id, client_info in clients_copy.items():
                    last_seen = client_info.get("last_heartbeat", 0)
                    
                    # 如果客户端超过1个检查间隔没有响应，则标记为离线
                    if current_time - last_seen > self.status_check_interval * 1:
                        # 检查是否已经记录过此客户端的超时
                        if client_id not in self.offline_clients:
                            # 标记为离线
                            original_info = self.client_registry.get(client_id)
                            if original_info:
                                # 检查客户端是否正在训练（有训练信息且状态为training）
                                is_training = (original_info.get("status") == "training" and 
                                             original_info.get("training_info") is not None)
                                
                                # 标记为离线
                                original_info["status"] = "offline"
                                
                                # 从训练队列中移除
                                if client_id in self.training_queue:
                                    try:
                                        self.training_queue.remove(client_id)
                                    except ValueError:
                                        pass
                                
                                # 标记为不在队列中
                                original_info["in_queue"] = False
                                
                                # 只有在客户端正在训练时才触发故障转移
                                if is_training:
                                    print(f"[SERVER] 客户端 {client_id} 训练中离线，触发故障转移")
                                    try:
                                        await self.handle_client_failure(client_id)
                                    except Exception as e:
                                        print(f"[SERVER] 故障转移失败: {e}")
                                        import traceback
                                        traceback.print_exc()
                                else:
                                    # 如果客户端还没开始训练就离线了，只标记为离线，不触发故障转移
                                    print(f"[SERVER] 客户端 {client_id} 离线（未开始训练），等待其主动联系")
                            
                            # 添加到已处理的离线客户端集合
                            self.offline_clients.add(client_id)
                    else:
                        # 如果客户端响应了，且之前被标记为离线，检查是否需要恢复
                        if client_id in self.offline_clients:
                            # 客户端重新上线，从离线集合中移除
                            self.offline_clients.remove(client_id)
                            if client_id in self.client_registry:
                                # 如果客户端状态是offline，但心跳恢复了，可能是网络波动
                                if self.client_registry[client_id].get("status") == "offline":
                                    # 检查是否有备用客户端在服务
                                    if client_id in self.client_backup_mapping:
                                        print(f"[SERVER] 客户端 {client_id} 重新上线，但备用客户端正在服务，等待客户端主动复活")
                                    else:
                                        # 没有备用客户端，直接恢复状态
                                        self.client_registry[client_id]["status"] = "idle"
                                        print(f"[SERVER] 客户端 {client_id} 重新上线，状态已恢复")
                        
                        # 重置超时计数
                        if client_id in self.client_timeout_counts:
                            del self.client_timeout_counts[client_id]
                
                # 定期清理已离线的客户端集合，避免无限增长
                active_client_ids = set(self.client_registry.keys())
                self.offline_clients = {cid for cid in self.offline_clients if cid in active_client_ids}
                
                # 等待下一个检查周期
                await asyncio.sleep(self.status_check_interval)
                
            except Exception as e:
                print(f"[SERVER] 状态监控出错: {e}")
                import traceback
                traceback.print_exc()
                await asyncio.sleep(self.status_check_interval)
    
    async def ensure_backup_clients(self):
        """确保有足够的备用客户端（在开始训练前调用）"""
        # 计算需要的备用客户端数量：队列客户端数量的20%，最少1个
        queue_size = len(self.training_queue)
        required_backup_count = max(1, int(queue_size * 0.2))
        
        # 计算当前可用的备用客户端数量
        available_backup_count = len([bid for bid in self.backup_client_pool 
                                      if self.backup_client_registry.get(bid, {}).get("status") == "idle"])
        
        # 需要创建的备用客户端数量
        need_create = required_backup_count - available_backup_count
        
        if need_create <= 0:
            print(f"[SERVER] 备用客户端充足: 需要 {required_backup_count} 个，已有 {available_backup_count} 个")
            return
        
        print(f"[SERVER] 开始创建备用客户端: 需要 {required_backup_count} 个，已有 {available_backup_count} 个，将创建 {need_create} 个")
        
        # 获取服务器URL（用于备用客户端连接）
        server_url = os.getenv("SERVER_URL", "http://localhost:8000")
        
        # 获取配置文件路径
        config_path = None
        if hasattr(self, '_config_path'):
            config_path = self._config_path
        if not config_path:
            # 尝试默认路径
            default_paths = [
                os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml"),
                "/app/Framework/config/config.yaml",
            ]
            for path in default_paths:
                abs_path = os.path.abspath(path)
                if os.path.exists(abs_path):
                    config_path = abs_path
                    break
        
        # 创建备用客户端进程
        created_count = 0
        for i in range(need_create):
            backup_client_id = f"backup_client_{int(time.time())}_{i}"
            
            try:
                # 使用 subprocess 启动备用客户端
                result = await self._start_backup_client_process(
                    backup_client_id=backup_client_id,
                    server_url=server_url,
                    config_path=config_path
                )
                
                if result.get("status") == "started":
                    created_count += 1
                    print(f"[SERVER] ✓ 备用客户端 {backup_client_id} 创建成功 (PID: {result.get('pid')})")
                else:
                    print(f"[SERVER] ✗ 备用客户端 {backup_client_id} 创建失败: {result.get('message')}")
                    
            except Exception as e:
                print(f"[SERVER] ✗ 创建备用客户端 {backup_client_id} 时出错: {e}")
        
        print(f"[SERVER] 备用客户端创建完成: 成功创建 {created_count}/{need_create} 个")
        
        # 等待备用客户端注册（最多等待30秒）
        print(f"[SERVER] 等待备用客户端注册...")
        max_wait_time = 30
        wait_interval = 2
        waited_time = 0
        
        while waited_time < max_wait_time:
            current_backup_count = len([bid for bid in self.backup_client_pool 
                                       if self.backup_client_registry.get(bid, {}).get("status") == "idle"])
            if current_backup_count >= required_backup_count:
                print(f"[SERVER] ✓ 备用客户端注册完成: {current_backup_count} 个已就绪")
                break
            await asyncio.sleep(wait_interval)
            waited_time += wait_interval
            print(f"[SERVER] 等待中... ({waited_time}/{max_wait_time}秒) 当前备用客户端: {current_backup_count}")
        
        if waited_time >= max_wait_time:
            print(f"[SERVER] ⚠ 警告: 备用客户端注册超时，当前备用客户端数量: {len(self.backup_client_pool)}")
    
    async def _start_backup_client_process(self, backup_client_id: str, server_url: str, 
                                           config_path: Optional[str] = None) -> Dict:
        """启动备用客户端进程（优先使用Docker容器，否则使用Python进程）"""
        try:
            # 首先尝试使用Docker启动容器
            docker_result = await self._start_backup_client_docker(backup_client_id, server_url, config_path)
            if docker_result.get("status") == "started":
                return docker_result
            
            # 如果Docker启动失败，回退到Python进程方式
            print(f"[SERVER] Docker启动失败，回退到Python进程方式: {docker_result.get('message', '未知错误')}")
            return await self._start_backup_client_python(backup_client_id, server_url, config_path)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "status": "error",
                "message": f"启动备用客户端失败: {str(e)}"
            }
    
    async def _start_backup_client_docker(self, backup_client_id: str, server_url: str, 
                                          config_path: Optional[str] = None) -> Dict:
        """使用Docker容器启动备用客户端"""
        try:
            # 计算项目路径（从容器内路径推断宿主机路径）
            current_file = Path(__file__).resolve()
            framework_dir = current_file.parent.parent
            project_root = framework_dir.parent
            
            # 检测是否在Docker容器内
            is_in_docker = os.path.exists("/.dockerenv") or os.path.exists("/app")
            
            if not is_in_docker:
                # 不在Docker容器内，无法使用Docker命令
                return {
                    "status": "error",
                    "message": "服务器不在Docker容器内，无法启动Docker客户端容器"
                }
            
            # 检查docker命令是否可用，以及Docker socket是否挂载
            try:
                result = subprocess.run(
                    ["docker", "version"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=5
                )
                if result.returncode != 0:
                    return {
                        "status": "error",
                        "message": "Docker命令不可用，请确保容器挂载了Docker socket: -v /var/run/docker.sock:/var/run/docker.sock"
                    }
            except (FileNotFoundError, subprocess.TimeoutExpired):
                return {
                    "status": "error",
                    "message": "Docker命令未找到或超时，请确保容器挂载了Docker socket"
                }
            
            # 检查Docker socket是否可访问
            if not os.path.exists("/var/run/docker.sock"):
                return {
                    "status": "error",
                    "message": "Docker socket未挂载，请在docker-compose.yml中添加: -v /var/run/docker.sock:/var/run/docker.sock"
                }
            
            # 获取网络名称（从环境变量或默认值）
            network_name = os.getenv("DOCKER_NETWORK", "distributed-training-net")
            
            # 获取客户端镜像名称
            client_image_name = os.getenv("CLIENT_IMAGE_NAME", "distributed-training-client:latest")
            
            # 检查镜像是否存在
            result = subprocess.run(
                ["docker", "images", "-q", client_image_name],
                capture_output=True,
                text=True,
                timeout=5
            )
            if not result.stdout.strip():
                # 镜像不存在，尝试构建
                print(f"[SERVER] 客户端镜像不存在，正在构建...")
                # 获取宿主机项目根目录用于构建（在挂载目录之前获取）
                build_host_root = os.getenv("HOST_PROJECT_ROOT")
                if not build_host_root:
                    # 尝试通过docker inspect获取
                    try:
                        inspect_result = subprocess.run(
                            ["docker", "inspect", "--format", "{{range .Mounts}}{{if eq .Destination \"/app/Framework\"}}{{.Source}}{{end}}{{end}}", "distributed-training-server"],
                            capture_output=True,
                            text=True,
                            timeout=5
                        )
                        if inspect_result.returncode == 0 and inspect_result.stdout.strip():
                            build_host_root = os.path.dirname(inspect_result.stdout.strip())
                        else:
                            build_host_root = str(project_root)
                    except:
                        build_host_root = str(project_root)
                else:
                    build_host_root = os.path.abspath(build_host_root) if not os.path.isabs(build_host_root) else build_host_root
                
                build_result = subprocess.run(
                    ["docker", "build", "-f", "Dockerfile.client", "-t", client_image_name, "."],
                    cwd=build_host_root,
                    timeout=300,  # 5分钟超时
                    capture_output=True,
                    text=True
                )
                if build_result.returncode != 0:
                    return {
                        "status": "error",
                        "message": f"镜像构建失败: {build_result.stderr[:200]}"
                    }
            
            # 构建容器名称
            container_name = f"distributed-backup-{backup_client_id}"
            
            # 检查容器是否已存在
            result = subprocess.run(
                ["docker", "ps", "-a", "--filter", f"name={container_name}", "--format", "{{.Names}}"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if container_name in result.stdout:
                # 容器已存在，先删除
                subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=10)
            
            # 构建docker run命令
            cmd = [
                "docker", "run", "-d",
                "--name", container_name,
                "--network", network_name,
            ]
            
            # 检测GPU并添加支持
            try:
                gpu_check = subprocess.run(
                    ["nvidia-smi"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=3
                )
                if gpu_check.returncode == 0:
                    cmd.extend(["--gpus", "all"])
            except:
                pass  # 没有GPU，继续
            
            # 挂载必要的目录
            # 注意：在Docker容器内执行docker命令时，需要使用宿主机的路径
            # 从环境变量获取宿主机项目根目录
            host_project_root = os.getenv("HOST_PROJECT_ROOT")
            
            if not host_project_root:
                # 如果环境变量未设置，尝试通过docker inspect获取挂载的源路径
                try:
                    # 获取当前容器的挂载信息
                    inspect_result = subprocess.run(
                        ["docker", "inspect", "--format", "{{range .Mounts}}{{if eq .Destination \"/app/Framework\"}}{{.Source}}{{end}}{{end}}", "distributed-training-server"],
                        capture_output=True,
                        text=True,
                        timeout=5
                    )
                    if inspect_result.returncode == 0 and inspect_result.stdout.strip():
                        # 获取到挂载源路径，提取项目根目录（Framework的父目录）
                        framework_mount = inspect_result.stdout.strip()
                        host_project_root = os.path.dirname(framework_mount)
                    else:
                        # 如果无法获取，使用默认值（当前目录）
                        host_project_root = os.getenv("PWD", ".")
                except:
                    # 如果docker inspect失败，使用默认值
                    host_project_root = os.getenv("PWD", ".")
            
            # 确保使用绝对路径
            if not os.path.isabs(host_project_root):
                host_project_root = os.path.abspath(host_project_root)
            
            cmd.extend(["-v", f"{host_project_root}/Framework:/app/Framework"])
            cmd.extend(["-v", f"{host_project_root}/local_data_shards:/app/local_data_shards"])
            
            # 环境变量
            env_vars = [
                ("SERVER_URL", server_url),
                ("CLIENT_ID", backup_client_id),
            ]
            
            if config_path:
                # 转换为容器内路径
                if config_path.startswith("/app/"):
                    container_config_path = config_path
                else:
                    # 假设配置文件在 Framework/config/ 目录下
                    config_name = os.path.basename(config_path)
                    container_config_path = f"/app/Framework/config/{config_name}"
                env_vars.append(("CONFIG_PATH", container_config_path))
            
            # 添加环境变量
            for key, value in env_vars:
                cmd.extend(["-e", f"{key}={value}"])
            
            # 镜像名
            cmd.append(client_image_name)
            
            # 执行docker run命令
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                container_id = result.stdout.strip()
                return {
                    "status": "started",
                    "pid": None,  # Docker容器没有PID
                    "container_id": container_id,
                    "container_name": container_name,
                    "message": f"备用客户端 {backup_client_id} Docker容器启动成功"
                }
            else:
                return {
                    "status": "error",
                    "message": f"Docker启动失败: {result.stderr[:200]}"
                }
                
        except subprocess.TimeoutExpired:
            return {
                "status": "error",
                "message": "Docker命令执行超时"
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "status": "error",
                "message": f"Docker启动异常: {str(e)}"
            }
    
    async def _start_backup_client_python(self, backup_client_id: str, server_url: str, 
                                          config_path: Optional[str] = None) -> Dict:
        """使用Python进程启动备用客户端（回退方案）"""
        try:
            # 计算项目路径
            current_file = Path(__file__).resolve()
            framework_dir = current_file.parent.parent
            project_root = framework_dir.parent
            
            # 构建启动命令
            python_exe = sys.executable
            client_script = str(framework_dir / "run_client.py")
            
            cmd = [python_exe, client_script, "--server-url", server_url, "--client-id", backup_client_id]
            if config_path:
                cmd.extend(["--config", config_path])
            
            # 设置环境变量
            env = os.environ.copy()
            env["PYTHONPATH"] = str(framework_dir) + os.pathsep + str(project_root)
            env["SERVER_URL"] = server_url
            
            # 启动进程（在后台运行，不阻塞）
            proc = subprocess.Popen(
                cmd,
                cwd=str(project_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
            )
            
            return {
                "status": "started",
                "pid": proc.pid,
                "message": f"备用客户端 {backup_client_id} Python进程启动成功"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Python进程启动失败: {str(e)}"
            }