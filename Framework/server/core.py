import os
# 设置环境变量以禁用tokenizers并行处理警告
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import asyncio
import json
import hashlib
import time
import pickle
import os
import zipfile
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Any
from collections import defaultdict, deque

import numpy as np
from fastapi import HTTPException, status
from fastapi.responses import JSONResponse, FileResponse

# 机器学习相关导入（延迟导入）
from ml_models import SimpleLSTM
from models import ModelUpdate, ClientStatus


class FederatedServerCore:
    def __init__(self):
        # 状态管理
        self.client_registry: Dict[str, Dict] = {}  # 客户端注册表
        self.training_queue: deque = deque()  # 训练队列
        self.status_check_interval = 60  # 状态检查间隔(秒)
        
        # 分布式训练状态
        self.global_model = None  # 全局模型（分布式训练中通常只有一个模型）
        self.model_updates: List[Dict] = []  # 模型更新池（存储所有客户端的更新）
        
        # 嵌入模型（保留用于后续扩展，分布式训练可能不需要）
        self.embedding_model = None
        self.embedding_model_hash = None
        self.embedding_dim = 384
        
        # 训练状态跟踪
        self.training_start_events: Dict[str, asyncio.Event] = {}  # 用于跟踪客户端训练开始事件
        self.readiness_check_events: Dict[str, asyncio.Event] = {}  # 用于跟踪客户端就位检查事件
        
        # 跟踪客户端训练完成状态
        self.client_training_status: Dict[str, str] = {}  # 跟踪客户端当前状态（training/finished等）
        
        # 跟踪已标记为离线的客户端，避免重复打印
        self.offline_clients: set = set()
        
        # 跟踪客户端超时次数，多次超时后移除客户端
        self.client_timeout_counts: Dict[str, int] = {}
        
        # 初始化时尝试加载本地模型
        self._initialize_embedding_model()
        
        # 状态监控任务 - 将在 start() 中启动
        self.monitor_task: Optional[asyncio.Task] = None
    
    def _initialize_embedding_model(self):
        """初始化嵌入模型，优先从本地加载"""
        model_name = "all-MiniLM-L6-v2"
        model_dir = f"./models/{model_name}"
        
        print(f"[SERVER] 初始化嵌入模型...")
        
        # 检查是否可以导入SentenceTransformer
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            print(f"[SERVER] 无法导入SentenceTransformer: {e}")
            print("[SERVER] 请运行 'pip install -r requirements.txt' 安装依赖")
            raise HTTPException(
                status_code=500,
                detail=f"无法导入SentenceTransformer: {e}"
            )
        
        if os.path.exists(model_dir):
            try:
                print(f"[SERVER] 从本地加载模型: {model_dir}")
                self.embedding_model = SentenceTransformer(model_dir)
                
                # 计算并存储模型哈希
                self.embedding_model_hash = self._compute_model_hash(model_dir)
                print(f"[SERVER] 本地模型加载成功，哈希: {self.embedding_model_hash[:16]}")
            except Exception as e:
                print(f"[SERVER] 从本地加载模型失败: {e}，将重新下载")
                self._download_model_sync(model_name)
        else:
            print(f"[SERVER] 本地模型不存在: {model_dir}，开始下载")
            self._download_model_sync(model_name)

    def _compute_model_hash(self, model_path: str) -> str:
        """计算模型目录的哈希值"""
        import hashlib
        import os
        
        hash_obj = hashlib.sha256()
        
        for root, dirs, files in os.walk(model_path):
            for file in sorted(files):
                file_path = os.path.join(root, file)
                with open(file_path, 'rb') as f:
                    while chunk := f.read(8192):
                        hash_obj.update(chunk)
        
        return hash_obj.hexdigest()

    def _download_model_sync(self, model_name: str):
        """同步下载模型，优先尝试从本地加载"""
        try:
            print(f"[SERVER] 正在加载嵌入模型 {model_name}...")
            
            models_dir = "./models"
            os.makedirs(models_dir, exist_ok=True)
            
            # 检查是否可以导入SentenceTransformer
            from sentence_transformers import SentenceTransformer
            
            model_path = f"{models_dir}/{model_name}"
            
            # 首先尝试从本地路径加载
            if os.path.exists(model_path):
                print(f"[SERVER] 从本地路径加载模型: {model_path}")
                model = SentenceTransformer(model_path)
            else:
                print(f"[SERVER] 本地模型不存在: {model_path}，尝试在线下载...")
                
                # 下载模型
                model = SentenceTransformer(model_name)
                model.save(f"{models_dir}/{model_name}")
                print(f"[SERVER] 模型下载完成，保存至 {models_dir}/{model_name}")
            
            # 加载模型
            self.embedding_model = model
            
            # 计算并存储模型哈希
            self.embedding_model_hash = self._compute_model_hash(f"{models_dir}/{model_name}")
            print(f"[SERVER] 模型哈希: {self.embedding_model_hash[:16]}")
            
        except Exception as e:
            print(f"[SERVER] 加载模型失败: {e}")
            print(f"[SERVER] 尝试使用备用方案...")
            
            # 如果下载失败，使用随机嵌入作为备用方案
            try:
                import numpy as np
                
                class MockSentenceTransformer:
                    def __init__(self):
                        self.embedding_dim = 384  # all-MiniLM-L6-v2的维度
                        print(f"[SERVER] 已创建随机嵌入生成器，服务器将继续运行")
                    
                    def encode(self, sentences, **kwargs):
                        import numpy as np
                        # 返回随机向量作为嵌入
                        embedding_dim = 384  # all-MiniLM-L6-v2的维度
                        embeddings = np.random.rand(len(sentences), embedding_dim).astype(np.float32)
                        return embeddings
                
                self.embedding_model = MockSentenceTransformer()
                self.embedding_model_hash = "fallback_model"
                
                print("[SERVER] 已创建随机嵌入生成器，服务器将继续运行")
                
            except Exception as e2:
                print(f"[SERVER] 备用方案也失败了: {e2}")
                raise HTTPException(
                    status_code=500, 
                    detail=f"无法加载模型: {e}，备用方案也失败: {e2}"
                )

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
                "last_seen": datetime.now().isoformat()
            })
            
            # 验证嵌入模型一致性
            if hasattr(req, 'embedding_hash') and req.embedding_hash != self.embedding_model_hash:
                print(f"[SERVER] 客户端 {client_id} 嵌入模型哈希不匹配")
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "status": "error",
                        "message": "嵌入模型版本不匹配，请更新模型",
                        "server_model_hash": self.embedding_model_hash,
                        "client_model_hash": req.embedding_hash
                    }
                )
            
            return {"status": "updated", "client_id": client_id}
        
        # 新客户端注册
        client_info = {
            "id": client_id,
            "data_fingerprint": req.data_fingerprint,
            "embedding_version": req.embedding_version,
            "sample_count": req.sample_count,
            "status": "idle",
            "registered_at": datetime.now().isoformat(),
            "last_heartbeat": time.time(),
            "last_seen": datetime.now().isoformat(),
            "training_round": 0,
            "in_queue": False
        }
        
        self.client_registry[client_id] = client_info
        
        # 为客户端创建训练开始事件和就位检查事件
        self.training_start_events[client_id] = asyncio.Event()
        self.readiness_check_events[client_id] = asyncio.Event()
        
        # 验证嵌入模型一致性
        if hasattr(req, 'embedding_hash') and req.embedding_hash != self.embedding_model_hash:
            print(f"[SERVER] 客户端 {client_id} 嵌入模型哈希不匹配")
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "status": "error",
                    "message": "嵌入模型版本不匹配，请更新模型",
                    "server_model_hash": self.embedding_model_hash,
                    "client_model_hash": req.embedding_hash
                }
            )
        
        # 验证数据格式（这里可以添加更复杂的验证逻辑）
        if req.sample_count < 100:
            return JSONResponse(
                status_code=status.HTTP_206_PARTIAL_CONTENT,
                content={
                    "status": "warning",
                    "message": "数据量较少，可能影响训练效果",
                    "client_id": client_id,
                    "model_hash": self.embedding_model_hash
                }
            )
        
        # 自动加入训练队列（根据你的策略可调整）
        if not client_info["in_queue"]:
            self.training_queue.append(client_id)
            client_info["in_queue"] = True
        
        print(f"[SERVER] 客户端 {client_id} 报到成功，样本数: {req.sample_count}")
        return {
            "status": "registered", 
            "client_id": client_id, 
            "queue_position": len(self.training_queue),
            "model_hash": self.embedding_model_hash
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
            await self.perform_federated_averaging()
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
    
    
    async def initiate_training(self):
        """启动联邦训练"""
        if len(self.training_queue) == 0:
            raise HTTPException(status_code=400, detail="训练队列为空")
        
        print(f"[SERVER] 启动联邦训练，参与客户端: {len(self.training_queue)}")
        
        # 首先使用客户端发回的聚类中心进行第二次聚类，生成全局原型
        await self.aggregate_client_prototypes()
        
        if self.global_prototypes is None:
            raise HTTPException(status_code=400, detail="请先生成全局原型")
        
        # 然后检查所有客户端的就位状态
        ready_clients = await self.check_client_readiness()
        
        if len(ready_clients) == 0:
            return {
                "status": "error",
                "message": "没有就位的客户端，无法开始训练"
            }
        
        # 重置模型更新池
        self.model_updates.clear()
        
        # 准备训练指令
        training_info = {
            "prototypes": self.global_prototypes.tolist() if self.global_prototypes is not None else None,
            "prototype_labels": self.prototype_labels,
            "model_arch": "SimpleLSTM",
            "model_config": {
                "input_size": 384,
                "hidden_size": 128,
                "output_size": 100
            },
            "clients": ready_clients,
            "model_hash": self.embedding_model_hash
        }
        
        # 更新客户端状态
        for client_id in ready_clients:
            if client_id in self.client_registry:
                self.client_registry[client_id]["status"] = "training"
                self.client_registry[client_id]["progress"] = 0.0
                self.client_registry[client_id]["training_round"] += 1
        
        # 主动向所有就位的客户端发送训练开始指令
        await self.notify_clients_training_start(training_info)
        
        return {
            "status": "training_started",
            "client_count": len(ready_clients),
            "training_info": training_info
        }
    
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
        
        # 为每个客户端设置训练开始事件
        for client_id in training_info['clients']:
            if client_id in self.client_registry:
                if client_id in self.training_start_events:
                    # 设置事件，通知客户端训练已开始
                    self.training_start_events[client_id].set()
                    print(f"[SERVER] 已通知客户端 {client_id} 开始训练")
        
        print(f"[SERVER] 训练开始指令已发送给所有客户端")

    async def handle_model_update(self, update: ModelUpdate):
        """处理模型更新"""
        client_id = update.client_id
        
        if client_id not in self.client_registry:
            raise HTTPException(status_code=404, detail="客户端未注册")
        
        # 保存模型更新（分布式训练中不再区分原型，只有一个模型）
        self.model_updates.append({
            "client_id": client_id,
            "model_state_dict": update.model_state_dict,
            "data_size": update.data_size,
            "metadata": update.metadata
        })
        
        print(f"[SERVER] 收到客户端 {client_id} 的模型更新，数据量: {update.data_size}")
        print(f"[SERVER] 当前已收到 {len(self.model_updates)} 个模型更新")
        
        return {"status": "received", "update_id": client_id}
    
    
    async def perform_federated_averaging(self):
        """执行分布式训练的模型聚合（加权平均）"""
        print("[SERVER] 执行模型聚合...")
        
        if not self.model_updates:
            print("[SERVER] 没有模型更新可用于聚合")
            return {"status": "no_updates"}
        
        # 获取第一个更新的模型状态作为基准
        base_state = self.model_updates[0]["model_state_dict"]
        
        # 创建平均状态字典
        avg_state = {}
        for key in base_state:
            # 计算加权平均
            weighted_sum = None
            total_weight = 0
            
            for update in self.model_updates:
                weight = update["data_size"]  # 使用数据量作为权重
                value = np.array(update["model_state_dict"][key])
                
                if weighted_sum is None:
                    weighted_sum = value * weight
                else:
                    weighted_sum += value * weight
                
                total_weight += weight
            
            avg_state[key] = weighted_sum / total_weight
        
        # 保存聚合后的模型状态（TODO: 需要根据实际模型类型创建和加载）
        # self.global_model.load_state_dict(avg_state)
        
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
        
        # 准备保存的数据
        models_state_dict = {}
        for proto_id, model in self.global_models.items():
            models_state_dict[proto_id] = model.state_dict()
        
        save_data = {
            "models": models_state_dict,
            "prototypes": self.global_prototypes.tolist() if self.global_prototypes is not None else None,
            "prototype_labels": self.prototype_labels,
            "timestamp": timestamp,
            "n_prototypes": self.n_prototypes
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"[SERVER] 聚合模型已保存到: {filename}")
    
    async def test_aggregated_models(self):
        """使用测试数据测试聚合后的模型"""
        print("[SERVER] 开始测试聚合模型...")
        
        # 查找最新的测试数据文件
        test_data_dir = "./test_data"
        if not os.path.exists(test_data_dir):
            print(f"[SERVER] 测试数据目录不存在: {test_data_dir}")
            return
        
        # 获取所有jsonl格式的测试数据文件
        test_files = [f for f in os.listdir(test_data_dir) if f.endswith('.jsonl')]
        if not test_files:
            print(f"[SERVER] 在 {test_data_dir} 中未找到测试数据文件")
            return
        
        # 选择最新的测试数据文件
        latest_test_file = max(
            [os.path.join(test_data_dir, f) for f in test_files],
            key=os.path.getctime
        )
        
        # 查找最新保存的聚合模型文件
        aggregated_models_dir = "./aggregated_models"
        if not os.path.exists(aggregated_models_dir):
            print(f"[SERVER] 聚合模型目录不存在: {aggregated_models_dir}")
            return
        
        model_files = [f for f in os.listdir(aggregated_models_dir) if f.endswith('.pkl')]
        if not model_files:
            print(f"[SERVER] 在 {aggregated_models_dir} 中未找到聚合模型文件")
            return
        
        # 选择最新的模型文件
        latest_model_file = max(
            [os.path.join(aggregated_models_dir, f) for f in model_files],
            key=os.path.getctime
        )
        
        print(f"[SERVER] 使用测试数据: {latest_test_file}")
        print(f"[SERVER] 使用聚合模型: {latest_model_file}")
        
        # 导入测试模块并运行测试
        try:
            from test_model import test_aggregated_model
            loop = asyncio.get_event_loop()
            # 在线程池中运行测试，避免阻塞服务器
            await loop.run_in_executor(None, test_aggregated_model, latest_test_file, latest_model_file)
            
            print("[SERVER] 模型测试完成")
        except ImportError:
            print("[SERVER] 无法导入测试模块 test_model.py")
        except Exception as e:
            print(f"[SERVER] 模型测试过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
    
    async def get_model_info(self):
        """获取模型信息"""
        return {
            "model_hash": self.embedding_model_hash,
            "embedding_dim": self.embedding_dim,
            "model_available": self.embedding_model is not None,
            "prototypes_count": len(self.prototype_labels) if self.prototype_labels else 0,
            "client_count": len(self.client_registry),
            "training_queue_size": len(self.training_queue)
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
                    
                    # 如果客户端超过3个心跳间隔没有响应，则标记为离线
                    if current_time - last_seen > self.status_check_interval * 3:
                        # 检查是否已经记录过此客户端的超时
                        if client_id not in self.offline_clients:
                            # 增加超时计数
                            self.client_timeout_counts[client_id] = self.client_timeout_counts.get(client_id, 0) + 1
                            
                            # 如果超时次数超过3次，则从注册表和队列中移除客户端
                            if self.client_timeout_counts[client_id] >= 3:
                                print(f"[SERVER] 客户端 {client_id} 连续超时，取消注册并从队列中移除")
                                
                                # 从训练队列中移除
                                if client_id in self.training_queue:
                                    try:
                                        self.training_queue.remove(client_id)
                                    except ValueError:
                                        pass  # 已经被移除
                                
                                # 从注册表中移除
                                if client_id in self.client_registry:
                                    del self.client_registry[client_id]
                                
                                # 从其他跟踪集合中移除
                                if client_id in self.client_finished_prototypes:
                                    del self.client_finished_prototypes[client_id]
                                if client_id in self.client_expected_prototypes_count:
                                    del self.client_expected_prototypes_count[client_id]
                                if client_id in self.client_prototypes:
                                    del self.client_prototypes[client_id]
                                
                                # 重置超时计数
                                if client_id in self.client_timeout_counts:
                                    del self.client_timeout_counts[client_id]
                                
                                # 添加到已处理的离线客户端集合
                                self.offline_clients.add(client_id)
                            else:
                                print(f"[SERVER] 客户端 {client_id} 超时，标记为离线 ({self.client_timeout_counts[client_id]}/3)")
                                
                                # 更新原始记录
                                original_info = self.client_registry.get(client_id)
                                if original_info:
                                    original_info["status"] = "offline"
                                    
                                    # 从训练队列中移除
                                    if client_id in self.training_queue:
                                        try:
                                            self.training_queue.remove(client_id)
                                        except ValueError:
                                            pass  # 已经被移除
                                    
                                    # 标记为不在队列中
                                    original_info["in_queue"] = False
                    else:
                        # 如果客户端响应了，重置超时计数
                        if client_id in self.client_timeout_counts:
                            del self.client_timeout_counts[client_id]
                
                # 定期清理已离线的客户端集合，避免无限增长
                active_client_ids = set(self.client_registry.keys())
                self.offline_clients = {cid for cid in self.offline_clients if cid in active_client_ids}
                
                # 等待下一个检查周期
                await asyncio.sleep(self.status_check_interval)
                
            except Exception as e:
                print(f"[SERVER] 状态监控出错: {e}")
                await asyncio.sleep(self.status_check_interval)
    
    async def download_model(self):
        """下载嵌入模型"""
        model_name = "all-MiniLM-L6-v2"  # 硬编码模型名称
        model_dir = f"./models/{model_name}"
        
        if not os.path.exists(model_dir):
            raise HTTPException(status_code=404, detail="模型文件不存在")
        
        # 创建临时ZIP文件
        temp_dir = tempfile.mkdtemp()
        zip_path = os.path.join(temp_dir, f"{model_name}.zip")
        
        # 压缩模型目录
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(model_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arc_path = os.path.relpath(file_path, model_dir)
                    zipf.write(file_path, arc_path)
        
        return FileResponse(
            zip_path,
            media_type='application/zip',
            headers={"Content-Disposition": f"attachment; filename={model_name}.zip"}
        )