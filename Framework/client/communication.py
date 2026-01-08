import requests
import torch
import torch.nn as nn
import numpy as np
import json
import os
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import threading
import time
from collections import defaultdict
from .data_processor import DataProcessor


class CommunicationModule:
    """通信模块，处理与服务器的通信"""
    
    def __init__(self, server_url: str, client_id: str, data_processor: DataProcessor):
        self.server_url = server_url.rstrip("/")
        self.client_id = client_id
        self.data_processor = data_processor
        
        # 分布式训练状态（保留用于后续扩展）
        
        # 通信状态
        self.is_registered = False
        self.last_heartbeat = time.time()
        self.request_timeout = 60  # 增加请求超时时间，以适应长轮询
    
    def register_to_server(self, use_plugin_dataset: bool = False, dataset_info: Optional[Dict[str, Any]] = None) -> bool:
        """
        向服务器报到
        
        Args:
            use_plugin_dataset: 是否使用插件数据集（如MNIST、CIFAR10等）
            dataset_info: 数据集信息字典，包含 dataset_type 和 sample_count
        """
        print("[CLIENT] 向服务器报到...")
        
        if use_plugin_dataset and dataset_info:
            # 使用插件数据集的情况
            dataset_type = dataset_info.get("dataset_type", "unknown")
            sample_count = dataset_info.get("sample_count", 0)
            
            # 基于数据集类型和配置生成指纹
            import hashlib
            fingerprint_data = f"{dataset_type}_{sample_count}"
            fingerprint = hashlib.md5(fingerprint_data.encode()).hexdigest()
            
            payload = {
                "client_id": self.client_id,
                "data_fingerprint": fingerprint,
                "sample_count": sample_count,  # 0 表示由服务器统一计算
                "dataset_type": dataset_type  # 告诉服务器数据集类型
            }
        else:
            # 使用用户行为数据的情况（旧逻辑）
            # 确保数据已处理
            if not self.data_processor.behavior_strings:
                self.data_processor.process_raw_data()
            
            fingerprint = self.data_processor.get_data_fingerprint()
            
            payload = {
                "client_id": self.client_id,
                "data_fingerprint": fingerprint,
                "sample_count": len(self.data_processor.behavior_strings)
            }
        
        try:
            response = requests.post(
                f"{self.server_url}/api/client/register",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"[CLIENT] 报到成功: {data}")
                self.is_registered = True
                return True
            else:
                print(f"[CLIENT] 报到失败: {response.status_code} - {response.text}")
                return False
        except Exception as e:
            print(f"[CLIENT] 报到异常: {e}")
            return False
    def submit_high_freq_data(self, top_k: int = 50) -> bool:
        """提交高频数据（保留用于兼容性，分布式训练可能不需要）"""
        print("[CLIENT] 提交高频数据...")
        
        high_freq = self.data_processor.get_high_frequency_actions(top_k)
        
        payload = {
            "client_id": self.client_id,
            "high_freq_actions": high_freq,
            "sample_count": len(self.data_processor.behavior_strings)
        }
        
        try:
            response = requests.post(
                f"{self.server_url}/api/data/collect",
                json=payload,
                timeout=self.request_timeout  # 使用更长的超时时间
            )
            
            if response.status_code == 200:
                print(f"[CLIENT] 高频数据提交成功: {response.json()}")
                return True
            else:
                print(f"[CLIENT] 高频数据提交失败: {response.status_code} - {response.text}")
                return False
                
        except requests.exceptions.Timeout:
            print(f"[CLIENT] 提交高频数据超时 (超过{self.request_timeout}秒)")
            return False
        except Exception as e:
            print(f"[CLIENT] 提交高频数据时发生错误: {e}")
            return False
    
    def send_status_update(self, status: str, progress: Optional[float] = None) -> bool:
        """向服务器发送状态更新"""
        # 更新当前状态，以便心跳线程可以发送正确的状态
        self.current_status = status
        
        payload = {
            "client_id": self.client_id,
            "status": status,
            "progress": progress
        }
        
        try:
            response = requests.post(
                f"{self.server_url}/api/client/status",
                json=payload,
                timeout=self.request_timeout  # 使用更长的超时时间
            )
            
            if response.status_code == 200:
                self.last_heartbeat = time.time()
                return True
            return False
            
        except requests.exceptions.Timeout:
            print(f"[CLIENT] 状态更新超时 (超过{self.request_timeout}秒)")
            return False
        except Exception as e:
            print(f"[CLIENT] 状态更新失败: {e}")
            return False

    def check_readiness(self):
        """检查客户端就位状态"""
        print(f"[CLIENT] 等待服务器发起就位检查...")
        
        try:
            # 等待服务器发起就位检查（长轮询）
            response = requests.get(
                f"{self.server_url}/api/client/wait-readiness-check?client_id={self.client_id}",
                timeout=360  # 6分钟超时，给服务器足够时间
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"[CLIENT] 收到服务器就位检查指令: {data['message']}")
                
                # 确认就位状态
                confirm_response = requests.post(
                    f"{self.server_url}/api/client/confirm-readiness?client_id={self.client_id}",
                    timeout=10
                )
                
                if confirm_response.status_code == 200:
                    confirm_data = confirm_response.json()
                    print(f"[CLIENT] 客户端 {self.client_id} 就位确认成功")
                    return True
                else:
                    print(f"[CLIENT] 就位确认失败: {confirm_response.status_code}")
                    return False
            else:
                print(f"[CLIENT] 等待就位检查指令失败: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"[CLIENT] 等待就位检查时发生错误: {e}")
            return False

    def wait_for_training_start(self, max_retries=5):
        """等待服务器训练开始指令（支持重试）"""
        print("[CLIENT] 等待服务器训练开始指令...")
        
        for attempt in range(max_retries):
            try:
                # 使用更长的超时时间（5分钟），因为服务器可能需要提取数据分片
                response = requests.get(
                    f"{self.server_url}/api/training/wait",
                    params={"client_id": self.client_id},
                    timeout=300  # 5分钟超时，给服务器足够时间提取数据分片
                )
                
                if response.status_code == 200:
                    data = response.json()
                    if data.get("status") == "training_start":
                        print(f"[CLIENT] 收到服务器训练开始指令!")
                        return data
                    elif data.get("status") == "timeout":
                        # 服务器端超时，继续重试
                        print(f"[CLIENT] 等待超时，重试中... ({attempt + 1}/{max_retries})")
                        continue
                    else:
                        print(f"[CLIENT] 未收到训练开始指令: {data}")
                        return None
                else:
                    print(f"[CLIENT] 等待训练开始失败: {response.status_code}")
                    if attempt < max_retries - 1:
                        print(f"[CLIENT] 重试中... ({attempt + 1}/{max_retries})")
                        time.sleep(5)  # 等待5秒后重试
                        continue
                    return None
                    
            except requests.exceptions.Timeout:
                print(f"[CLIENT] 等待超时，重试中... ({attempt + 1}/{max_retries})")
                if attempt < max_retries - 1:
                    time.sleep(5)  # 等待5秒后重试
                    continue
                else:
                    print(f"[CLIENT] 等待训练开始时超时（已重试 {max_retries} 次）")
                    return None
            except Exception as e:
                print(f"[CLIENT] 等待训练开始时发生错误: {e}")
                if attempt < max_retries - 1:
                    print(f"[CLIENT] 重试中... ({attempt + 1}/{max_retries})")
                    time.sleep(5)  # 等待5秒后重试
                    continue
                return None
        
        print(f"[CLIENT] 等待训练开始失败（已重试 {max_retries} 次）")
        return None
    
    def submit_model_updates(self, local_model: nn.Module, current_round: int, epochs: int, data_size: int) -> bool:
        """提交模型更新到服务器（分布式训练只有一个模型）"""
        print("[CLIENT] 提交模型更新...")
        
        # 获取模型状态
        # 注意：如果模型没有get_state_dict方法，使用默认的state_dict()
        if hasattr(local_model, 'get_state_dict'):
            state_dict = local_model.get_state_dict()
        else:
            # 使用默认的state_dict()，并立即转换为numpy以节省内存
            raw_state_dict = local_model.state_dict()
            state_dict = {}
            for k, v in raw_state_dict.items():
                # 立即转换为numpy，避免保留tensor引用
                if isinstance(v, torch.Tensor):
                    state_dict[k] = v.cpu().detach().numpy()
                else:
                    state_dict[k] = v
            del raw_state_dict  # 立即删除原始tensor字典
        
        # 立即清理模型状态字典，避免在内存中保留多个副本
        # 直接在deep_clean中处理，然后删除原始state_dict
        print(f"[CLIENT] 正在提交模型更新，数据量: {data_size}")
        print(f"[CLIENT] 请求将发送到: {self.server_url}/api/model/update")
        
        try:
            # 直接清理state_dict，避免创建中间payload对象
            cleaned_state_dict = self.deep_clean_for_json(state_dict)
            # 删除原始state_dict以释放内存
            del state_dict
            
            # 构建最终的payload（只包含清理后的数据）
            cleaned_payload = {
                "client_id": self.client_id,
                "model_state_dict": cleaned_state_dict,
                "data_size": data_size,
                "metadata": {
                    "round": current_round,
                    "epochs": epochs,
                    "data_points": data_size,
                    "submitted_at": datetime.now().isoformat()
                }
            }
            
            # 在发送请求前输出信息
            print(f"[CLIENT] 正在发送POST请求到服务器...")
            
            response = requests.post(
                f"{self.server_url}/api/model/update",
                json=cleaned_payload,
                timeout=60  # 增加超时时间
            )
            
            # 发送后立即删除cleaned_payload以释放内存
            del cleaned_payload
            del cleaned_state_dict
            
            print(f"[CLIENT] 服务器响应状态码: {response.status_code}")
            print(f"[CLIENT] 服务器响应内容: {response.text}")
            
            if response.status_code == 200:
                result = response.json()
                print(f"[CLIENT] 模型更新提交成功: {result}")
                return True
            else:
                print(f"[CLIENT] 模型更新提交失败: {response.status_code}")
                return False
                
        except requests.exceptions.Timeout:
            print(f"[CLIENT] 提交模型更新超时 (超过60秒)")
            return False
        except requests.exceptions.RequestException as e:
            print(f"[CLIENT] 提交模型更新时发生网络错误: {e}")
            return False
        except Exception as e:
            print(f"[CLIENT] 提交模型更新时发生错误: {e}")
            return False
    
    def deep_clean_for_json(self, obj):
        """
        递归地遍历数据结构，将所有numpy/torch类型转换为Python原生类型。
        确保整个对象可以被json.dumps()序列化。
        """
        # 处理numpy标量 (int64, float32等)
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        
        # 处理numpy数组：转换为列表并递归清理
        if isinstance(obj, np.ndarray):
            # 特别处理空数组或标量数组
            if obj.size == 0:
                return []
            if obj.ndim == 0:  # 标量数组，如 np.array(42)
                return self.deep_clean_for_json(obj.item())
            # 递归处理多维数组
            return [self.deep_clean_for_json(item) for item in obj]
        
        # 处理PyTorch张量：先转numpy，再递归清理
        if hasattr(torch, 'Tensor') and isinstance(obj, torch.Tensor):
            # 确保在CPU上并转为numpy
            cpu_obj = obj.cpu() if obj.is_cuda else obj
            return self.deep_clean_for_json(cpu_obj.detach().numpy())
        
        # 处理列表和元组：递归清理每个元素
        if isinstance(obj, (list, tuple)):
            return [self.deep_clean_for_json(item) for item in obj]
        
        # 处理字典：递归清理键和值
        if isinstance(obj, dict):
            cleaned_dict = {}
            for key, value in obj.items():
                # 键也必须是字符串（JSON要求）
                cleaned_key = str(key) if not isinstance(key, str) else key
                cleaned_dict[cleaned_key] = self.deep_clean_for_json(value)
            return cleaned_dict
        
        # 对于其他类型（str, int, float, bool, None），直接返回
        return obj

    def download_data_shard(self, shard_path: str, local_save_path: str) -> bool:
        """
        从服务器下载数据分片
        
        Args:
            shard_path: 服务器上的分片文件路径（用于API调用）
            local_save_path: 本地保存路径
            
        Returns:
            是否下载成功
        """
        import os
        
        print(f"[CLIENT] 开始下载数据分片...")
        try:
            # 使用更长的超时时间，并添加连接超时
            response = requests.get(
                f"{self.server_url}/api/data/download-shard",
                params={"client_id": self.client_id},
                timeout=(30, 600),  # (连接超时30秒, 读取超时600秒)
                stream=True
            )
            
            if response.status_code == 200:
                # 确保目录存在
                os.makedirs(os.path.dirname(local_save_path), exist_ok=True)
                
                # 获取文件总大小（如果服务器提供了Content-Length）
                total_size = int(response.headers.get('content-length', 0))
                
                # 流式保存文件（避免一次性把大文件读入内存）
                downloaded = 0
                chunk_size = 1024 * 1024  # 1MB chunks
                last_progress_time = time.time()
                
                with open(local_save_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            
                            # 每5秒或每10MB打印一次进度
                            current_time = time.time()
                            if total_size > 0:
                                progress = (downloaded / total_size) * 100
                                if current_time - last_progress_time >= 5 or downloaded % (10 * 1024 * 1024) == 0:
                                    print(f"[CLIENT] 下载进度: {progress:.1f}% ({downloaded / (1024 * 1024):.2f} MB / {total_size / (1024 * 1024):.2f} MB)")
                                    last_progress_time = current_time
                            else:
                                if current_time - last_progress_time >= 5:
                                    print(f"[CLIENT] 已下载: {downloaded / (1024 * 1024):.2f} MB")
                                    last_progress_time = current_time
                
                file_size_mb = os.path.getsize(local_save_path) / (1024 * 1024)
                print(f"[CLIENT] ✓ 数据分片下载成功: {local_save_path} ({file_size_mb:.2f} MB)")
                return True
            else:
                print(f"[CLIENT] ✗ 数据分片下载失败: {response.status_code} - {response.text}")
                return False
                
        except requests.exceptions.Timeout as e:
            print(f"[CLIENT] ✗ 下载超时: {e}")
            return False
        except requests.exceptions.ConnectionError as e:
            print(f"[CLIENT] ✗ 连接错误: {e}")
            return False
        except Exception as e:
            print(f"[CLIENT] ✗ 下载数据分片时发生错误: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def start_heartbeat(self, interval: int = 15):
        """启动心跳线程"""
        self.current_status = "idle"  # 添加一个状态变量来跟踪当前状态
        
        def heartbeat_loop():
            while True:
                time.sleep(interval)
                # 发送当前状态而不是固定的idle状态
                self.send_status_update(self.current_status)
        
        heartbeat_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        heartbeat_thread.start()
        print(f"[CLIENT] 心跳线程已启动，间隔: {interval}秒")