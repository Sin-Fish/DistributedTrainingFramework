import asyncio
import json
import hashlib
import time
import sys
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from collections import Counter, defaultdict
import socket

import numpy as np
import requests

from .data_processor import DataProcessor
from .communication import CommunicationModule
from .training import TrainingModule
from .plugin_manager import ClientPluginManager

# 添加Framework目录到路径，以便导入插件
framework_dir = os.path.join(os.path.dirname(__file__), '..')
if framework_dir not in sys.path:
    sys.path.insert(0, framework_dir)


# ==================== 客户端核心类 ====================
class DistributedClient:
    """分布式训练客户端"""
    
    def __init__(self, 
                 server_url: str = None,  # 从环境变量或参数获取，而不是默认值
                 client_id: Optional[str] = None,
                 data_path: Optional[str] = None,
                 privacy_level: str = "medium"):
        
        # 如果没有提供server_url，则从环境变量获取，否则使用默认值
        if server_url is None:
            server_url = os.getenv("SERVER_URL", "http://host.docker.internal:8000")
        
        self.server_url = server_url.rstrip("/")
        self.client_id = client_id or self._generate_client_id()
        self.data_path = Path(data_path) if data_path else None
        self.privacy_level = privacy_level
        
        # 初始化组件
        self.data_processor = DataProcessor(privacy_level)
        self.communication = CommunicationModule(self.server_url, self.client_id, self.data_processor)
        
        # 插件系统和配置（稍后通过load_config初始化）
        self.config = None
        self.plugin_manager = None
        self.training = None
        
        print(f"""
        ╔══════════════════════════════════════╗
        ║     分布式训练客户端启动            ║
        ╠══════════════════════════════════════╣
        ║ 客户端ID: {self.client_id:<25} ║
        ║ 服务器: {self.server_url:<25} ║
        ║ 隐私级别: {privacy_level:<25} ║
        ╚══════════════════════════════════════╝
        """)
    
    def _generate_client_id(self) -> str:
        """生成客户端ID"""
        hostname = socket.gethostname()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"client_{hostname}_{timestamp}"
    
    def load_data(self, data_path: Optional[str] = None):
        """加载数据"""
        self.data_processor.load_data(data_path)
    
    def process_raw_data(self) -> List[str]:
        """处理原始数据，生成行为字符串"""
        return self.data_processor.process_raw_data()
    
    def get_data_fingerprint(self) -> str:
        """生成数据指纹（用于验证数据一致性）"""
        return self.data_processor.get_data_fingerprint()
    
    def get_high_frequency_actions(self, top_k: int = 50) -> List[str]:
        """获取最高频的行为字符串"""
        return self.data_processor.get_high_frequency_actions(top_k)
    
    def load_config(self, config_path: Optional[str] = None, config_dict: Optional[Dict] = None):
        """
        加载配置
        
        Args:
            config_path: 配置文件路径（YAML格式）
            config_dict: 配置字典（如果提供，将使用此配置）
        """
        # 设置导入路径
        framework_dir = os.path.join(os.path.dirname(__file__), '..')
        project_root = os.path.join(framework_dir, '..')
        if framework_dir not in sys.path:
            sys.path.insert(0, framework_dir)
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        
        try:
            from Framework.common.config_loader import ConfigLoader
        except ImportError:
            from common.config_loader import ConfigLoader
        
        if config_dict is not None:
            self.config = config_dict
        elif config_path:
            self.config = ConfigLoader.load_from_file(config_path)
        else:
            # 尝试从默认路径加载
            default_config_path = os.path.join(
                os.path.dirname(__file__), "..", "config", "config.yaml"
            )
            if os.path.exists(default_config_path):
                self.config = ConfigLoader.load_from_file(default_config_path)
                print(f"[CLIENT] 从默认路径加载配置: {default_config_path}")
            else:
                # 使用环境变量或默认配置
                env_config = ConfigLoader.load_from_env()
                if env_config:
                    self.config = env_config
                else:
                    # 使用默认配置
                    self.config = self._get_default_config()
                    print("[CLIENT] 使用默认配置")
        
        # 初始化插件管理器
        self.plugin_manager = ClientPluginManager(self.config)
        
        # 初始化训练模块
        self.training = TrainingModule(self.config)
        self.training.initialize_from_config(self.config)
        
        print("[CLIENT] 配置加载完成")
    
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
            },
            "dataset": {
                "type": "mnist",
                "config": {
                    "root": "./data",
                    "batch_size": 256,
                    "image_size": 32,
                    "num_workers": 4
                }
            },
            "training": {
                "strategy": "diffusion",
                "config": {
                    "timesteps": 1000,
                    "epochs_per_round": 3,
                    "learning_rate": 2e-4,
                    "optimizer": "AdamW",
                    "scheduler": "adaptive"
                }
            }
        }
    
    # ==================== 分布式训练通信接口 ====================
    def register_to_server(self) -> bool:
        """向服务器报到"""
        # 检查是否使用插件数据集
        dataset_config = self.config.get("dataset", {}) if self.config else {}
        use_plugin_dataset = dataset_config.get("type") is not None
        
        if use_plugin_dataset:
            # 获取数据集信息
            dataset_type = dataset_config.get("type")
            # 注意：不再在客户端获取数据集大小，由服务器统一计算和分发
            # 客户端只需要告诉服务器数据集类型即可
            print(f"[CLIENT] 向服务器报到，数据集类型: {dataset_type} (大小由服务器统一计算)")
            
            dataset_info = {
                "dataset_type": dataset_type,
                "sample_count": 0  # 占位符，服务器会通过插件系统获取实际大小
            }
            return self.communication.register_to_server(use_plugin_dataset=True, dataset_info=dataset_info)
        else:
            # 使用用户行为数据
            return self.communication.register_to_server(use_plugin_dataset=False)
    
    def submit_high_freq_data(self, top_k: int = 50) -> bool:
        """提交高频数据（保留用于兼容性，分布式训练中可能不需要）"""
        return self.communication.submit_high_freq_data(top_k)

    def send_status_update(self, status: str, progress: Optional[float] = None) -> bool:
        """向服务器发送状态更新"""
        return self.communication.send_status_update(status, progress)
    
    def submit_model_updates(self):
        """提交模型更新到服务器"""
        local_model = self.training.local_model
        if local_model is None:
            print("[CLIENT] 没有训练好的模型可提交")
            return False
        data_size = self.training.data_size
        return self.communication.submit_model_updates(
            local_model, 
            self.training.current_round, 
            self.training.epochs_per_round,
            data_size
        )

    def start_heartbeat(self, interval: int = 30):
        """启动心跳线程"""
        self.communication.start_heartbeat(interval)
    
    # ==================== 训练指令监听 ====================

    # ==================== 主流程控制 ====================
    def run_full_pipeline(self, data_path: Optional[str] = None):
        """运行完整的客户端流程"""
        print("\n" + "="*60)
        print("开始运行分布式训练客户端完整流程")
        print("="*60)
        
        # 1. 加载配置和初始化插件系统（优先执行，以便判断使用哪种数据源）
        if not self.config or not self.plugin_manager:
            print("[CLIENT] 加载配置和初始化插件...")
            self.load_config()  # 从配置文件或环境变量加载
        
        # 2. 检查配置中是否指定了数据集插件
        dataset_config = self.config.get("dataset", {})
        use_plugin_dataset = dataset_config.get("type") is not None
        
        if use_plugin_dataset:
            # 使用插件系统的数据集（如MNIST、CIFAR10等）
            print("[CLIENT] 使用插件系统数据集进行扩散模型训练")
            print(f"[CLIENT] 数据集类型: {dataset_config.get('type')}")
        else:
            # 使用用户行为数据（旧流程）
            print("[CLIENT] 使用用户行为数据进行训练")
            # 1. 加载数据
            self.load_data(data_path)
            # 2. 处理数据
            self.process_raw_data()
        
        # 3. 向服务器报到
        if not self.register_to_server():
            print("[CLIENT] 报到失败，退出流程")
            return
        
        # 4. 启动心跳
        self.start_heartbeat()
        
        # 5. 等待服务器发起就位检查
        print("[CLIENT] 等待服务器发起就位检查...")
        readiness_response = self.communication.check_readiness()
        if not readiness_response:
            print("[CLIENT] 就位检查失败，退出流程")
            return
        
        print("[CLIENT] 就位检查完成")
        
        # 6. 等待训练开始信号
        print("[CLIENT] 等待服务器训练开始指令...")
        training_response = self.communication.wait_for_training_start()
        if not training_response or training_response.get("status") != "training_start":
            print("[CLIENT] 未收到训练开始指令，退出流程")
            return
        
        # 从响应中提取训练信息
        training_info = training_response.get("training_info", {})
        if not training_info:
            print("[CLIENT] 警告: 训练信息为空，使用默认配置")
        
        # 7. 开始本地训练
        print("[CLIENT] 开始本地训练...")
        self.communication.send_status_update("training", 0.0)
        
        # 从训练信息中提取数据分片（服务器统一分发）
        data_shards = training_info.get("data_shards", {})
        client_data_shard = data_shards.get(self.client_id, {})
        shard_path = client_data_shard.get("shard_path")
        data_indices = client_data_shard.get("indices")
        
        # 下载数据分片到本地
        local_shard_path = None
        if shard_path:
            # 创建本地临时目录存储数据分片
            import os
            local_shards_dir = os.path.join(os.path.dirname(__file__), "..", "..", "local_data_shards")
            os.makedirs(local_shards_dir, exist_ok=True)
            
            # 本地文件名（使用客户端ID和数据集类型）
            dataset_type = self.config.get("dataset", {}).get("type", "unknown")
            local_filename = f"{dataset_type}_{self.client_id}.pkl"
            local_shard_path = os.path.join(local_shards_dir, local_filename)
            
            # 下载数据分片
            if self.communication.download_data_shard(shard_path, local_shard_path):
                print(f"[CLIENT] ✓ 数据分片已下载到本地: {local_shard_path}")
            else:
                print(f"[CLIENT] ⚠️  数据分片下载失败，将使用索引模式（会加载完整数据集）")
                local_shard_path = None
        else:
            print(f"[CLIENT] ⚠️  警告: 未收到数据分片路径，将使用索引模式（会加载完整数据集）")
        
        if data_indices:
            print(f"[CLIENT] ✓ 使用服务器分配的数据分片: {len(data_indices)} 个样本 (索引范围: {min(data_indices) if data_indices else 0}-{max(data_indices) if data_indices else 0})")
        else:
            print(f"[CLIENT] ⚠️  警告: 未收到数据分片信息，将使用完整数据集（这不是预期行为）")
        
        # 使用插件系统创建模型和数据加载器
        model = self.plugin_manager.create_model()
        # 如果成功下载了数据分片，使用本地分片文件；否则使用索引模式
        train_loader = self.plugin_manager.create_dataloader(
            indices=data_indices if local_shard_path is None else None,
            local_shard_path=local_shard_path
        )
        
        # 设置训练环境
        self.training.setup_training(model, train_loader, self.config)
        
        # 执行训练
        avg_loss = self.training.train_for_rounds()
        print(f"[CLIENT] 训练完成，平均损失: {avg_loss:.6f}")
        
        # 8. 提交模型更新
        self.submit_model_updates()
        
        # 训练和模型上传完成后更新状态为完成
        self.communication.send_status_update("finished", 1.0)
        
        print("\n" + "="*60)
        print("客户端流程完成！")
        print("="*60)


# ==================== 命令行接口 ====================
def main():
    """主函数，处理命令行参数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="分布式训练客户端")
    parser.add_argument("--server", dest="server_url", type=str, default=None,
                       help="服务器URL，默认从环境变量获取")
    parser.add_argument("--client-id", dest="client_id", type=str, default=None,
                       help="客户端ID，如果不提供则自动生成")
    parser.add_argument("--data", dest="data_path", type=str, default=None,
                       help="数据文件路径（JSON或JSONL格式）")
    parser.add_argument("--privacy", dest="privacy_level", type=str, default="medium",
                       choices=["low", "medium", "high"], help="隐私保护级别")
    parser.add_argument("--simulate", action="store_true", help="使用模拟数据")
    parser.add_argument("--register-only", action="store_true", help="仅注册不训练")
    
    args = parser.parse_args()
    
    # 创建客户端实例
    # 构建 server_url：优先使用参数，其次环境变量，最后默认值
    server_url = args.server_url or os.getenv("SERVER_URL", "http://host.docker.internal:8000")
    
    # 构建 data_path：优先使用命令行参数，其次从环境变量构建，最后为None
    data_path = args.data_path
    if not data_path:
        # 尝试从环境变量构建数据路径
        data_dir = os.getenv("DATA_DIR")
        data_file = os.getenv("DATA_FILE")
        if data_dir and data_file:
            data_path = os.path.join(data_dir, data_file)
            print(f"[CLIENT] 从环境变量构建数据路径: {data_path}")
        elif data_file:
            # 如果只有文件名，尝试在当前目录或常见数据目录查找
            possible_paths = [
                data_file,
                os.path.join("/app/data/input", data_file),
                os.path.join("./data", data_file),
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    data_path = path
                    print(f"[CLIENT] 找到数据文件: {data_path}")
                    break
    
    client = DistributedClient(
        server_url=server_url,
        client_id=args.client_id,
        data_path=data_path,
        privacy_level=args.privacy_level,
    )
    
    # 使用模拟数据（如果指定）
    if args.simulate:
        client.data_processor._generate_simulated_data()
    
    # 运行流程
    if args.register_only:
        # 仅注册
        client.load_data(args.data_path)
        client.process_raw_data()
        client.register_to_server()
        client.start_heartbeat()
        client.submit_high_freq_data()
        print("\n[CLIENT] 仅注册模式完成，客户端保持运行...")
        
        # 保持运行
        try:
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            print("\n[CLIENT] 客户端停止")
    else:
        # 完整流程
        client.run_full_pipeline(args.data_path)


if __name__ == "__main__":
    # 在启动时检查关键依赖
    print("[CLIENT] 检查运行环境...")
    
    # 检查 PyTorch
    try:
        import torch
        print(f"[CLIENT] ✓ PyTorch 已安装，版本: {torch.__version__}")
        print(f"[CLIENT]   - Python 路径: {sys.executable}")
        print(f"[CLIENT]   - PyTorch 路径: {torch.__file__}")
        print(f"[CLIENT]   - CUDA 可用: {torch.cuda.is_available()}")
        
        # 详细检查CUDA状态
        if "+cpu" in torch.__version__:
            print(f"[CLIENT]   ⚠️  检测到CPU版本的PyTorch ({torch.__version__})")
            print(f"[CLIENT]     需要在当前Python环境中安装CUDA版本的PyTorch")
            print(f"[CLIENT]     命令: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
        elif "cu" in torch.__version__:
            cuda_version_in_name = torch.__version__.split("+")[-1] if "+" in torch.__version__ else "未知"
            print(f"[CLIENT]   ✓ PyTorch包含CUDA支持: {cuda_version_in_name}")
        
        if torch.cuda.is_available():
            print(f"[CLIENT]   - CUDA 版本: {torch.version.cuda}")
            print(f"[CLIENT]   - GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"[CLIENT]     GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"[CLIENT]       显存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
        else:
            print(f"[CLIENT]   ⚠️  未检测到CUDA，将使用CPU训练（速度较慢）")
            if "+cpu" not in torch.__version__:
                print(f"[CLIENT]     可能是CUDA驱动或cuDNN未正确安装")
                print(f"[CLIENT]     请检查: nvidia-smi 是否显示GPU")
            else:
                print(f"[CLIENT]     当前PyTorch版本为CPU版本，需要重新安装CUDA版本")
                print(f"[CLIENT]     卸载命令: pip uninstall torch torchvision torchaudio -y")
                print(f"[CLIENT]     安装命令: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
    except ImportError as e:
        print(f"[CLIENT] ❌ PyTorch 未安装或导入失败: {e}")
        print(f"[CLIENT]   请检查 Docker 镜像是否正确安装了 PyTorch")
        print(f"[CLIENT]   尝试运行: pip install torch")
        sys.exit(1)
    
    # 检查 transformers
    try:
        import transformers
        print(f"[CLIENT] ✓ transformers 已安装，版本: {transformers.__version__}")
        # 测试 transformers 是否能检测到 PyTorch
        from transformers import AutoModel
        print(f"[CLIENT] ✓ transformers.AutoModel 可以导入")
    except ImportError as e:
        print(f"[CLIENT] ❌ transformers 未安装或导入失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[CLIENT] ⚠️  transformers 导入时出现问题: {e}")
        print(f"[CLIENT]   这可能是 PyTorch 安装问题导致的")
    
    # 检查 sentence-transformers
    try:
        print(f"[CLIENT] ✓ sentence-transformers 已安装")
    except ImportError as e:
        print(f"[CLIENT] ❌ sentence-transformers 未安装: {e}")
        sys.exit(1)
    
    print("[CLIENT] 环境检查完成，启动客户端...\n")
    
    main()