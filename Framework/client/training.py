"""
训练模块，使用插件系统进行训练
"""
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, Dict, Any
from torch.utils.data import DataLoader

import sys
import os
from pathlib import Path

# 尝试导入tqdm，如果没有则使用简单的进度显示
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    # 简单的进度条替代
    def tqdm(iterable, desc=None, total=None, **kwargs):
        return iterable

# 设置导入路径
current_file = Path(__file__).resolve()
framework_dir = current_file.parent.parent
project_root = framework_dir.parent
sys.path.insert(0, str(framework_dir))
sys.path.insert(0, str(project_root))

try:
    from Framework.common.plugin_loader import get_plugin_loader
    from Framework.common.registry import PluginRegistry
    from Framework.common.config_loader import ConfigLoader
except ImportError:
    from common.plugin_loader import get_plugin_loader
    from common.registry import PluginRegistry
    from common.config_loader import ConfigLoader


class TrainingModule:
    """训练模块，处理本地模型训练（使用插件系统）"""
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化训练模块
        
        Args:
            config: 训练配置字典
        """
        # 加载所有插件
        get_plugin_loader()
        self.registry = PluginRegistry()
        self.config = config or {}
        
        # 训练状态
        self.is_training = False
        self.current_round = 0
        self.epochs_per_round = 3  # 默认值
        self.local_model: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler = None
        self.train_loader: Optional[DataLoader] = None
        self.data_size = 0
        
        # 训练策略实例
        self.strategy_instance = None
        self.device = None
    
    def initialize_from_config(self, config: Dict[str, Any]):
        """
        从配置初始化训练模块
        
        Args:
            config: 完整配置字典
        """
        self.config = config
        training_config = ConfigLoader.get_training_config(config)
        strategy_name = training_config.get("strategy", "diffusion")
        
        # 获取训练策略插件
        strategy_class = self.registry.get_strategy(strategy_name)
        if strategy_class is None:
            raise ValueError(f"未找到训练策略插件: {strategy_name}")
        
        self.strategy_instance = strategy_class()
        
        # 设备选择：优先使用配置中的设备，否则自动检测
        strategy_config = training_config.get("config", {})
        device_name = strategy_config.get("device", None)
        
        print(f"[TRAINING] 初始化设备，配置中的device设置: {device_name}")
        print(f"[TRAINING] CUDA可用性检查: {torch.cuda.is_available()}")
        
        if device_name:
            # 如果配置中指定了设备
            if device_name.startswith("cuda"):
                if torch.cuda.is_available():
                    if ":" in device_name:
                        # 指定了GPU索引，如 "cuda:0"
                        self.device = torch.device(device_name)
                    else:
                        # 使用默认GPU
                        self.device = torch.device("cuda")
                    print(f"[TRAINING] ✓ 使用配置指定的设备: {self.device}")
                    print(f"[TRAINING]   GPU名称: {torch.cuda.get_device_name(self.device.index or 0)}")
                    print(f"[TRAINING]   CUDA版本: {torch.version.cuda}")
                else:
                    print(f"[TRAINING] ⚠️  警告: 配置中指定了 {device_name}，但CUDA不可用，回退到CPU")
                    self.device = torch.device("cpu")
            else:
                self.device = torch.device(device_name)
                print(f"[TRAINING] ✓ 使用配置指定的设备: {self.device}")
        else:
            # 自动检测
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                print(f"[TRAINING] ✓ 自动检测到CUDA，使用GPU: {torch.cuda.get_device_name(0)}")
                print(f"[TRAINING]   CUDA版本: {torch.version.cuda}")
                print(f"[TRAINING]   可用GPU数量: {torch.cuda.device_count()}")
            else:
                self.device = torch.device("cpu")
                print(f"[TRAINING] ⚠️  未检测到CUDA，使用CPU")
    
    def setup_training(self, model: nn.Module, train_loader: DataLoader, 
                      config: Dict[str, Any] = None):
        """
        设置训练环境
        
        Args:
            model: 模型实例
            train_loader: 训练数据加载器
            config: 训练配置（如果为None则使用self.config）
        """
        if config is None:
            config = self.config
        else:
            self.config = config
        
        training_config = ConfigLoader.get_training_config(config)
        strategy_config = training_config.get("config", {})
        
        self.local_model = model
        self.local_model.to(self.device)
        self.train_loader = train_loader
        self.data_size = len(train_loader.dataset)
        
        # 创建优化器
        if self.strategy_instance is None:
            strategy_name = training_config.get("strategy", "diffusion")
            strategy_class = self.registry.get_strategy(strategy_name)
            if strategy_class is None:
                raise ValueError(f"未找到训练策略插件: {strategy_name}")
            self.strategy_instance = strategy_class()
        
        self.optimizer = self.strategy_instance.create_optimizer(model, strategy_config)
        
        # 创建调度器
        scheduler = self.strategy_instance.create_scheduler(self.optimizer, strategy_config)
        self.scheduler = scheduler
        
        # 打印内存使用信息（用于调试）
        if self.device.type == "cuda":
            import torch
            torch.cuda.empty_cache()  # 清理GPU缓存
            allocated = torch.cuda.memory_allocated(self.device.index or 0) / 1024**3
            reserved = torch.cuda.memory_reserved(self.device.index or 0) / 1024**3
            print(f"[CLIENT]   - GPU内存: {allocated:.2f} GB 已分配, {reserved:.2f} GB 已保留")
        
        # 如果设备还未初始化，在这里初始化（优先从配置读取）
        if self.device is None:
            device_name = strategy_config.get("device", None)
            if device_name:
                # 如果配置中指定了设备
                if device_name.startswith("cuda"):
                    if torch.cuda.is_available():
                        if ":" in device_name:
                            # 指定了GPU索引，如 "cuda:0"
                            self.device = torch.device(device_name)
                        else:
                            # 使用默认GPU
                            self.device = torch.device("cuda")
                        print(f"[TRAINING] 使用配置指定的设备: {self.device}")
                    else:
                        print(f"[TRAINING] 警告: 配置中指定了 {device_name}，但CUDA不可用，回退到CPU")
                        self.device = torch.device("cpu")
                else:
                    self.device = torch.device(device_name)
                    print(f"[TRAINING] 使用配置指定的设备: {self.device}")
            else:
                # 自动检测
                if torch.cuda.is_available():
                    self.device = torch.device("cuda")
                    print(f"[TRAINING] 检测到CUDA，使用GPU: {torch.cuda.get_device_name(0)}")
                    print(f"[TRAINING] CUDA版本: {torch.version.cuda}")
                    print(f"[TRAINING] 可用GPU数量: {torch.cuda.device_count()}")
                else:
                    self.device = torch.device("cpu")
                    print(f"[TRAINING] 未检测到CUDA，使用CPU")
        
        print(f"[CLIENT] 训练环境设置完成:")
        print(f"[CLIENT]   - 模型: {type(model).__name__}")
        print(f"[CLIENT]   - 设备: {self.device}")
        if self.device.type == "cuda":
            print(f"[CLIENT]     GPU: {torch.cuda.get_device_name(self.device.index or 0)}")
            print(f"[CLIENT]     CUDA版本: {torch.version.cuda}")
        print(f"[CLIENT]   - 数据量: {self.data_size}")
        print(f"[CLIENT]   - 优化器: {type(self.optimizer).__name__}")
        if self.scheduler:
            print(f"[CLIENT]   - 调度器: {type(self.scheduler).__name__}")
    
    def train_epoch(self, epoch_num: int = 0, total_epochs: int = 1) -> float:
        """
        训练一个epoch
        
        Args:
            epoch_num: 当前epoch编号（从1开始）
            total_epochs: 总epoch数
        
        Returns:
            平均损失
        """
        if self.local_model is None or self.train_loader is None:
            raise RuntimeError("训练环境未设置，请先调用 setup_training()")
        
        if self.strategy_instance is None:
            raise RuntimeError("训练策略未初始化")
        
        self.local_model.train()
        total_loss = 0.0
        batch_count = 0
        
        training_config = ConfigLoader.get_training_config(self.config)
        strategy_config = training_config.get("config", {})
        
        # 创建进度条
        num_batches = len(self.train_loader)
        print(f"[TRAINING] 开始训练，总batch数: {num_batches}")
        pbar = tqdm(
            enumerate(self.train_loader),
            total=num_batches,
            desc=f"Epoch {epoch_num}/{total_epochs}",
            unit="batch",
            ncols=100,
            leave=True,
            mininterval=0.1,  # 最小更新间隔0.1秒，确保进度条及时更新
            maxinterval=1.0   # 最大更新间隔1秒
        )
        
        for batch_idx, batch in pbar:
            try:
                # 使用训练策略执行训练步骤（自动执行反向传播和参数更新）
                metrics = self.strategy_instance.train_step(
                    self.local_model, batch, self.device, strategy_config, self.optimizer
                )
                
                # 获取loss值（策略已执行反向传播）
                loss_value = metrics.get("loss_value", metrics.get("loss"))
                if isinstance(loss_value, torch.Tensor):
                    loss_value = loss_value.item()
                
                total_loss += loss_value
                batch_count += 1
                
                # 更新进度条显示（每个batch都更新）
                current_avg_loss = total_loss / batch_count
                postfix = {
                    'loss': f'{current_avg_loss:.6f}',
                    'batch': f'{batch_idx+1}/{num_batches}'
                }
                # 使用refresh=True确保进度条及时更新
                pbar.set_postfix(postfix, refresh=True)
                
                # 定期清理GPU缓存（每10个batch）以减少内存占用
                if self.device.type == "cuda" and batch_idx % 10 == 0:
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"[TRAINING] 训练步骤出错 (batch {batch_idx}): {e}")
                import traceback
                traceback.print_exc()
                raise
        
        pbar.close()
        avg_loss = total_loss / batch_count if batch_count > 0 else 0.0
        
        # 更新学习率
        if self.scheduler is not None:
            if isinstance(self.scheduler, type) and hasattr(self.scheduler, 'step'):
                # 如果调度器需要loss值
                if hasattr(self.scheduler, '__call__'):
                    self.scheduler.step(avg_loss)
                else:
                    self.scheduler.step()
        
        return avg_loss
    
    def train_for_rounds(self, epochs_per_round: int = None) -> float:
        """
        训练多个epoch（一个训练轮次）
        
        Args:
            epochs_per_round: 每个训练轮次的epoch数
            
        Returns:
            平均损失
        """
        if epochs_per_round is None:
            training_config = ConfigLoader.get_training_config(self.config)
            epochs_per_round = training_config.get("config", {}).get("epochs_per_round", 3)
        
        # 保存epochs_per_round以便后续使用
        self.epochs_per_round = epochs_per_round
        
        self.current_round += 1
        print(f"\n[CLIENT] 开始训练轮次 {self.current_round}，共 {epochs_per_round} 个epoch")
        print(f"[CLIENT] 数据量: {self.data_size} 个样本")
        
        total_loss = 0.0
        epoch_losses = []
        
        for epoch in range(epochs_per_round):
            avg_loss = self.train_epoch(epoch_num=epoch+1, total_epochs=epochs_per_round)
            total_loss += avg_loss
            epoch_losses.append(avg_loss)
            print(f"[CLIENT] ✓ Epoch {epoch+1}/{epochs_per_round} 完成, 平均损失: {avg_loss:.6f}")
        
        final_avg_loss = total_loss / epochs_per_round
        print(f"\n[CLIENT] 训练轮次 {self.current_round} 完成!")
        print(f"[CLIENT] 平均损失: {final_avg_loss:.6f}")
        if len(epoch_losses) > 1:
            loss_trend = "↓" if epoch_losses[-1] < epoch_losses[0] else "↑"
            print(f"[CLIENT] 损失趋势: {epoch_losses[0]:.6f} → {epoch_losses[-1]:.6f} {loss_trend}")
        
        return final_avg_loss
    
    def get_trained_model(self) -> Optional[nn.Module]:
        """获取训练好的模型"""
        return self.local_model
    
    def get_data_size(self) -> int:
        """获取训练数据量"""
        return self.data_size
