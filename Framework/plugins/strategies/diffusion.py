"""
扩散模型训练策略插件
包含前向扩散、训练步骤、损失函数等
"""
import sys
import os
from pathlib import Path

# 设置导入路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

# 导入接口和注册器
try:
    from Framework.common.interfaces import ITrainingStrategy
    from Framework.common.registry import register_strategy
except ImportError:
    from common.interfaces import ITrainingStrategy
    from common.registry import register_strategy

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Callable


def linear_beta_schedule(timesteps: int, start: float = 1e-4, end: float = 0.02, device: torch.device = None):
    """线性beta调度"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.linspace(start, end, timesteps).to(device)


def forward_diffusion_sample(x_0: torch.Tensor, t: torch.Tensor, 
                             sqrt_alphas_cumprod: torch.Tensor, 
                             sqrt_one_minus_alphas_cumprod: torch.Tensor):
    """前向扩散过程"""
    noise = torch.randn_like(x_0)
    sqrt_alphas_cumprod_t = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise, noise


class AdaptiveScheduler:
    """自适应学习率调度器"""
    def __init__(self, optimizer, factor=0.5, patience=3, cooldown=3):
        self.optimizer = optimizer
        self.factor = factor
        self.patience = patience
        self.cooldown = cooldown
        self.best_loss = float('inf')
        self.no_improve = 0
        self.lr_reduce_count = 0
        
    def step(self, current_loss):
        if current_loss < self.best_loss * 0.999:  # 允许微小波动
            self.best_loss = current_loss
            self.no_improve = 0
        else:
            self.no_improve += 1
            
        if self.no_improve >= self.patience:
            self.reduce_lr()
            self.no_improve = 0
            self.lr_reduce_count += 1
            
        return self.lr_reduce_count >= self.cooldown
            
    def reduce_lr(self):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] *= self.factor
        print(f"[TRAINING] 降低学习率至 {self.optimizer.param_groups[0]['lr']:.2e}")


@register_strategy("diffusion")
class DiffusionTrainingStrategy(ITrainingStrategy):
    """扩散模型训练策略"""
    
    def __init__(self):
        self.timesteps = 1000
        self.betas = None
        self.alphas = None
        self.alphas_cumprod = None
        self.sqrt_alphas_cumprod = None
        self.sqrt_one_minus_alphas_cumprod = None
        self.device = None
        self.loss_fn = None
    
    def _init_diffusion_params(self, timesteps: int, device: torch.device):
        """初始化扩散参数"""
        self.timesteps = timesteps
        self.device = device
        self.betas = linear_beta_schedule(timesteps, device=device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
    
    def train_step(self, model: nn.Module, batch: Any, device: torch.device, 
                   config: Dict[str, Any], optimizer: torch.optim.Optimizer = None) -> Dict[str, Any]:
        """
        执行一个训练步骤
        
        Args:
            model: 模型实例
            batch: 批次数据 (images, labels)
            device: 训练设备
            config: 训练配置
            optimizer: 优化器（如果提供，将执行反向传播和参数更新）
            
        Returns:
            包含 loss tensor 和 metrics 的字典
        """
        # 初始化扩散参数（如果还未初始化）
        timesteps = config.get("timesteps", 1000)
        if self.sqrt_alphas_cumprod is None or self.device != device:
            self._init_diffusion_params(timesteps, device)
        
        images, _ = batch  # 扩散模型不需要标签
        images = images.to(device)
        
        # 随机采样时间步
        t = torch.randint(0, timesteps, (images.shape[0],), device=device, dtype=torch.long)
        
        # 前向扩散
        x_t, noise = forward_diffusion_sample(
            images, t,
            self.sqrt_alphas_cumprod,
            self.sqrt_one_minus_alphas_cumprod
        )
        
        # 预测噪声
        predicted_noise = model(x_t, t)
        
        # 计算损失
        if self.loss_fn is None:
            self.loss_fn = self.create_loss_fn(config)
        
        loss = self.loss_fn(predicted_noise, noise)
        
        # 如果提供了优化器，执行反向传播和参数更新
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        return {
            "loss": loss,  # 返回loss tensor
            "loss_value": loss.item(),  # 也返回loss值用于日志
            "predicted_noise_norm": predicted_noise.norm().item(),
            "target_noise_norm": noise.norm().item()
        }
    
    def create_optimizer(self, model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
        """创建优化器"""
        lr = config.get("learning_rate", 2e-4)
        optimizer_type = config.get("optimizer", "AdamW").lower()
        
        if optimizer_type == "adamw":
            return torch.optim.AdamW(model.parameters(), lr=lr)
        elif optimizer_type == "adam":
            return torch.optim.Adam(model.parameters(), lr=lr)
        elif optimizer_type == "sgd":
            momentum = config.get("momentum", 0.9)
            return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
        else:
            raise ValueError(f"不支持的优化器类型: {optimizer_type}")
    
    def create_loss_fn(self, config: Dict[str, Any]) -> Callable:
        """创建损失函数"""
        loss_type = config.get("loss_type", "mse_l1").lower()
        
        if loss_type == "mse":
            return lambda pred, target: F.mse_loss(pred, target)
        elif loss_type == "mse_l1":
            # 混合损失：MSE + L1
            l1_weight = config.get("l1_weight", 0.1)
            def loss_fn(pred, target):
                mse_loss = F.mse_loss(pred, target)
                l1_loss = F.l1_loss(pred, target) * l1_weight
                return mse_loss + l1_loss
            return loss_fn
        elif loss_type == "l1":
            return lambda pred, target: F.l1_loss(pred, target)
        else:
            raise ValueError(f"不支持的损失函数类型: {loss_type}")
    
    def create_scheduler(self, optimizer: torch.optim.Optimizer, config: Dict[str, Any]):
        """创建学习率调度器"""
        scheduler_type = config.get("scheduler", "adaptive").lower()
        
        if scheduler_type == "adaptive":
            factor = config.get("scheduler_factor", 0.5)
            patience = config.get("scheduler_patience", 3)
            cooldown = config.get("scheduler_cooldown", 3)
            return AdaptiveScheduler(optimizer, factor=factor, patience=patience, cooldown=cooldown)
        elif scheduler_type == "cosine":
            T_max = config.get("T_max", 100)
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
        elif scheduler_type == "step":
            step_size = config.get("step_size", 30)
            gamma = config.get("gamma", 0.1)
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_type == "none" or scheduler_type is None:
            return None
        else:
            raise ValueError(f"不支持的调度器类型: {scheduler_type}")
