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
from typing import Dict, Any, Callable, Optional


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
    
    def train_step(self, model: nn.Module, batch: Any, device: torch.device, 
                   config: Dict[str, Any], optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, float]:
        """执行一个训练步骤（包括前向传播、反向传播和参数更新）"""
        # 获取训练配置
        timesteps = config.get("timesteps", 1000)
        if isinstance(timesteps, str):
            timesteps = int(timesteps)
        elif not isinstance(timesteps, int):
            timesteps = int(timesteps)
        
        loss_type = config.get("loss_type", "mse_l1")
        l1_weight = config.get("l1_weight", 0.1)
        if isinstance(l1_weight, str):
            l1_weight = float(l1_weight)
        elif not isinstance(l1_weight, (int, float)):
            l1_weight = float(l1_weight)
        
        # 将批次数据移到设备上
        x = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
        
        # 生成随机时间步
        t = torch.randint(0, timesteps, (x.shape[0],), device=device)
        
        # 添加噪声
        noise = torch.randn_like(x)
        x_t = self._forward_diffusion(x, t, timesteps, noise)
        
        # 预测噪声
        predicted_noise = model(x_t, t)
        
        # 计算损失
        if loss_type == "mse":
            loss = F.mse_loss(predicted_noise, noise)
        elif loss_type == "l1":
            loss = F.l1_loss(predicted_noise, noise)
        elif loss_type == "mse_l1":
            mse_loss = F.mse_loss(predicted_noise, noise)
            l1_loss = F.l1_loss(predicted_noise, noise)
            loss = (1 - l1_weight) * mse_loss + l1_weight * l1_loss
        else:
            loss = F.mse_loss(predicted_noise, noise)
        
        # 执行反向传播和参数更新
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # 计算其他指标（在反向传播之后，避免重复计算）
        # 注意：只在需要时调用.item()，减少GPU同步次数
        loss_value = loss.item()  # 只同步一次
        
        # 如果需要详细指标，计算它们（但会增加GPU同步）
        # 为了性能，可以只返回loss，其他指标可选
        metrics = {
            "loss": loss_value,
            "loss_value": loss_value  # 兼容性
        }
        
        # 可选：计算详细指标（会增加GPU同步，可能影响性能）
        # 只在需要时启用
        if config.get("detailed_metrics", False):
            with torch.no_grad():
                metrics["mse_loss"] = F.mse_loss(predicted_noise.detach(), noise).item()
                metrics["l1_loss"] = F.l1_loss(predicted_noise.detach(), noise).item()
        
        return metrics
    
    def _forward_diffusion(self, x_0, t, timesteps, noise=None):
        """前向扩散过程"""
        if noise is None:
            noise = torch.randn_like(x_0)
        
        # 确保 timesteps 是标量
        if isinstance(timesteps, torch.Tensor):
            timesteps = timesteps.item() if timesteps.numel() == 1 else int(timesteps.max().item())
        timesteps = float(timesteps)
        
        # 将 t 转换为浮点数并归一化到 [0, 1]
        t_float = t.float() / timesteps
        
        # 计算 alpha_t 和 1 - alpha_t（简化的线性调度）
        # 这里使用简化的扩散过程
        sqrt_alpha_t = torch.sqrt(1 - t_float)
        sqrt_one_minus_alpha_t = torch.sqrt(t_float)
        
        # 调整形状以便正确广播
        # x_0 的形状通常是 (batch_size, channels, height, width)
        # 需要将 sqrt_alpha_t 调整为 (batch_size, 1, 1, 1, ...) 以便广播
        while len(sqrt_alpha_t.shape) < len(x_0.shape):
            sqrt_alpha_t = sqrt_alpha_t.unsqueeze(-1)
            sqrt_one_minus_alpha_t = sqrt_one_minus_alpha_t.unsqueeze(-1)
        
        return sqrt_alpha_t * x_0 + sqrt_one_minus_alpha_t * noise
    
    def create_optimizer(self, model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
        """创建优化器"""
        optimizer_type = config.get("optimizer", "AdamW")
        learning_rate = config.get("learning_rate", 2e-4)
        weight_decay = config.get("weight_decay", 1e-4)
        
        # 确保 learning_rate 和 weight_decay 是数值类型
        # 处理 YAML 可能将科学计数法解析为字符串的情况
        if isinstance(learning_rate, str):
            try:
                learning_rate = float(learning_rate)
            except ValueError:
                # 如果无法转换，使用默认值
                learning_rate = 2e-4
                print(f"[WARNING] 无法解析 learning_rate，使用默认值: {learning_rate}")
        elif not isinstance(learning_rate, (int, float)):
            try:
                learning_rate = float(learning_rate)
            except (ValueError, TypeError):
                learning_rate = 2e-4
                print(f"[WARNING] learning_rate 类型错误，使用默认值: {learning_rate}")
        
        if isinstance(weight_decay, str):
            try:
                weight_decay = float(weight_decay)
            except ValueError:
                weight_decay = 1e-4
                print(f"[WARNING] 无法解析 weight_decay，使用默认值: {weight_decay}")
        elif not isinstance(weight_decay, (int, float)):
            try:
                weight_decay = float(weight_decay)
            except (ValueError, TypeError):
                weight_decay = 1e-4
                print(f"[WARNING] weight_decay 类型错误，使用默认值: {weight_decay}")
        
        if optimizer_type == "AdamW":
            return torch.optim.AdamW(
                model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay
            )
        elif optimizer_type == "Adam":
            return torch.optim.Adam(
                model.parameters(), 
                lr=learning_rate
            )
        elif optimizer_type == "SGD":
            return torch.optim.SGD(
                model.parameters(), 
                lr=learning_rate,
                momentum=0.9
            )
        else:
            return torch.optim.AdamW(
                model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay
            )
    
    def create_loss_fn(self, config: Dict[str, Any]):
        """创建损失函数"""
        loss_type = config.get("loss_type", "mse")
        
        if loss_type == "mse":
            return F.mse_loss
        elif loss_type == "l1":
            return F.l1_loss
        elif loss_type == "mse_l1":
            def mse_l1_loss(pred, target):
                mse = F.mse_loss(pred, target)
                l1 = F.l1_loss(pred, target)
                l1_weight = config.get("l1_weight", 0.1)
                return (1 - l1_weight) * mse + l1_weight * l1
            return mse_l1_loss
        else:
            return F.mse_loss
    
    def create_scheduler(self, optimizer: torch.optim.Optimizer, config: Dict[str, Any]):
        """创建学习率调度器"""
        scheduler_type = config.get("scheduler", "adaptive")
        
        if scheduler_type == "cosine":
            from torch.optim.lr_scheduler import CosineAnnealingLR
            t_max = config.get("t_max", 50)
            return CosineAnnealingLR(optimizer, T_max=t_max)
        elif scheduler_type == "step":
            from torch.optim.lr_scheduler import StepLR
            step_size = config.get("step_size", 10)
            gamma = config.get("gamma", 0.5)
            return StepLR(optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_type == "adaptive":
            from torch.optim.lr_scheduler import ReduceLROnPlateau
            patience = config.get("scheduler_patience", 3)
            factor = config.get("scheduler_factor", 0.5)
            cooldown = config.get("scheduler_cooldown", 3)
            return ReduceLROnPlateau(optimizer, mode='min', 
                                   patience=patience, factor=factor, 
                                   cooldown=cooldown)
        else:
            return None  # 不使用调度器
