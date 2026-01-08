"""
分类训练策略插件
用于图像分类任务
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
from typing import Dict, Any, Optional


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


@register_strategy("classification")
class ClassificationTrainingStrategy(ITrainingStrategy):
    """分类训练策略"""
    
    def train_step(self, model: nn.Module, batch: Any, device: torch.device, 
                   config: Dict[str, Any], optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, float]:
        """执行一个训练步骤（包括前向传播、反向传播和参数更新）"""
        # 将批次数据移到设备上
        if isinstance(batch, (list, tuple)):
            x, y = batch[0].to(device), batch[1].to(device)
        else:
            raise ValueError("分类任务需要输入和标签")
        
        # 前向传播
        logits = model(x)
        
        # 计算损失
        loss_fn = self.create_loss_fn(config)
        if isinstance(loss_fn, nn.Module):
            loss = loss_fn(logits, y)
        else:
            loss = loss_fn(logits, y)
        
        # 执行反向传播和参数更新
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # 计算准确率
        with torch.no_grad():
            pred = logits.argmax(dim=1)
            correct = (pred == y).sum().item()
            total = y.size(0)
            accuracy = correct / total
        
        # 只调用一次.item()以减少GPU同步
        loss_value = loss.item()
        
        metrics = {
            "loss": loss_value,
            "loss_value": loss_value,
            "accuracy": accuracy
        }
        
        return metrics
    
    def create_optimizer(self, model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
        """创建优化器"""
        optimizer_type = config.get("optimizer", "Adam")
        learning_rate = config.get("learning_rate", 1e-3)
        weight_decay = config.get("weight_decay", 1e-4)
        
        # 确保 learning_rate 和 weight_decay 是数值类型
        if isinstance(learning_rate, str):
            try:
                learning_rate = float(learning_rate)
            except ValueError:
                learning_rate = 1e-3
        elif not isinstance(learning_rate, (int, float)):
            try:
                learning_rate = float(learning_rate)
            except (ValueError, TypeError):
                learning_rate = 1e-3
        
        if isinstance(weight_decay, str):
            try:
                weight_decay = float(weight_decay)
            except ValueError:
                weight_decay = 1e-4
        elif not isinstance(weight_decay, (int, float)):
            try:
                weight_decay = float(weight_decay)
            except (ValueError, TypeError):
                weight_decay = 1e-4
        
        if optimizer_type == "Adam":
            return torch.optim.Adam(
                model.parameters(), 
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_type == "AdamW":
            return torch.optim.AdamW(
                model.parameters(), 
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_type == "SGD":
            momentum = config.get("momentum", 0.9)
            return torch.optim.SGD(
                model.parameters(), 
                lr=learning_rate,
                momentum=momentum,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"不支持的优化器类型: {optimizer_type}")
    
    def create_loss_fn(self, config: Dict[str, Any]):
        """创建损失函数"""
        loss_type = config.get("loss_type", "cross_entropy")
        
        if loss_type == "cross_entropy":
            return nn.CrossEntropyLoss()
        elif loss_type == "nll_loss":
            return nn.NLLLoss()
        else:
            return nn.CrossEntropyLoss()
    
    def create_scheduler(self, optimizer, config: Dict[str, Any]):
        """创建学习率调度器"""
        scheduler_type = config.get("scheduler", "adaptive")
        
        if scheduler_type == "adaptive":
            factor = config.get("scheduler_factor", 0.5)
            patience = config.get("scheduler_patience", 3)
            cooldown = config.get("scheduler_cooldown", 3)
            return AdaptiveScheduler(optimizer, factor=factor, patience=patience, cooldown=cooldown)
        elif scheduler_type == "step":
            step_size = config.get("scheduler_step_size", 10)
            gamma = config.get("scheduler_gamma", 0.1)
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_type == "cosine":
            T_max = config.get("scheduler_T_max", 50)
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
        elif scheduler_type == "none" or scheduler_type is None:
            return None
        else:
            return AdaptiveScheduler(optimizer)
