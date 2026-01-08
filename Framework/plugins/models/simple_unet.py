"""
简化版UNet扩散模型插件
轻量级版本，适合快速训练和测试
"""
# 导入接口和注册器
try:
    from Framework.common.interfaces import IModel
    from Framework.common.registry import register_model
except ImportError:
    from common.interfaces import IModel
    from common.registry import register_model

import torch
import torch.nn as nn
from typing import Dict, Any


class SimpleTimeEmbedding(nn.Module):
    """简化的时间嵌入"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.embed = nn.Embedding(1000, dim)  # 假设最大时间步为1000
    
    def forward(self, time):
        # 将时间步转换为整数索引
        time_int = time.long().clamp(0, 999)
        return self.embed(time_int)


class SimpleBlock(nn.Module):
    """简化的UNet Block（去掉BatchNorm，简化结构）"""
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.relu = nn.ReLU()
        self.residual = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t):
        h = self.relu(self.conv1(x))
        time_emb = self.relu(self.time_mlp(t))
        h = h + time_emb[:, :, None, None]
        h = self.conv2(h)
        return self.relu(h + self.residual(x))


class SimpleUNet(nn.Module):
    """简化版UNet扩散模型（减少层数和通道数）"""
    def __init__(self, in_ch=1, out_ch=1, time_emb_dim=64, base_dim=32):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.time_embed = SimpleTimeEmbedding(self.time_emb_dim)
        # 简化的时间MLP
        self.time_mlp = nn.Linear(self.time_emb_dim, self.time_emb_dim)

        # 减少下采样层数：只有2层下采样
        self.down1 = SimpleBlock(in_ch, base_dim, self.time_emb_dim)
        self.down2 = SimpleBlock(base_dim, base_dim * 2, self.time_emb_dim)
        self.pool = nn.MaxPool2d(2)

        # 简化的中间层
        self.bottleneck = SimpleBlock(base_dim * 2, base_dim * 4, self.time_emb_dim)

        # 上采样（对应下采样层数）
        self.upconv2 = nn.ConvTranspose2d(base_dim * 4, base_dim * 2, 2, stride=2)
        self.up2 = SimpleBlock(base_dim * 4, base_dim * 2, self.time_emb_dim)
        self.upconv1 = nn.ConvTranspose2d(base_dim * 2, base_dim, 2, stride=2)
        self.up1 = SimpleBlock(base_dim * 2, base_dim, self.time_emb_dim)

        # 输出层
        self.conv_out = nn.Conv2d(base_dim, out_ch, 1)

    def forward(self, x, t):
        t_emb = self.time_embed(t)
        t_emb = self.time_mlp(t_emb)

        # 下采样
        x1 = self.down1(x, t_emb)
        x2 = self.pool(x1)
        x2 = self.down2(x2, t_emb)
        x3 = self.pool(x2)

        # 中间层
        x3 = self.bottleneck(x3, t_emb)

        # 上采样
        x = self.upconv2(x3)
        x = torch.cat([x, x2], dim=1)
        x = self.up2(x, t_emb)

        x = self.upconv1(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up1(x, t_emb)

        return self.conv_out(x)


@register_model("simple_unet")
class SimpleUNetModelPlugin(IModel):
    """简化版UNet模型插件"""
    
    def create_model(self, config: Dict[str, Any]) -> nn.Module:
        """创建SimpleUNet模型实例"""
        in_ch = config.get("in_ch", 1)
        out_ch = config.get("out_ch", 1)
        time_emb_dim = config.get("time_emb_dim", 64)  # 默认更小
        base_dim = config.get("base_dim", 32)  # 默认更小
        
        return SimpleUNet(
            in_ch=in_ch, 
            out_ch=out_ch, 
            time_emb_dim=time_emb_dim, 
            base_dim=base_dim
        )
    
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        return {
            "type": "simple_unet",
            "in_ch": 1,
            "out_ch": 1,
            "time_emb_dim": 64,
            "base_dim": 32
        }
    
    def load_from_state_dict(self, model: nn.Module, state_dict: Dict[str, Any]) -> nn.Module:
        """从状态字典加载模型"""
        import torch
        import numpy as np
        
        # 将状态字典中的列表/数组转换为tensor
        processed_dict = {}
        for k, v in state_dict.items():
            if isinstance(v, (list, tuple)):
                # 列表或元组，转换为tensor
                processed_dict[k] = torch.tensor(v)
            elif isinstance(v, np.ndarray):
                # numpy数组，转换为tensor
                processed_dict[k] = torch.from_numpy(v)
            elif isinstance(v, torch.Tensor):
                # 已经是tensor
                processed_dict[k] = v
            else:
                # 其他类型，尝试转换
                try:
                    processed_dict[k] = torch.tensor(v)
                except:
                    processed_dict[k] = v
        
        try:
            model.load_state_dict(processed_dict, strict=False)
        except Exception as e:
            print(f"[SIMPLE_UNET] 警告: 加载状态字典时出现不匹配: {e}")
            # 尝试部分加载
            model_dict = model.state_dict()
            pretrained_dict = {}
            for k, v in processed_dict.items():
                if k in model_dict:
                    # 确保 v 是 tensor
                    if not isinstance(v, torch.Tensor):
                        v = torch.tensor(v)
                    # 比较形状
                    if model_dict[k].shape == v.shape:
                        pretrained_dict[k] = v
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
        return model
