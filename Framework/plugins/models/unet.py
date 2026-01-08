"""
UNet扩散模型插件
从train.py中提取的UNet模型实现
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


class SinusoidalPositionEmbeddings(nn.Module):
    """正弦位置编码"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Block(nn.Module):
    """UNet Block"""
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        self.residual = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t):
        h = self.relu(self.bn1(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        h = h + time_emb[:, :, None, None]
        h = self.bn2(self.conv2(h))
        return self.relu(h + self.residual(x))


class UNet(nn.Module):
    """UNet扩散模型"""
    def __init__(self, in_ch=3, out_ch=3, time_emb_dim=128, base_dim=128):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.time_embed = SinusoidalPositionEmbeddings(self.time_emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_emb_dim, self.time_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(self.time_emb_dim * 2, self.time_emb_dim)
        )

        # 下采样
        self.down1 = Block(in_ch, base_dim, self.time_emb_dim)
        self.down2 = Block(base_dim, base_dim * 2, self.time_emb_dim)
        self.down3 = Block(base_dim * 2, base_dim * 4, self.time_emb_dim)
        self.down4 = Block(base_dim * 4, base_dim * 8, self.time_emb_dim)
        self.pool = nn.MaxPool2d(2)

        # 中间层
        self.bottleneck = Block(base_dim * 8, base_dim * 16, self.time_emb_dim)

        # 上采样
        self.upconv4 = nn.ConvTranspose2d(base_dim * 16, base_dim * 8, 2, stride=2)
        self.up4 = Block(base_dim * 16, base_dim * 8, self.time_emb_dim)
        self.upconv3 = nn.ConvTranspose2d(base_dim * 8, base_dim * 4, 2, stride=2)
        self.up3 = Block(base_dim * 8, base_dim * 4, self.time_emb_dim)
        self.upconv2 = nn.ConvTranspose2d(base_dim * 4, base_dim * 2, 2, stride=2)
        self.up2 = Block(base_dim * 4, base_dim * 2, self.time_emb_dim)
        self.upconv1 = nn.ConvTranspose2d(base_dim * 2, base_dim, 2, stride=2)
        self.up1 = Block(base_dim * 2, base_dim, self.time_emb_dim)

        # 输出层
        self.conv_out = nn.Conv2d(base_dim, out_ch, 1)

    def forward(self, x, t):
        t_emb = self.time_embed(t)
        t_emb = self.time_mlp(t_emb)

        x1 = self.down1(x, t_emb)
        x2 = self.pool(x1)
        x2 = self.down2(x2, t_emb)
        x3 = self.pool(x2)
        x3 = self.down3(x3, t_emb)
        x4 = self.pool(x3)
        x4 = self.down4(x4, t_emb)
        x5 = self.pool(x4)

        x5 = self.bottleneck(x5, t_emb)

        x = self.upconv4(x5)
        x = torch.cat([x, x4], dim=1)
        x = self.up4(x, t_emb)

        x = self.upconv3(x)
        x = torch.cat([x, x3], dim=1)
        x = self.up3(x, t_emb)

        x = self.upconv2(x)
        x = torch.cat([x, x2], dim=1)
        x = self.up2(x, t_emb)

        x = self.upconv1(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up1(x, t_emb)

        return self.conv_out(x)


@register_model("unet")
class UNetModelPlugin(IModel):
    """UNet模型插件"""
    
    def create_model(self, config: Dict[str, Any]) -> nn.Module:
        """创建UNet模型实例"""
        in_ch = config.get("in_ch", 3)
        out_ch = config.get("out_ch", 3)
        time_emb_dim = config.get("time_emb_dim", 128)
        base_dim = config.get("base_dim", 128)
        
        return UNet(in_ch=in_ch, out_ch=out_ch, time_emb_dim=time_emb_dim, base_dim=base_dim)
    
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        return {
            "type": "unet",
            "in_ch": 3,
            "out_ch": 3,
            "time_emb_dim": 128,
            "base_dim": 128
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
        
        model.load_state_dict(processed_dict)
        return model
