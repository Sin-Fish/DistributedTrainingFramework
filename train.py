import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import os
from torchvision import datasets, transforms
from torchvision.utils import save_image
import numpy as np
import time
from pytorch_fid import fid_score  


# 超参数配置
image_size = 32
channels = 3
batch_size = 256  
timesteps = 1000
epochs = 220
base_dim = 128
lr = 2e-4
use_Data = "CIFAR10"
use_Data = "MNIST"
img_path = f"./Img/{use_Data}/"
model_path = f"./Model/{use_Data}/"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Beta Schedule (线性)
def linear_beta_schedule(timesteps, start=1e-4, end=0.02):
    return torch.linspace(start, end, timesteps)


# 预计算参数
betas = linear_beta_schedule(timesteps).to(device)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)


#  Block
class Block(nn.Module):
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


# 正弦位置编码
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = torch.log(torch.tensor(10000)) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


#  UNet
class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, time_emb_dim=128,base_dim = 128):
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

class AdaptiveScheduler:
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
            print(f"降低学习率至 {self.optimizer.param_groups[0]['lr']:.2e}")
# 前向扩散过程
def forward_diffusion_sample(x_0, t, device):
    noise = torch.randn_like(x_0)
    sqrt_alphas_cumprod_t = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise, noise





# DDIM采样函数
@torch.no_grad()
def sample_ddim(num_images=16, num_steps=100, eta=0.0):
    model.eval()
    img_size = (num_images, channels, image_size, image_size)
    imgs = torch.randn(img_size, device=device)
    
    # 创建时间步序列
    times = torch.linspace(-1, timesteps-1, num_steps+1).long()
    times = list(reversed(times.int().tolist()))
    time_pairs = list(zip(times[:-1], times[1:]))
    
    for t_now, t_next in time_pairs:
        alpha_cumprod_t = alphas_cumprod[t_now]
        alpha_cumprod_next = alphas_cumprod[t_next] if t_next >=0 else torch.ones(1).to(device)
        
        # 计算时间条件
        t = torch.full((num_images,), t_now, device=device, dtype=torch.long)
        pred_noise = model(imgs, t)
        
        # 预测原始图像
        pred_x0 = (imgs - torch.sqrt(1 - alpha_cumprod_t) * pred_noise) / torch.sqrt(alpha_cumprod_t)
        
        # 计算方向项
        sigma = eta * torch.sqrt((1 - alpha_cumprod_next)/(1 - alpha_cumprod_t)) * torch.sqrt(1 - alpha_cumprod_t/alpha_cumprod_next)
        dir_xt = torch.sqrt(1 - alpha_cumprod_next - sigma**2) * pred_noise
        
        # 更新图像
        x_next = torch.sqrt(alpha_cumprod_next) * pred_x0 + dir_xt
        if eta > 0:
            x_next += sigma * torch.randn_like(imgs)
            
        imgs = x_next

    imgs = (imgs * 0.5 + 0.5).clamp(0, 1)
    return imgs

# 修正后的FID计算函数
def compute_fid():
    model.eval()
    
    # 生成图像
    generated = sample_ddim(num_images=1000, num_steps=100, eta=0.0)
    generated = (generated * 0.5 + 0.5).clamp(0, 1)
    
    # 加载测试集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 收集真实图像
    real_images = []
    for images, _ in test_loader:
        images = (images.to(device) * 0.5 + 0.5).clamp(0, 1)  # 反归一化
        real_images.append(images.cpu())
        if len(real_images) * batch_size >= 5000:
            break
    real_images = torch.cat(real_images, dim=0)[:5000]
    
    # 计算FID
    fid = fid_score.calculate_fid_given_images(real_images, generated.cpu(), 
                                             batch_size=256, device=device, dims=2048)
    return fid





# 训练循环
def train_epoch():
    model.train()
    total_loss = 0
    for batch_idx, (images, _) in enumerate(dataloader):
        images = images.to(device)
        t = torch.randint(0, timesteps, (images.shape[0],), device=device, dtype=torch.long)
        x_t, noise = forward_diffusion_sample(images, t, device)

        predicted_noise = model(x_t, t)
        loss = loss_fn(predicted_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(dataloader)



def CIFAR10_Loader():
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        #transforms.RandomAffine(degrees=30, translate=(0.2, 0.2), scale=(0.8, 1.2)),
        #transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader 

def MNIST_Loader():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((image_size, image_size)),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader 
    pass
# 将自定义数据集类移动到全局作用域
class AnimeDataset(datasets.VisionDataset):
    def __init__(self, root, transform=None):
        super().__init__(root, transform=transform)
        self.files = [os.path.join(root, f) for f in os.listdir(root) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
    def __getitem__(self, index):
        img_path = self.files[index]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, 0 
    
    def __len__(self):
        return len(self.files)

def Anime_Loader():
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    dataset = AnimeDataset(root="./data/Anime", transform=transform)
    dataloader = DataLoader(dataset, 
                          batch_size=batch_size,
                          shuffle=True,
                          num_workers=4,       
                          pin_memory=True,
                          persistent_workers=True)  
    return dataloader


    # 混合损失函数
def loss_fn(pred, target):
    mse_loss = F.mse_loss(pred, target)
   
    percep_loss = F.l1_loss(pred, target) * 0.1
    return mse_loss + percep_loss
   
if __name__ == '__main__':
    timeCheck = time.time()
    total_time = 0

    
    if use_Data == "CIFAR10":
        dataloader = CIFAR10_Loader()
    elif use_Data == "MNIST":
        dataloader = MNIST_Loader()
        channels = 1
    elif use_Data == "ANIME":
        dataloader = Anime_Loader()
        image_size = 64
        lr = 1e-3
        batch_size = 128
        epochs = 300
        #base_dim = 256
        
    else:
        print("Error: No such dataset")
        exit()

    model = UNet(in_ch=channels, out_ch=channels, time_emb_dim=128,base_dim=base_dim)
    model.to(device)
    print("Data and model loaded successfully!")

    # 优化器与调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = AdaptiveScheduler(optimizer, factor=0.5, patience=3, cooldown=3)

    best_loss = float('inf')
    best_fid = float('inf')
    no_improve = 0
    patience = 20

    print("Training started!")
    for epoch in range(epochs):
        avg_loss = train_epoch()
        timediff = time.time() - timeCheck
        total_time += timediff
        time_flag = True if timediff / 3600 > 1 else False
        
        #fid = compute_fid() if (epoch + 1) % 10 == 0 or epoch == 0 else best_fid

        print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f} | Time: {timediff / 3600 if time_flag else timediff / 60:.2f}{'h' if time_flag else'min'}|LR: {optimizer.param_groups[0]['lr']:.6f} ")

        if (epoch + 1) % 5 == 0 or epoch == 0:
            samples = sample_ddim()
            save_image(samples, f"{img_path}sample_epoch{epoch + 1}.png", nrow=4)
            print(f"Saved sample at epoch {epoch + 1}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            no_improve = 0
            torch.save(model.state_dict(), f"{model_path}best_model.pth")
        else:
            no_improve += 1

        if no_improve >= patience:
            print("Early stopping.")
            break

        scheduler.step(avg_loss)

    final_samples = sample_ddim(64, 100, 0.0)
    save_image(final_samples, f"final_{use_Data}_samples.png", nrow=8)
    print(f"Training complete! Used time: {total_time / 3600:.2f} hours")