# 快速开始指南

## ✅ 已修复的导入路径问题

所有导入路径问题已修复，框架现在可以从任意目录运行。

## 📦 安装依赖

### 必需依赖

```bash
# 安装基础依赖
pip install PyYAML torch torchvision Pillow numpy requests

# 或者从 requirements.txt 安装
pip install -r Framework/client/requirements.txt
pip install -r Framework/server/requirements.txt
```

### 可选依赖（用于特定功能）

```bash
# 如果需要使用 sentence-transformers（原联邦学习功能，分布式训练可能不需要）
pip install sentence-transformers
```

## 🚀 运行方式

### 方式1：使用启动脚本（推荐）

#### 启动服务器

```bash
cd DistributedTrainingFramework
python Framework/run_server.py --config Framework/config/config.yaml
```

或者指定端口和地址：
```bash
python Framework/run_server.py --host 0.0.0.0 --port 8000 --config Framework/config/config.yaml
```

#### 启动客户端

```bash
cd DistributedTrainingFramework
python Framework/run_client.py --server-url http://localhost:8000 --config Framework/config/config.yaml
```

### 方式2：直接运行（自动路径设置）

#### 启动服务器

```bash
cd DistributedTrainingFramework/Framework
python server/server.py --config config/config.yaml
```

#### 启动客户端

```bash
cd DistributedTrainingFramework/Framework
python client/client.py --server-url http://localhost:8000 --config config/config.yaml
```

### 方式3：从项目根目录运行

```bash
cd DistributedTrainingFramework

# 设置 PYTHONPATH（Windows）
set PYTHONPATH=%CD%\Framework;%PYTHONPATH%

# 运行服务器
python Framework/server/server.py --config Framework/config/config.yaml
```

## ⚙️ 配置

编辑 `Framework/config/config.yaml` 来配置：

- **模型**: 修改 `model.type` 和 `model.config`
- **数据集**: 修改 `dataset.type` 和 `dataset.config`
- **训练策略**: 修改 `training.strategy` 和 `training.config`

## 🧪 测试插件加载

运行测试脚本检查插件是否正确加载：

```bash
cd DistributedTrainingFramework/Framework
python test_plugin_loading.py
```

## 📝 注意事项

1. **数据集插件依赖**: 
   - MNIST/CIFAR10 需要 `torchvision`
   - Anime 数据集需要 `PIL` (来自 `Pillow`)
   
   如果这些依赖缺失，对应插件将无法加载，但不影响其他插件。

2. **模型插件**: UNet 模型插件已成功实现并可以加载。

3. **训练策略**: Diffusion 训练策略插件已成功实现。

4. **配置文件**: 确保配置文件路径正确，或使用默认路径 `Framework/config/config.yaml`。

## 🐛 故障排除

### 问题1: 插件加载失败

**症状**: 运行 `test_plugin_loading.py` 时显示插件列表为空

**解决方案**:
- 检查是否安装了所有依赖
- 确保从正确的目录运行脚本
- 查看错误信息，通常是缺少某些 Python 包

### 问题2: 导入错误

**症状**: `ModuleNotFoundError: No module named 'Framework'`

**解决方案**: 
- 使用提供的启动脚本 (`run_server.py`, `run_client.py`)
- 或确保从项目根目录运行并设置 PYTHONPATH

### 问题3: 配置文件未找到

**症状**: `FileNotFoundError: 配置文件不存在`

**解决方案**:
- 使用绝对路径指定配置文件
- 或确保在正确的工作目录运行
- 或使用 `--config` 参数指定配置文件路径

## ✅ 验证安装

运行以下命令验证一切正常：

```bash
cd DistributedTrainingFramework/Framework
python test_plugin_loading.py
```

如果看到以下输出，说明安装成功：
```
✓ UNet 模型插件
✓ Diffusion 训练策略插件
✓ 成功创建模型
```

数据集插件可能需要安装 `torchvision` 和 `Pillow` 才能加载。
