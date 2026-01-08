# Docker 使用说明

## 文件说明

- `docker-compose.yml`: Docker Compose 配置文件，定义服务器和客户端服务
- `Dockerfile.server`: 服务器容器镜像构建文件
- `Dockerfile.client`: 客户端容器镜像构建文件
- `.dockerignore`: Docker 构建时忽略的文件

## 快速开始

### 1. 构建镜像

```bash
# 构建所有镜像
docker-compose build

# 或分别构建
docker-compose build distributed-training-server
docker-compose build distributed-training-client
```

### 2. 启动服务器

```bash
# 使用 docker-compose 启动
docker-compose up -d distributed-training-server

# 或使用控制器
python Framework/control/distributed_controller.py
# 选择选项 1: 启动服务器
```

### 3. 启动客户端

客户端需要通过 `docker run` 手动创建实例（因为每个客户端需要不同的 ID）：

```bash
docker run -d \
  --name distributed-client-<client_id> \
  --network distributed-training-net \
  -e SERVER_URL=http://distributed-training-server:8000 \
  -e CLIENT_ID=<client_id> \
  -e DATA_PATH=/app/data/<data_file> \
  -v $(pwd)/Framework:/app/Framework \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/local_data_shards:/app/local_data_shards \
  distributed-training-client:latest
```

或使用控制器：

```bash
python Framework/control/distributed_controller.py
# 选择选项 2: 启动客户端
```

### 4. 查看日志

```bash
# 服务器日志
docker logs -f distributed-training-server

# 客户端日志
docker logs -f distributed-client-<client_id>
```

### 5. 停止服务

```bash
# 停止服务器
docker-compose stop distributed-training-server

# 停止所有客户端
docker stop $(docker ps -q --filter "name=distributed-client-")

# 或使用控制器
python Framework/control/distributed_controller.py
# 选择相应选项
```

## 环境变量

### 服务器环境变量

- `SERVER_HOST`: 监听地址（默认: 0.0.0.0）
- `SERVER_PORT`: 监听端口（默认: 8000）
- `CONFIG_PATH`: 配置文件路径（默认: /app/Framework/config/config.yaml）

### 客户端环境变量

- `SERVER_URL`: 服务器地址（默认: http://distributed-training-server:8000）
- `CLIENT_ID`: 客户端ID（可选，会自动生成）
- `DATA_PATH`: 数据文件路径（可选）
- `CONFIG_PATH`: 配置文件路径（默认: /app/Framework/config/config.yaml）
- `PRIVACY_LEVEL`: 隐私级别（默认: medium）

## 数据卷挂载

- `./Framework` → `/app/Framework`: 代码目录
- `./data` → `/app/data`: 数据目录
- `./data_shards` → `/app/data_shards`: 服务器数据分片目录
- `./local_data_shards` → `/app/local_data_shards`: 客户端本地数据分片目录
- `./Framework/aggregated_models` → `/app/Framework/aggregated_models`: 聚合模型目录

## 网络

所有容器连接到 `distributed-training-net` 网络，容器间可以通过服务名通信。

## 注意事项

1. 首次运行需要构建镜像，可能需要较长时间
2. 确保 Docker 和 docker-compose 已安装
3. 客户端容器不会自动启动，需要通过 `docker run` 手动创建
4. 数据文件需要放在 `./data` 目录下
5. 配置文件需要放在 `./Framework/config/` 目录下
