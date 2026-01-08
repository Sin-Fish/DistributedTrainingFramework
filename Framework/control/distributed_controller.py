"""
分布式训练系统控制器
支持 Docker 容器管理和训练流程控制
"""
import os
import subprocess
import sys
import time
import requests
import json
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path


class DistributedTrainingController:
    """分布式训练系统控制器"""
    
    def __init__(self):
        """初始化控制器"""
        # 计算项目根目录路径
        self.project_root = Path(__file__).parent.parent.parent.resolve()
        self.compose_file = self.project_root / "docker-compose.yml"
        self.config_dir = self.project_root / "Framework" / "config"
        self.data_dir = self.project_root / "data"  # 默认数据目录
        
        # 确保数据目录存在
        self.data_dir.mkdir(exist_ok=True)
        
        # 服务器配置
        self.server_url = "http://localhost:8000"
        self.server_container_name = "distributed-training-server"
        self.client_image_name = "distributed-training-client:latest"
        self.server_service_name = "distributed-training-server"
        self.network_name = "distributed-training-net"
        
        # 跟踪客户端容器
        self.client_containers: List[str] = []

    def _gpu_available(self) -> bool:
        """检测宿主机是否有可用 GPU（通过 nvidia-smi）"""
        try:
            result = subprocess.run(
                ["nvidia-smi"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=3
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False
    
    def check_docker(self) -> bool:
        """检查 Docker 是否运行"""
        try:
            result = subprocess.run(
                ["docker", "info"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False
    
    def check_docker_compose(self) -> bool:
        """检查 docker-compose 是否可用"""
        try:
            result = subprocess.run(
                ["docker-compose", "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False
    
    def display_menu(self):
        """显示主菜单"""
        print("\n" + "="*60)
        print("        分布式训练系统控制台")
        print("="*60)
        print("1.  启动服务器")
        print("2.  启动客户端")
        print("3.  开始训练")
        print("4.  查看已连接客户端")
        print("5.  停止服务器")
        print("6.  停止单个客户端")
        print("7.  停止所有客户端")
        print("8.  查看服务器日志")
        print("9.  查看客户端日志")
        print("10. 查看所有客户端容器")
        print("11. 检查服务器状态")
        print("12. 重建Docker镜像")
        print("0.  退出")
        print("="*60)
    
    def start_server(self):
        """启动服务器容器"""
        print("\n[启动服务器]")
        
        # 检查 Docker
        if not self.check_docker():
            print("❌ 错误: Docker 服务未运行，请先启动 Docker")
            return
        
        if not self.check_docker_compose():
            print("❌ 错误: docker-compose 不可用")
            return
        
        # 检查 compose 文件
        if not self.compose_file.exists():
            print(f"❌ 错误: docker-compose.yml 文件不存在: {self.compose_file}")
            print("   请先创建 docker-compose.yml 文件")
            return
        
        # 检查服务器是否已运行
        result = subprocess.run(
            ["docker", "ps", "--filter", f"name={self.server_container_name}", "--format", "{{.Names}}"],
            capture_output=True,
            text=True
        )
        
        if self.server_container_name in result.stdout:
            print(f"✓ 服务器容器已在运行中: {self.server_container_name}")
            return
        
        # 获取配置
        port = input("请输入服务器端口 (默认 8000): ").strip() or "8000"
        host = input("请输入监听地址 (默认 0.0.0.0): ").strip() or "0.0.0.0"
        config_path_input = input(f"请输入配置文件路径 (默认使用容器内路径 /app/Framework/config/config.yaml): ").strip()
        
        # 容器内的配置文件路径（使用容器内路径，而不是主机路径）
        if config_path_input:
            # 如果用户输入了路径，检查是否是相对路径
            if os.path.isabs(config_path_input):
                # 如果是绝对路径，可能是主机路径，需要转换为容器内路径
                # 假设配置文件在 Framework/config/ 目录下
                config_name = os.path.basename(config_path_input)
                container_config_path = f"/app/Framework/config/{config_name}"
            else:
                # 相对路径，相对于容器内的 /app/Framework/config/
                container_config_path = f"/app/Framework/config/{config_path_input}"
        else:
            # 使用默认容器内路径
            container_config_path = "/app/Framework/config/config.yaml"
        
        print(f"\n正在启动服务器...")
        print(f"  端口: {port}")
        print(f"  地址: {host}")
        print(f"  配置（容器内路径）: {container_config_path}")
        
        # 设置环境变量（使用容器内路径）
        env = os.environ.copy()
        env["SERVER_PORT"] = port
        env["SERVER_HOST"] = host
        env["CONFIG_PATH"] = container_config_path
        
        # 检查容器是否存在但已停止
        result = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"name={self.server_container_name}", "--format", "{{.Names}}"],
            capture_output=True,
            text=True
        )
        
        if self.server_container_name in result.stdout:
            # 启动现有容器
            print("发现已停止的服务器容器，正在启动...")
            result = subprocess.run(
                ["docker-compose", "-f", str(self.compose_file), "start", self.server_service_name],
                cwd=self.project_root,
                env=env
            )
        else:
            # 创建并启动新容器
            print("正在创建并启动服务器容器...")
            result = subprocess.run(
                ["docker-compose", "-f", str(self.compose_file), "up", "-d", self.server_service_name],
                cwd=self.project_root,
                env=env
            )
        
        if result.returncode == 0:
            print("✓ 服务器启动成功！")
            print(f"  访问地址: http://{host}:{port}")
            # 等待服务器启动
            print("等待服务器就绪...")
            time.sleep(5)
        else:
            print("❌ 服务器启动失败")
            print(f"错误代码: {result.returncode}")
    
    def start_client(self):
        """启动客户端容器"""
        print("\n[启动客户端]")
        
        if not self.check_docker():
            print("❌ 错误: Docker 服务未运行")
            return
        
        # 检查服务器是否运行
        result = subprocess.run(
            ["docker", "ps", "--filter", f"name={self.server_container_name}", "--format", "{{.Names}}"],
            capture_output=True,
            text=True
        )
        if self.server_container_name not in result.stdout:
            print("⚠ 警告: 服务器容器未运行，客户端可能无法连接")
            start = input("是否继续? (y/n): ").strip().lower()
            if start != 'y':
                return
        
        # 获取配置
        print("\n客户端配置:")
        client_id = input("客户端ID (留空自动生成): ").strip()
        if not client_id:
            client_id = f"client_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        server_url = input(f"服务器地址 (默认 http://{self.server_container_name}:8000): ").strip()
        if not server_url:
            server_url = f"http://{self.server_container_name}:8000"
        
        # 配置文件（容器内路径）
        config_path_input = input(f"配置文件路径 (留空使用默认 /app/Framework/config/config.yaml): ").strip()
        if config_path_input:
            # 如果用户输入了路径，转换为容器内路径
            if os.path.isabs(config_path_input):
                config_name = os.path.basename(config_path_input)
                container_config_path = f"/app/Framework/config/{config_name}"
            else:
                container_config_path = f"/app/Framework/config/{config_path_input}"
        else:
            container_config_path = "/app/Framework/config/config.yaml"
        
        # 数据路径（可选，仅在使用用户行为数据时需要）
        # 注意：如果使用插件数据集（如MNIST），数据由服务器分配，不需要客户端提供数据路径
        print(f"\n注意: 如果使用插件数据集（如MNIST、CIFAR10），数据由服务器分配，无需提供数据路径")
        print(f"      仅在使用用户行为数据时才需要提供数据路径")
        data_path = input(f"数据文件路径 (留空跳过，使用插件数据集): ").strip()
        
        container_name = f"distributed-client-{client_id}"
        
        # 检查容器名是否已存在
        result = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"name={container_name}", "--format", "{{.Names}}"],
            capture_output=True,
            text=True
        )
        if container_name in result.stdout:
            print(f"❌ 错误: 容器 {container_name} 已存在")
            overwrite = input("是否删除并重建? (y/n): ").strip().lower()
            if overwrite == 'y':
                subprocess.run(["docker", "rm", "-f", container_name], capture_output=True)
            else:
                return
        
        print(f"\n正在启动客户端容器...")
        print(f"  容器名: {container_name}")
        print(f"  客户端ID: {client_id}")
        print(f"  服务器: {server_url}")
        print(f"  配置: {container_config_path}")
        if data_path:
            print(f"  数据: {data_path} (仅用于用户行为数据)")
        else:
            print(f"  数据: 由服务器分配 (使用插件数据集)")
        
        # 检查镜像是否存在，如果不存在则构建
        result = subprocess.run(
            ["docker", "images", "-q", self.client_image_name],
            capture_output=True,
            text=True
        )
        if not result.stdout.strip():
            print(f"⚠ 客户端镜像不存在，正在构建...")
            print(f"执行命令: docker build -f Dockerfile.client -t {self.client_image_name} .")
            # 不使用 capture_output，让输出实时显示
            build_result = subprocess.run(
                ["docker", "build", "-f", "Dockerfile.client", "-t", self.client_image_name, "."],
                cwd=self.project_root
            )
            if build_result.returncode != 0:
                print(f"❌ 镜像构建失败，退出代码: {build_result.returncode}")
                return
            print("✓ 镜像构建完成")
        
        # 构建 docker run 命令
        cmd = [
            "docker", "run", "-d",
            "--name", container_name,
            "--network", self.network_name,
        ]
        
        # 如果宿主机有GPU，添加GPU支持
        if self._gpu_available():
            cmd.extend(["--gpus", "all"])
            print("✓ 检测到GPU，已启用GPU支持")
        else:
            print("⚠ 未检测到GPU，将使用CPU训练")
        
        # 挂载必要的目录（从 docker-compose.yml 参考）
        cmd.extend(["-v", f"{self.project_root}/Framework:/app/Framework"])
        cmd.extend(["-v", f"{self.project_root}/local_data_shards:/app/local_data_shards"])
        
        # 环境变量
        env_vars = [
            ("SERVER_URL", server_url),
            ("CLIENT_ID", client_id),
            ("CONFIG_PATH", container_config_path),
        ]
        
        # 只有在提供数据路径时才添加（用于用户行为数据）
        if data_path:
            # 挂载数据目录
            host_data_dir = Path(data_path).parent if Path(data_path).is_absolute() else self.data_dir / Path(data_path).parent
            host_data_dir = host_data_dir.resolve()
            container_data_path = f"/app/data/{Path(data_path).name}"
            cmd.extend(["-v", f"{host_data_dir}:/app/data"])
            env_vars.append(("DATA_PATH", container_data_path))
        
        # 添加环境变量
        for key, value in env_vars:
            cmd.extend(["-e", f"{key}={value}"])
        
        # 镜像名
        cmd.append(self.client_image_name)
        
        # 执行命令
        print(f"执行命令: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"✓ 客户端启动成功！")
            print(f"  容器ID: {result.stdout.strip()}")
            self.client_containers.append(container_name)
        else:
            print("❌ 客户端启动失败")
            print(f"错误: {result.stderr}")
    
    def start_training(self):
        """开始训练"""
        print("\n[开始训练]")
        
        # 检查服务器是否运行
        try:
            response = requests.get(f"{self.server_url}/api/system/status", timeout=5)
            if response.status_code != 200:
                print("❌ 错误: 无法连接到服务器")
                return
        except requests.RequestException as e:
            print(f"❌ 错误: 无法连接到服务器: {e}")
            return
        
        print("正在启动训练...")
        
        try:
            response = requests.get(
                f"{self.server_url}/api/training/start",
                timeout=300  # 增加到5分钟，因为可能需要提取数据分片
            )
            
            if response.status_code == 200:
                result = response.json()
                print("✓ 训练启动成功！")
                
                # 优化输出，不打印完整的JSON（特别是indices数组）
                print(f"  状态: {result.get('status', 'unknown')}")
                print(f"  参与客户端数量: {result.get('client_count', 0)}")
                
                # 如果有训练信息，只显示摘要
                training_info = result.get('training_info', {})
                if training_info:
                    print(f"  模型类型: {training_info.get('model_type', 'unknown')}")
                    clients = training_info.get('clients', [])
                    if clients:
                        client_display = ', '.join(clients[:3])  # 只显示前3个
                        if len(clients) > 3:
                            client_display += f" ... (共{len(clients)}个)"
                        print(f"  客户端列表: {client_display}")
                    
                    # 显示数据分片摘要（不打印完整的indices）
                    data_shards = training_info.get('data_shards', {})
                    if data_shards:
                        print(f"  数据分片数量: {len(data_shards)}")
                        for client_id, shard_info in list(data_shards.items())[:3]:  # 只显示前3个
                            size = shard_info.get('size', 0)
                            indices = shard_info.get('indices', [])
                            if indices:
                                start_idx = indices[0] if isinstance(indices, list) and len(indices) > 0 else 0
                                end_idx = indices[-1] if isinstance(indices, list) and len(indices) > 0 else 0
                                print(f"    - {client_id}: {size} 个样本 (索引 {start_idx}-{end_idx})")
                        if len(data_shards) > 3:
                            print(f"    ... 还有 {len(data_shards) - 3} 个客户端的数据分片")
                
                print("\n提示: 训练已在后台启动，客户端正在处理数据分片并开始训练")
                print("      使用选项 8 或 9 查看服务器或客户端日志以监控训练进度")
            else:
                print(f"❌ 训练启动失败: {response.status_code}")
                try:
                    error_data = response.json()
                    print(f"  错误详情: {error_data.get('detail', response.text)}")
                except:
                    print(f"  错误详情: {response.text}")
        except requests.Timeout:
            print("❌ 请求超时（服务器可能需要较长时间提取数据分片）")
            print("   提示: 可以查看服务器日志确认训练是否已启动")
        except requests.RequestException as e:
            print(f"❌ 请求失败: {e}")
    
    def list_clients(self):
        """查看已连接客户端"""
        print("\n[已连接客户端]")
        
        try:
            response = requests.get(f"{self.server_url}/api/system/clients", timeout=5)
            if response.status_code == 200:
                clients = response.json()
                
                # 支持两种返回格式：数组或对象
                if isinstance(clients, dict):
                    # 如果是对象，尝试提取客户端列表
                    if "clients" in clients:
                        clients = clients["clients"]
                    else:
                        # 如果是对象字典（旧格式），转换为列表
                        clients = [{"id": k, **v} for k, v in clients.items()]
                
                if isinstance(clients, list) and clients:
                    print(f"已连接客户端数量: {len(clients)}")
                    for client in clients:
                        # 支持对象和字符串两种格式
                        if isinstance(client, dict):
                            client_id = client.get("id", client.get("client_id", "未知"))
                            status = client.get("status", client.get("display_status", "未知"))
                            in_queue = client.get("in_queue", False)
                            queue_status = "（已入列）" if in_queue else "（未入列）"
                            print(f"  - {client_id}: {status}{queue_status}")
                        else:
                            print(f"  - {client}")
                elif isinstance(clients, list):
                    print("暂无已连接的客户端")
                else:
                    print(f"⚠ 客户端数据格式异常: {type(clients)}")
            else:
                print(f"❌ 获取客户端列表失败: {response.status_code}")
        except requests.RequestException as e:
            print(f"❌ 无法连接到服务器: {e}")
    
    def stop_server(self):
        """停止服务器"""
        print("\n[停止服务器]")
        
        confirm = input("确认停止服务器? (y/n): ").strip().lower()
        if confirm != 'y':
            return
        
        result = subprocess.run(
            ["docker-compose", "-f", str(self.compose_file), "stop", self.server_service_name],
            cwd=self.project_root
        )
        
        if result.returncode == 0:
            print("✓ 服务器已停止")
        else:
            print("❌ 停止服务器失败")
    
    def stop_client(self):
        """停止单个客户端"""
        print("\n[停止客户端]")
        
        # 获取所有客户端容器
        containers = self.get_client_containers()
        if not containers:
            print("没有运行中的客户端容器")
            return
        
        print("运行中的客户端容器:")
        for i, name in enumerate(containers, 1):
            print(f"  {i}. {name}")
        
        choice = input("请选择要停止的客户端编号: ").strip()
        if not choice.isdigit():
            print("❌ 无效选择")
            return
        
        idx = int(choice) - 1
        if 0 <= idx < len(containers):
            container_name = containers[idx]
            print(f"正在停止 {container_name}...")
            result = subprocess.run(["docker", "stop", container_name], capture_output=True)
            if result.returncode == 0:
                print(f"✓ {container_name} 已停止")
            else:
                print(f"❌ 停止失败")
        else:
            print("❌ 无效选择")
    
    def stop_all_clients(self):
        """停止所有客户端"""
        print("\n[停止所有客户端]")
        
        containers = self.get_client_containers()
        if not containers:
            print("没有运行中的客户端容器")
            return
        
        print(f"找到 {len(containers)} 个客户端容器")
        confirm = input("确认停止所有客户端? (y/n): ").strip().lower()
        if confirm != 'y':
            return
        
        for container in containers:
            print(f"正在停止 {container}...")
            subprocess.run(["docker", "stop", container], capture_output=True)
        
        print("✓ 所有客户端已停止")
    
    def get_client_containers(self) -> List[str]:
        """获取所有客户端容器名"""
        result = subprocess.run(
            ["docker", "ps", "--filter", "name=distributed-client-", "--format", "{{.Names}}"],
            capture_output=True,
            text=True
        )
        return [name for name in result.stdout.strip().split('\n') if name]
    
    def view_server_logs(self):
        """查看服务器日志"""
        print("\n[服务器日志] (按 Ctrl+C 退出)")
        try:
            subprocess.run(
                ["docker", "logs", "-f", self.server_container_name],
                cwd=self.project_root
            )
        except KeyboardInterrupt:
            print("\n已退出日志查看")
    
    def view_client_logs(self):
        """查看客户端日志"""
        print("\n[客户端日志]")
        
        containers = self.get_client_containers()
        if not containers:
            print("没有运行中的客户端容器")
            return
        
        print("运行中的客户端容器:")
        for i, name in enumerate(containers, 1):
            print(f"  {i}. {name}")
        
        choice = input("请选择要查看的客户端编号: ").strip()
        if not choice.isdigit():
            print("❌ 无效选择")
            return
        
        idx = int(choice) - 1
        if 0 <= idx < len(containers):
            container_name = containers[idx]
            print(f"\n{container_name} 的日志 (按 Ctrl+C 退出):")
            try:
                subprocess.run(["docker", "logs", "-f", container_name])
            except KeyboardInterrupt:
                print("\n已退出日志查看")
        else:
            print("❌ 无效选择")
    
    def list_all_client_containers(self):
        """查看所有客户端容器"""
        print("\n[所有客户端容器]")
        
        # 获取运行中的容器
        running_result = subprocess.run(
            ["docker", "ps", "--filter", "name=distributed-client-", "--format", "{{.Names}}\t{{.Status}}\t{{.Ports}}"],
            capture_output=True,
            text=True
        )
        
        # 获取所有容器（包括已停止的）
        all_result = subprocess.run(
            ["docker", "ps", "-a", "--filter", "name=distributed-client-", "--format", "{{.Names}}\t{{.Status}}\t{{.Ports}}"],
            capture_output=True,
            text=True
        )
        
        running_containers = [line for line in running_result.stdout.strip().split('\n') if line]
        all_containers = [line for line in all_result.stdout.strip().split('\n') if line]
        
        if running_containers:
            print(f"\n运行中的客户端容器 ({len(running_containers)} 个):")
            for i, container_info in enumerate(running_containers, 1):
                parts = container_info.split('\t')
                name = parts[0] if parts else container_info
                status = parts[1] if len(parts) > 1 else "运行中"
                print(f"  {i}. {name} - {status}")
        else:
            print("\n没有运行中的客户端容器")
        
        stopped_containers = [c for c in all_containers if c not in running_containers]
        if stopped_containers:
            print(f"\n已停止的客户端容器 ({len(stopped_containers)} 个):")
            for i, container_info in enumerate(stopped_containers, 1):
                parts = container_info.split('\t')
                name = parts[0] if parts else container_info
                status = parts[1] if len(parts) > 1 else "已停止"
                print(f"  {i}. {name} - {status}")
    
    def check_server_status(self):
        """检查服务器状态"""
        print("\n[检查服务器状态]")
        
        # 检查容器状态
        result = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"name={self.server_container_name}", "--format", "{{.Names}}\t{{.Status}}\t{{.Ports}}"],
            capture_output=True,
            text=True
        )
        
        if self.server_container_name in result.stdout:
            print("容器状态:")
            for line in result.stdout.strip().split('\n'):
                if self.server_container_name in line:
                    parts = line.split('\t')
                    name = parts[0] if parts else line
                    status = parts[1] if len(parts) > 1 else "未知"
                    ports = parts[2] if len(parts) > 2 else "无"
                    print(f"  容器名: {name}")
                    print(f"  状态: {status}")
                    print(f"  端口: {ports}")
        else:
            print("❌ 服务器容器不存在")
            return
        
        # 检查服务器API是否可访问
        print("\nAPI 状态:")
        try:
            response = requests.get(f"{self.server_url}/api/system/status", timeout=5)
            if response.status_code == 200:
                status_data = response.json()
                print("  ✓ 服务器API可访问")
                print(f"  响应: {json.dumps(status_data, indent=4, ensure_ascii=False)}")
            else:
                print(f"  ⚠ 服务器API响应异常: {response.status_code}")
        except requests.RequestException as e:
            print(f"  ❌ 无法连接到服务器API: {e}")
        
        # 检查已连接客户端
        try:
            response = requests.get(f"{self.server_url}/api/system/clients", timeout=5)
            if response.status_code == 200:
                clients = response.json()
                if isinstance(clients, dict) and "clients" in clients:
                    clients = clients["clients"]
                print(f"\n已连接客户端: {len(clients) if clients else 0} 个")
        except requests.RequestException:
            pass
    
    def rebuild_docker_images(self):
        """重建Docker镜像"""
        print("\n[重建Docker镜像]")
        
        if not self.check_docker():
            print("❌ 错误: Docker 服务未运行")
            return
        
        if not self.check_docker_compose():
            print("❌ 错误: docker-compose 不可用")
            return
        
        if not self.compose_file.exists():
            print(f"❌ 错误: docker-compose.yml 文件不存在: {self.compose_file}")
            return
        
        print("警告: 重建镜像将停止并删除现有容器")
        confirm = input("确认重建? (y/n): ").strip().lower()
        if confirm != 'y':
            return
        
        print("\n正在停止所有相关容器...")
        subprocess.run(
            ["docker-compose", "-f", str(self.compose_file), "down"],
            cwd=self.project_root,
            capture_output=True
        )
        
        print("正在重建镜像...")
        result = subprocess.run(
            ["docker-compose", "-f", str(self.compose_file), "build", "--no-cache"],
            cwd=self.project_root
        )
        
        if result.returncode == 0:
            print("✓ 镜像重建成功！")
        else:
            print("❌ 镜像重建失败")
    
    def run(self):
        """运行主循环"""
        print("\n欢迎使用分布式训练系统控制器！")
        
        while True:
            self.display_menu()
            choice = input("请选择操作: ").strip()
            
            if choice == "1":
                self.start_server()
            elif choice == "2":
                self.start_client()
            elif choice == "3":
                self.start_training()
            elif choice == "4":
                self.list_clients()
            elif choice == "5":
                self.stop_server()
            elif choice == "6":
                self.stop_client()
            elif choice == "7":
                self.stop_all_clients()
            elif choice == "8":
                self.view_server_logs()
            elif choice == "9":
                self.view_client_logs()
            elif choice == "10":
                self.list_all_client_containers()
            elif choice == "11":
                self.check_server_status()
            elif choice == "12":
                self.rebuild_docker_images()
            elif choice == "0":
                print("\n正在退出...")
                break
            else:
                print("❌ 无效选择，请重试！")
            
            if choice != "0":
                input("\n按回车键继续...")


if __name__ == "__main__":
    controller = DistributedTrainingController()
    controller.run()