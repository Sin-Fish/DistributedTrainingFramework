"""
进程管理器
用于管理服务器和客户端进程的启动和停止
"""
import subprocess
import os
import sys
import signal
import psutil
from pathlib import Path
from typing import Dict, List, Optional
import json


class ProcessManager:
    """进程管理器"""
    
    def __init__(self):
        self.processes: Dict[str, subprocess.Popen] = {}
        self.process_info: Dict[str, Dict] = {}
        
        # 计算项目路径
        self.project_root = Path(__file__).parent.parent.parent.resolve()
        self.framework_dir = self.project_root / "Framework"
    
    def start_server(self, host: str = "0.0.0.0", port: int = 8000, config_path: Optional[str] = None) -> Dict:
        """启动服务器进程"""
        server_id = "server"
        
        # 检查是否已运行
        if server_id in self.processes:
            proc = self.processes[server_id]
            if proc.poll() is None:  # 进程仍在运行
                return {
                    "status": "already_running",
                    "pid": proc.pid,
                    "message": "服务器已在运行中"
                }
        
        # 构建启动命令
        python_exe = sys.executable
        server_script = str(self.framework_dir / "run_server.py")
        
        cmd = [python_exe, server_script, "--host", host, "--port", str(port)]
        if config_path:
            cmd.extend(["--config", config_path])
        
        # 设置环境变量
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.framework_dir) + os.pathsep + str(self.project_root)
        
        try:
            # 启动进程
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
            )
            
            self.processes[server_id] = proc
            self.process_info[server_id] = {
                "type": "server",
                "id": server_id,
                "pid": proc.pid,
                "host": host,
                "port": port,
                "config_path": config_path,
                "status": "running"
            }
            
            return {
                "status": "started",
                "pid": proc.pid,
                "message": "服务器启动成功"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"启动服务器失败: {str(e)}"
            }
    
    def start_client(self, client_id: str, server_url: str, 
                     data_path: Optional[str] = None, 
                     config_path: Optional[str] = None) -> Dict:
        """启动客户端进程"""
        # 检查是否已运行
        if client_id in self.processes:
            proc = self.processes[client_id]
            if proc.poll() is None:  # 进程仍在运行
                return {
                    "status": "already_running",
                    "pid": proc.pid,
                    "message": f"客户端 {client_id} 已在运行中"
                }
        
        # 构建启动命令
        python_exe = sys.executable
        client_script = str(self.framework_dir / "run_client.py")
        
        cmd = [python_exe, client_script, "--server-url", server_url]
        if client_id:
            cmd.extend(["--client-id", client_id])
        if data_path:
            cmd.extend(["--data-path", data_path])
        if config_path:
            cmd.extend(["--config", config_path])
        
        # 设置环境变量
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.framework_dir) + os.pathsep + str(self.project_root)
        
        try:
            # 启动进程
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
            )
            
            self.processes[client_id] = proc
            self.process_info[client_id] = {
                "type": "client",
                "id": client_id,
                "pid": proc.pid,
                "server_url": server_url,
                "data_path": data_path,
                "config_path": config_path,
                "status": "running"
            }
            
            return {
                "status": "started",
                "pid": proc.pid,
                "message": f"客户端 {client_id} 启动成功"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"启动客户端失败: {str(e)}"
            }
    
    def stop_process(self, process_id: str) -> Dict:
        """停止进程"""
        if process_id not in self.processes:
            return {
                "status": "not_found",
                "message": f"进程 {process_id} 未找到"
            }
        
        proc = self.processes[process_id]
        
        try:
            # 检查进程是否仍在运行
            if proc.poll() is None:
                # 进程仍在运行，尝试终止
                if sys.platform == "win32":
                    proc.terminate()
                else:
                    proc.send_signal(signal.SIGTERM)
                
                # 等待进程结束（最多5秒）
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # 强制终止
                    proc.kill()
                    proc.wait()
            
            # 清理进程信息
            del self.processes[process_id]
            if process_id in self.process_info:
                self.process_info[process_id]["status"] = "stopped"
            
            return {
                "status": "stopped",
                "message": f"进程 {process_id} 已停止"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"停止进程失败: {str(e)}"
            }
    
    def list_processes(self) -> List[Dict]:
        """列出所有进程"""
        processes = []
        
        for process_id, proc in self.processes.items():
            info = self.process_info.get(process_id, {})
            status = "running" if proc.poll() is None else "stopped"
            
            processes.append({
                "id": process_id,
                "type": info.get("type", "unknown"),
                "pid": proc.pid,
                "status": status,
                **info
            })
        
        return processes
    
    def get_process_status(self, process_id: str) -> Optional[Dict]:
        """获取进程状态"""
        if process_id not in self.processes:
            return None
        
        proc = self.processes[process_id]
        info = self.process_info.get(process_id, {})
        status = "running" if proc.poll() is None else "stopped"
        
        return {
            "id": process_id,
            "type": info.get("type", "unknown"),
            "pid": proc.pid,
            "status": status,
            **info
        }


# 全局进程管理器实例
_process_manager = None

def get_process_manager() -> ProcessManager:
    """获取进程管理器实例（单例）"""
    global _process_manager
    if _process_manager is None:
        _process_manager = ProcessManager()
    return _process_manager
