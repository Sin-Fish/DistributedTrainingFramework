"""
配置加载器
支持从YAML文件或字典加载配置
"""
import yaml
import os
from typing import Dict, Any, Optional
from pathlib import Path


class ConfigLoader:
    """配置加载器"""
    
    @staticmethod
    def load_from_file(config_path: str) -> Dict[str, Any]:
        """
        从YAML文件加载配置
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            配置字典
        """
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        return config
    
    @staticmethod
    def load_from_dict(config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        从字典加载配置（直接返回）
        
        Args:
            config_dict: 配置字典
            
        Returns:
            配置字典
        """
        return config_dict
    
    @staticmethod
    def load_from_env() -> Dict[str, Any]:
        """
        从环境变量加载配置
        环境变量格式: FRAMEWORK_CONFIG_<SECTION>_<KEY>=value
        
        Returns:
            配置字典
        """
        config = {}
        
        # 解析环境变量
        for key, value in os.environ.items():
            if key.startswith("FRAMEWORK_CONFIG_"):
                parts = key.replace("FRAMEWORK_CONFIG_", "").split("_")
                if len(parts) >= 2:
                    section = parts[0].lower()
                    key_name = "_".join(parts[1:]).lower()
                    
                    if section not in config:
                        config[section] = {}
                    
                    # 尝试转换类型
                    try:
                        if value.lower() in ["true", "false"]:
                            config[section][key_name] = value.lower() == "true"
                        elif value.isdigit():
                            config[section][key_name] = int(value)
                        else:
                            try:
                                config[section][key_name] = float(value)
                            except ValueError:
                                config[section][key_name] = value
                    except:
                        config[section][key_name] = value
        
        return config
    
    @staticmethod
    def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
        """
        合并多个配置字典（后面的覆盖前面的）
        
        Args:
            *configs: 多个配置字典
            
        Returns:
            合并后的配置字典
        """
        merged = {}
        for config in configs:
            merged.update(config)
        return merged
    
    @staticmethod
    def get_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """获取模型配置"""
        return config.get("model", {})
    
    @staticmethod
    def get_dataset_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """获取数据集配置"""
        return config.get("dataset", {})
    
    @staticmethod
    def get_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """获取训练配置"""
        return config.get("training", {})
    
    @staticmethod
    def get_evaluation_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """获取评估配置"""
        return config.get("evaluation", {})
