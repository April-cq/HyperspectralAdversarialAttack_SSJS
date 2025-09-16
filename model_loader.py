import importlib

from matplotlib.dates import MO
import torch
from model_configs import HU_MODEL_CONFIGS, IN_MODEL_CONFIGS, SA_MODEL_CONFIGS

def load_model(model_name,dataset, device, is_train=False):
    """
    加载指定名称的模型
    
    参数:
        model_name (str): 模型名称，对应MODEL_CONFIGS中的键
        device (torch.device): 设备
        is_train (bool): 模型是否用于训练
    
    返回:
        torch.nn.Module: 加载好的模型
    """
    if dataset=='IN':
        MODEL_CONFIGS=IN_MODEL_CONFIGS
    elif dataset=='Sa':
        MODEL_CONFIGS=SA_MODEL_CONFIGS
    elif dataset=='HU':
        MODEL_CONFIGS=HU_MODEL_CONFIGS
    else:
        print('数据集不存在')
        
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"模型名称 '{model_name}' 未在配置中定义")
    
    config = MODEL_CONFIGS[model_name]
    
    # 动态导入模型类
    module_name, class_name = config['class_path'].rsplit('.', 1)
    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)
    
    # 处理参数中的函数调用
    params = {}
    for key, value in config['params'].items():
        if callable(value):
            params[key] = value()
        else:
            params[key] = value
    
    # 初始化模型
    model = model_class(**params).to(device)
    
    # 加载预训练权重
    try:
        model.load_state_dict(torch.load(config['checkpoint_path']))
    except Exception as e:
        print(f"加载模型权重时出错: {e}")
        if not is_train:
            raise
    
    # 设置模型模式
    model.train() if is_train else model.eval()
    return model    