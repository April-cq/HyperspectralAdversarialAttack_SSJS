import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
# print(PROJECT_ROOT)
MODEL_DIR = PROJECT_ROOT / "models"

# 数据集对应的子目录
DATASET_MODEL_DIRS = {
    "IN": MODEL_DIR / "IN_model",
    "SA": MODEL_DIR / "Sa_model",
    "HU": MODEL_DIR / "HU_model",
}

# 模型配置字典，可根据需要扩展或修改
IN_MODEL_CONFIGS = {
    'SSFTTnet': {
        'class_path': 'model_params.SSFTTnet.SSFTTnet',
        'params': {
            'ch':200,
            'num_classes':16
        },
        'checkpoint_path':  DATASET_MODEL_DIRS["IN"] / "bestSSFTTnet.pth"
    },
    'GSCViT': {
        'class_path': 'model_params.gscvit.GSCViT',
        'params': {
            'num_classes': 16,
            'channels': 200,
            'heads': (16, 16, 16),
            'depth': (1, 1, 1),
            'group_spatial_size': [1, 1, 1],
            'dropout': 0.2,
            'padding': [1, 1, 1],
            'dims': (256, 128, 64),
            'num_groups': [8, 8, 8]
        },
        'checkpoint_path': DATASET_MODEL_DIRS["IN"] / "bestGSCViT.pth"
    },
    'CMT': {
        'class_path': 'model_params.CMT.SP_T',
        'params': {
            'TDFE_hyper_params': (15, 5 * 16, 200, 1, 16),
            'class_num': 16,
            'patchSZ': 15,
            'emb_size': 5 * 16,
            'proj_size': 5 * 16,
            'nhead': 8
        },
        'checkpoint_path':DATASET_MODEL_DIRS["IN"] / "bestCMT.pth"
    },
    'HiT': {
        'class_path': 'model_params.hit.HiT',
        'params': {
            'layers': [4, 3, 14, 3],
            'img_size': 15,
            'patch_size': 3,
            'in_chans': 200,
            'num_classes': 16,
            'embed_dims': [400, 400, 512, 512],
            'transitions': [False, True, False, False],
            'segment_dim': [8, 8, 4, 4],
            'mlp_ratios': [3, 3, 3, 3],
            'skip_lam': 1.0,
            'qkv_bias': True
        },
        'checkpoint_path': DATASET_MODEL_DIRS["IN"] /"bestHiT.pth"
    },
    'morphFormer': {
        'class_path': 'model_params.morphFormer.CNN',
        'params': {
            'FM': 16,
            'NC': 200,
            'Classes': 16,
            'HSIOnly': True
        },
        'checkpoint_path': DATASET_MODEL_DIRS["IN"] /"bestmorphFormer.pth"
    },
    'spectralFormer': {
        'class_path':'model_params.vit_pytorch.ViT',
        'params':{
            'image_size' : 15,
            'near_band' : 200,
            'num_patches' : 1,
            'num_classes' : 16,
            'dim' : 512,
            'depth' : 5,
            'heads' : 4,
            'mlp_dim' : 1024,
            'dropout' : 0.2,
            'emb_dropout' : 0.2,
            'mode' : 'ViT'
        },
        'checkpoint_path':DATASET_MODEL_DIRS["IN"] / "bestspectralFormer.pth"
    }
}    

SA_MODEL_CONFIGS = {
    'SSFTTnet': {
        'class_path': 'model_params.SSFTTnet.SSFTTnet',
        'params': {
            'ch':204,
            'num_classes':16
        },
        'checkpoint_path': DATASET_MODEL_DIRS["SA"] / "bestSSFTTnet.pth"
    },
    'GSCViT': {
        'class_path': 'model_params.gscvit.GSCViT',
        'params': {
            'num_classes': 16,
            'channels': 204,
            'heads': (1, 1, 1),
            'depth': (1, 1, 1),
            'group_spatial_size': [3, 3, 3],
            'dropout': 0.2,
            'padding': [1, 1, 1],
            'dims': (256, 128, 64),
            'num_groups': [16, 16, 16]
        },
        'checkpoint_path': DATASET_MODEL_DIRS["SA"] /"bestGSCViT.pth"
    },
    'CMT': {
        'class_path': 'model_params.CMT.SP_T',
        'params': {
            'TDFE_hyper_params': (15, 5 * 16, 204, 1, 16),
            'class_num': 16,
            'patchSZ': 15,
            'emb_size': 5 * 16,
            'proj_size': 5 * 16,
            'nhead': 8
        },
        'checkpoint_path': DATASET_MODEL_DIRS["SA"] /"bestCMT.pth"
    },
    'HiT': {
        'class_path': 'model_params.hit.HiT',
        'params': {
            'layers': [4, 3, 14, 3],
            'img_size': 15,
            'patch_size': 3,
            'in_chans': 204,
            'num_classes': 16,
            'embed_dims': [408, 408, 512, 512],
            'transitions': [False, True, False, False],
            'segment_dim': [8, 8, 4, 4],
            'mlp_ratios': [3, 3, 3, 3],
            'skip_lam': 1.0,
            'qkv_bias': True
        },
        'checkpoint_path': DATASET_MODEL_DIRS["SA"] /"bestHiT.pth"
    },
    'morphFormer': {
        'class_path': 'model_params.morphFormer.CNN',
        'params': {
            'FM': 16,
            'NC': 204,
            'Classes': 16,
            'HSIOnly': True
        },
        'checkpoint_path': DATASET_MODEL_DIRS["SA"] /"bestmorphFormer.pth"
    },
    'spectralFormer': {
        'class_path':'model_params.vit_pytorch.ViT',
        'params':{
            'image_size' : 15,
            'near_band' : 204,
            'num_patches' : 1,
            'num_classes' : 16,
            'dim' : 512,
            'depth' : 5,
            'heads' : 4,
            'mlp_dim' : 1024,
            'dropout' : 0.2,
            'emb_dropout' : 0.2,
            'mode' : 'CAF'
        },
        'checkpoint_path':DATASET_MODEL_DIRS["SA"] /"bestspectralFormer.pth"
    }
}    


HU_MODEL_CONFIGS = {
    'SSFTTnet': {
        'class_path': 'model_params.SSFTTnet.SSFTTnet',
        'params': {
            'ch':50,
            'num_classes':20
        },
        'checkpoint_path': DATASET_MODEL_DIRS["HU"] / "bestSSFTTnet.pth"
    },
    'GSCViT': {
        'class_path': 'model_params.gscvit.GSCViT',
        'params': {
            'num_classes': 20,
            'channels': 50,
            'heads': (1, 1, 1),
            'depth': (1, 1, 1),
            'group_spatial_size': [3, 3, 3],
            'dropout': 0.2,
            'padding': [1, 1, 1],
            'dims': (256, 128, 64),
            'num_groups': [16, 16, 16]
        },
        'checkpoint_path': DATASET_MODEL_DIRS["HU"] /"bestGSCViT.pth"
    },
    'CMT': {
        'class_path': 'model_params.CMT.SP_T',
        'params': {
            'TDFE_hyper_params': (15, 5 * 20, 50, 1, 20),
            'class_num': 20,
            'patchSZ': 15,
            'emb_size': 5 * 20,
            'proj_size': 5 * 20,
            'nhead': 20
        },
        'checkpoint_path': DATASET_MODEL_DIRS["HU"] /"bestCMT.pth"
    },
    'HiT': {
        'class_path': 'model_params.hit.HiT',
        'params': {
            'layers': [4, 3, 14, 3],
            'img_size': 15,
            'patch_size': 3,
            'in_chans': 50,
            'num_classes': 20,
            'embed_dims': [104, 104, 512, 512],
            'transitions': [False, True, False, False],
            'segment_dim': [8, 8, 4, 4],
            'mlp_ratios': [3, 3, 3, 3],
            'skip_lam': 1.0,
            'qkv_bias': True
        },
        'checkpoint_path': DATASET_MODEL_DIRS["HU"] /"bestHiT.pth"  
    },
    'morphFormer': {
        'class_path': 'model_params.morphFormer.CNN',
        'params': {
            'FM': 16,
            'NC': 50,
            'Classes': 20,
            'HSIOnly': True
        },
        'checkpoint_path': DATASET_MODEL_DIRS["HU"] /"bestmorphFormer.pth"
    },
    'spectralFormer': {
        'class_path':'model_params.vit_pytorch.ViT',
        'params':{
            'image_size' : 15,
            'near_band' : 50,
            'num_patches' : 1,
            'num_classes' : 20,
            'dim' : 512,
            'depth' : 5,
            'heads' : 4,
            'mlp_dim' : 1024,
            'dropout' : 0.2,
            'emb_dropout' : 0.2,
            'mode' : 'CAF'
        },
        'checkpoint_path':DATASET_MODEL_DIRS["HU"] /"bestspectralFormer.pth"
    }
}    