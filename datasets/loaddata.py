import random
import secrets
import numpy as np
import scipy.io as sio
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
import torch
import torch.nn as nn
import torch.optim as optim
from operator import truediv
from evaluate.get_cls_map import get_cls_map
import time
from model_params import SSFTTnet
from sklearn.decomposition import PCA
from pathlib import Path
import pickle
import mat73

DATA_DIR = Path("datasets") 

def loadData(Dataset):
    if Dataset == 'IN':
        # 加载Indian Pines数据集
        mat_data = sio.loadmat(DATA_DIR / "IN" / "Indian_pines_corrected.mat")
        mat_gt = sio.loadmat(DATA_DIR / "IN" /"Indian_pines_gt.mat")
        data_hsi = mat_data['indian_pines_corrected']
        gt_hsi = mat_gt['indian_pines_gt']

    elif Dataset == 'PU':
        # 加载Pavia University数据集
        mat_data = sio.loadmat(DATA_DIR / "PU" / "PaviaU.mat")
        mat_gt = sio.loadmat(DATA_DIR / "PU" / "PaviaU_gt.mat")
        data_hsi = mat_data['paviaU']
        gt_hsi = mat_gt['paviaU_gt']
       

    elif Dataset == 'Sa':
        # 加载Salinas数据集
        mat_data = sio.loadmat(DATA_DIR / "Sa" / "Salinas_corrected.mat")
        mat_gt = sio.loadmat(DATA_DIR / "Sa" / "Salinas_gt.mat")
        data_hsi = mat_data['salinas_corrected']
        gt_hsi = mat_gt['salinas_gt']

    elif Dataset == 'HU':
        # 加载Houston2018数据集
        try:
            mat_data = mat73.loadmat(DATA_DIR / "HU" / "HoustonU.mat")
            mat_gt = mat73.loadmat(DATA_DIR / "HU" / "HoustonU_gt.mat")
        except TypeError:
            mat_data = sio.loadmat(DATA_DIR / "HU" / "HoustonU.mat")
            mat_gt = sio.loadmat(DATA_DIR / "HU" / "HoustonU_gt.mat")
        print(mat_data.keys())
        print(mat_gt.keys())
        data_hsi = mat_data['houstonU']
        gt_hsi = mat_gt['houstonU_gt']
        print(f'datashape:{data_hsi.shape}')

    elif Dataset == 'WHU':
        # 加载Houston2018数据集
        mat_data = sio.loadmat(DATA_DIR / "WHU" / "WHU_Hi_LongKou.mat")
        mat_gt = sio.loadmat(DATA_DIR / "WHU" / "WHU_Hi_LongKou_gt.mat")
        print(mat_data.keys())
        print(mat_gt.keys())
        data_hsi = mat_data['WHU_Hi_LongKou']
        gt_hsi = mat_gt['WHU_Hi_LongKou_gt']
        print(f'datashape:{data_hsi.shape}')
    
    else:
        raise ValueError("Unknown dataset")

    return data_hsi, gt_hsi

# ------------------ 1. 工具函数 ------------------
def padWithZeros(X, margin=2):
    newX = np.zeros((X.shape[0]+2*margin, X.shape[1]+2*margin, X.shape[2]),
                    dtype=X.dtype)
    newX[margin:-margin, margin:-margin, :] = X
    return newX

def extract_patches_by_coords(X, coords, windowSize=15):
    """提取patch"""
    m  = (windowSize-1)//2
    Xp = padWithZeros(X, m)
    out = []
    for r, c in coords:
        r0, c0 = r+m, c+m
        patch = Xp[r0-m:r0+m+1, c0-m:c0+m+1, :]
        out.append(patch)
    return np.asarray(out, dtype=np.float32)

def split_indices(labels, test_ratio=0.3, val_ratio=0.1, seed=None):
    """划分训练集、验证集、测试集"""
    if seed is None:
        seed = secrets.randbelow(10000)
    coords = np.argwhere(labels > 0)
    y_all  = labels[labels > 0] - 1          # 转 0-based
    train_val, test, y_tv, y_test = train_test_split(
        coords, y_all, test_size=test_ratio,
        stratify=y_all, random_state=seed)
    train, val, y_tr, y_val = train_test_split(
        train_val, y_tv,
        test_size=val_ratio/(1-test_ratio),
        stratify=y_tv, random_state=seed)
    return (train, y_tr), (val, y_val), (test, y_test)

class PerBandNormalizer:
    """归一化"""
    def fit(self, X):
        self.min = X.min(axis=(0,1,2)); self.max = X.max(axis=(0,1,2))
    def transform(self, X):
        return (X - self.min) / (self.max - self.min + 1e-12)




def create_srcdata_loader(dataset_name,
                          patch_size=15, test_ratio=0.7, val_ratio=0.1,
                          batch_size=32):
 
    X_full, y_full = loadData(dataset_name)

    # 划分像素索引
    (idx_tr, y_tr), (idx_val, y_val), (idx_te, y_te) = \
        split_indices(y_full, test_ratio, val_ratio,seed=120)
    
    
    # 提取patch
    X_tr = extract_patches_by_coords(X_full, idx_tr, patch_size)
    X_te = extract_patches_by_coords(X_full, idx_te, patch_size)
    X_va = extract_patches_by_coords(X_full, idx_val, patch_size)

    # 归一化
    scaler = PerBandNormalizer(); scaler.fit(X_tr)
    X_tr = scaler.transform(X_tr); X_te = scaler.transform(X_te); X_va = scaler.transform(X_va)

    to_chw = lambda a: a.transpose(0,3,1,2)[...,None].transpose(0,4,1,2,3)
    X_tr, X_te, X_va = map(to_chw, (X_tr, X_te, X_va))
    print(f'X_train shape{X_tr.shape}')
    print(f'X_test shape{X_te.shape}')
    print(f'X_va shape{X_va.shape}')

    train_loader = torch.utils.data.DataLoader(
        HSI_DS(X_tr, y_tr, augment=True), batch_size=batch_size,
        shuffle=True, num_workers=4)
    val_loader = torch.utils.data.DataLoader(
        HSI_DS(X_va, y_val, augment=False), batch_size=batch_size,
        shuffle=False, num_workers=4)
    test_loader = torch.utils.data.DataLoader(
        HSI_DS(X_te, y_te, augment=False), batch_size=batch_size,
        shuffle=False, num_workers=4)
    return train_loader, val_loader, test_loader, y_full



class HSI_DS(torch.utils.data.Dataset):

    def __init__(self, Xtrain, ytrain, augment=False):

        self.len = Xtrain.shape[0]
        self.x_data = torch.FloatTensor(Xtrain)
        self.y_data = torch.LongTensor(ytrain)
        self.augment = augment  # 是否使用数据增强
       

    def __getitem__(self, index):

        x, y = self.x_data[index], self.y_data[index]
        if self.augment:
            if torch.rand(1) > 0.5:
                x = torch.flip(x, dims=[-1])

            if torch.rand(1) > 0.5:
                x = torch.flip(x, dims=[-2])

            k = random.randint(0, 3)
            x = torch.rot90(x, k, dims=[-2, -1])
          
            if torch.rand(1) > 0.5:
                noise = torch.clamp(torch.randn_like(x) * 0.01, -0.03, 0.03)
                x = torch.clamp(x + noise, 0.0, 1.0) 
        return x , y

    def __len__(self):

      
        return self.len


