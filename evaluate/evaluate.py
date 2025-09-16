import numpy as np
import torch
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
from operator import truediv
from model_params import SSFTTnet
from datasets.loaddata_demo import *
# from IP_train import *
# from cq_HSIproject.datasets.load_data import *


# 设备配置（需与训练时一致）
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_trained_model(model_path):
    """加载预训练模型[1](@ref)"""
    # 初始化网络结构
    model = SSFTTnet.SSFTTnet().to(device)
    # 加载模型参数
    model.load_state_dict(torch.load(model_path))
    model.eval()  # 设置为评估模式[1,5](@ref)
    return model

def evaluate_model(model, test_loader):
    """模型性能评估[3,8](@ref)"""
    y_pred, y_true = [], []
    with torch.no_grad():  # 禁用梯度计算加速推理[1](@ref)
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())
    return np.array(y_pred), np.array(y_true)

def generate_metrics(y_true, y_pred):
    """生成完整评估指标[6,8](@ref)"""
    # 基础指标计算
    oa = accuracy_score(y_true, y_pred)
    confusion = confusion_matrix(y_true, y_pred)
    
    # 各类别准确率计算
    cls_acc, aa = AA_andEachClassAccuracy(confusion)
    
    # 分类报告（包含precision/recall/f1-score）
    # IN
    # target_names = ['Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn', 'Grass-pasture', 'Grass-trees', 'Grass-pasture-mowed',
    #                 'Hay-windrowed', 'Oats', 'Soybean-notill', 'Soybean-mintill',
    #                 'Soybean-clean', 'Wheat', 'Woods', 'Buildings-Grass-Trees-Drives',
    #                 'Stone-Steel-Towers']

    #PU
    # target_names=["Asphalt",
    #         "Meadows",
    #         "Gravel",
    #         "Trees",
    #         "Painted metal sheets",
    #         "Bare Soil",
    #         "Bitumen",
    #         "Self-Blocking Bricks",
    #         "Shadows",]

    #Sa
    # target_names=["Brocoli_green_weeds_1",
    #         "Brocoli_green_weeds_2",
    #         "Fallow",
    #         "Fallow_rough_plow",
    #         "Fallow_smooth",
    #         "Stubble",
    #         "Celery",
    #         "Grapes_untrained",
    #         "Soil_vinyard_develop",
    #         "Corn_senesced_green_weeds",
    #         "Lettuce_romaine_4wk",
    #         "Lettuce_romaine_5wk",
    #         "Lettuce_romaine_6wk",
    #         "Lettuce_romaine_7wk",
    #         "Vinyard_untrained",
    #         "Vinyard_vertical_trellis",]

    #HU
    target_names=["Healthy grass","Stressed grass","Synthetic grass","Evergreen trees","Deciduous trees","Soil","Water",
                  "Residential buildings","Non-residential buildings","Roads","Sidewalks","Crosswalks","Major thoroughfares","Highways",
                  "Railways","Paved parking lots","Unpaved parking lots","Cars","Trains","Stadium seats"]

    cls_report = classification_report(y_true, y_pred, 
                                      target_names=target_names,
                                      digits=4)
    
    # Kappa系数
    kappa = cohen_kappa_score(y_true, y_pred)
    
    return {
        "Overall Accuracy": oa * 100,
        "Average Accuracy": aa * 100,
        "Kappa Coefficient": kappa * 100,
        "Classwise Accuracy": dict(zip(target_names, cls_acc)),
        "Confusion Matrix": confusion,
        "Classification Report": cls_report
    }

def AA_andEachClassAccuracy(confusion_matrix):

    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc

def model_test(model,device,data_loader,y_all):
    # # 数据加载（复用原create_data_loader）
    # _, _, all_data_loader, _ = create_data_loader()
    
    # # 模型加载
    # model = load_trained_model("/opt/data/private/CQ/HSI_SSFTT-main/HSI_SSFTT-main/cls_SSFTT_IP/cls_params/new_SSFTTnet_params.pth")
    
    # 执行评估
    y_pred, y_true = evaluate_model(model, data_loader)
    
    # 生成评估报告
    metrics = generate_metrics(y_true, y_pred)
    
    # 打印关键指标
    print(f"Overall Accuracy: {metrics['Overall Accuracy']:.2f}%")
    print(f"Average Accuracy: {metrics['Average Accuracy']:.2f}%")
    print(f"Kappa Coefficient: {metrics['Kappa Coefficient']:.2f}%")
    print("\nClassification Report:\n", metrics['Classification Report'])

    get_cls_map.get_cls_map(model, device, data_loader, y_all)
    
    # 保存完整报告（可选）
    with open("/opt/data/private/CQ/cq_HSIproject/performance_report.txt", "w") as f:
        f.write(str(metrics))

