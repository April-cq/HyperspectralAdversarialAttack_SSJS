import torch
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
from operator import truediv
import numpy as np

def evaluate_adversarial_samples(model, adversarial_samples, true_labels):
    """
    对对抗样本进行评估，计算各种评估指标。

    参数:
    model (torch.nn.Module): 源分类模型
    adversarial_samples (torch.Tensor): 对抗样本
    true_labels (np.ndarray): 真实标签
    """
    device = next(model.parameters()).device
    # 确保 adversarial_samples 的形状是 [batch_size, 1, depth, height, width]
    if len(adversarial_samples.shape) == 4:
        # 如果形状是 [batch_size, depth, height, width]，则增加一个通道维度
        adversarial_samples = adversarial_samples.unsqueeze(1)
    adversarial_samples = adversarial_samples.to(device)
    # 将 NumPy 数组转换为 PyTorch 张量
    true_labels = torch.from_numpy(true_labels).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(adversarial_samples)
        _, predicted = torch.max(outputs.data, 1)

    # 将预测结果和真实标签转移到CPU上，以便使用sklearn的函数
    predicted = predicted.cpu().numpy()
    true_labels = true_labels.cpu().numpy()

    # 计算评估指标
    classification, oa, confusion, each_acc, aa, kappa = acc_reports(true_labels, predicted)

    # 打印评估结果
    print("\nClassification Report:")
    print(classification)
    print(f"Overall Accuracy (OA): {oa:.2f}%")
    print(f"Average Accuracy (AA): {aa:.2f}%")
    print(f"Kappa Coefficient: {kappa:.2f}%")
    print("Confusion Matrix:")
    print(confusion)
    print("Each Class Accuracy:")
    print(each_acc)
    


def acc_reports(y_test, y_pred_test):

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
    
    classification = classification_report(y_test, y_pred_test, digits=4, target_names=target_names)
    oa = accuracy_score(y_test, y_pred_test)
    confusion = confusion_matrix(y_test, y_pred_test)
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(y_test, y_pred_test)

    return classification, oa * 100, confusion, each_acc * 100, aa * 100, kappa * 100


def AA_andEachClassAccuracy(confusion_matrix):

    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc