import copy
import os
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from operator import truediv
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
import time
import argparse
from datasets.loaddata import create_srcdata_loader
from model_params import SSFTTnet


# 固定随机种子
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def validate(net, device, val_loader, criterion):
    net.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    acc = 100. * correct / total
    return val_loss / len(val_loader), acc


def train(train_loader, val_loader, epochs, lr, weight_decay, step_size, gamma, checkpoint_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化模型
    net = SSFTTnet.SSFTTnet(num_classes=16).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    best_acc = 0.0
    best_model_wts = copy.deepcopy(net.state_dict())
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 训练循环
    for epoch in range(epochs):
        net.train()
        total_loss = 0
        for i, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            outputs = net(data)
            loss = criterion(outputs, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        # 验证
        val_loss, val_acc = validate(net, device, val_loader, criterion)
        if val_acc > best_acc:
            print(f"New best model! Val Acc: {val_acc:.2f}% (Previous: {best_acc:.2f}%)")
            best_acc = val_acc
            best_model_wts = copy.deepcopy(net.state_dict())
            torch.save(net.state_dict(), os.path.join(checkpoint_dir, "bestmodel.pth"))

        print(f'Epoch {epoch + 1}/{epochs} | '
              f'Train Loss: {total_loss / (i + 1):.4f} | '
              f'Val Loss: {val_loss:.4f} | '
              f'Val Acc: {val_acc:.2f}%')

        scheduler.step()

    print('Finished Training')
    net.load_state_dict(best_model_wts)
    return net, device


def test(device, net, test_loader):
    net.eval()
    y_pred_test, y_test = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = net(inputs)
            outputs = torch.argmax(outputs, dim=1).cpu().numpy().tolist()
            labels = labels.cpu().numpy().tolist()
            y_pred_test.extend(outputs)
            y_test.extend(labels)

    return np.array(y_pred_test), np.array(y_test)


def acc_reports(y_test, y_pred_test):
    target_names = [
        'Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn',
        'Grass-pasture', 'Grass-trees', 'Grass-pasture-mowed',
        'Hay-windrowed', 'Oats', 'Soybean-notill', 'Soybean-mintill',
        'Soybean-clean', 'Wheat', 'Woods',
        'Buildings-Grass-Trees-Drives', 'Stone-Steel-Towers'
    ]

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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="HSI Training")
    parser.add_argument('--dataset', type=str, default='IN', help='Dataset name')
    parser.add_argument('--patch_size', type=int, default=15, help='Patch size for dataset')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0001, help='Weight decay')
    parser.add_argument('--step_size', type=int, default=50, help='Scheduler step size')
    parser.add_argument('--gamma', type=float, default=0.9, help='Scheduler gamma')
    parser.add_argument('--checkpoint_dir', type=str, help='Directory to save model checkpoints')
    parser.add_argument('--result_file', type=str, help='Path to save results')
    parser.add_argument('--seed', type=int, default=120, help='Random seed')

    args = parser.parse_args()

    set_seed(args.seed)

    # 数据加载
    train_loader, val_loader, test_loader, gt_full = create_srcdata_loader(
        args.dataset, patch_size=args.patch_size, batch_size=args.batch_size
    )

    tic1 = time.perf_counter()
    net, device = train(train_loader, val_loader, epochs=args.epochs,
                        lr=args.lr, weight_decay=args.weight_decay,
                        step_size=args.step_size, gamma=args.gamma,
                        checkpoint_dir=args.checkpoint_dir)
    toc1 = time.perf_counter()
    tic2 = time.perf_counter()
    y_pred_test, y_test = test(device, net, test_loader)
    toc2 = time.perf_counter()
    classification, oa, confusion, each_acc, aa, kappa = acc_reports(y_test, y_pred_test)
    Training_Time = toc1 - tic1
    Test_time = toc2 - tic2

    os.makedirs(os.path.dirname(args.result_file), exist_ok=True)
    with open(args.result_file, 'w') as x_file:
        x_file.write('{} Training_Time (s)\n'.format(Training_Time))
        x_file.write('{} Test_time (s)\n'.format(Test_time))
        x_file.write('{} Kappa accuracy (%)\n'.format(kappa))
        x_file.write('{} Overall accuracy (%)\n'.format(oa))
        x_file.write('{} Average accuracy (%)\n'.format(aa))
        x_file.write('{} Each accuracy (%)\n'.format(each_acc))
        x_file.write('{}\n'.format(classification))
        x_file.write('{}'.format(confusion))

    print("Results saved to", args.result_file)
