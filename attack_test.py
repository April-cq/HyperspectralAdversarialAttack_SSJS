
import torch
import numpy as np
import random
import time
import argparse
from attack.SSJS import HSIAttack
from model_loader import load_model
from datasets import loaddata


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="HSI Transferable Adversarial Attack")
    parser.add_argument('--dataset', type=str, default='HU', help='Dataset name')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--source_model', type=str, default='HiT', help='Source (white-box) model name')
    parser.add_argument('--black_model', type=str, default='spectralFormer', help='Target (black-box) model name')
    parser.add_argument('--eps', type=float, default=0.03, help='Attack perturbation budget')
    parser.add_argument('--iterations', type=int, default=10, help='Attack iterations')
    parser.add_argument('--ensemble_N', type=int, default=10, help='Ensemble size')
    parser.add_argument('--momentum', type=float, default=1.0, help='Momentum factor')
    parser.add_argument('--drop_prob', type=float, default=0.01, help='Dropout probability for attack')
    parser.add_argument('--seed', type=int, default=120, help='Random seed')
    parser.add_argument('--kernel_size', type=int, default=3, help='Kernel size for attack smoothing')

    args = parser.parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据
    _, _, test_loader, _ = loaddata.create_srcdata_loader(
        args.dataset, batch_size=args.batch_size
    )

    # 加载模型
    source_model = load_model(args.source_model, args.dataset, device, is_train=False)
    black_model = load_model(args.black_model, args.dataset, device, is_train=False)

    test_sample_count = len(test_loader.dataset)
    success_transfer = 0
    source_correct = 0
    black_correct = 0
    whitebox_success = 0

    # 初始化攻击器
    attacker = HSIAttack(
        source_model,
        device=device,
        eps=args.eps,
        iterations=args.iterations,
        ensemble_N=args.ensemble_N,
        momentum=args.momentum,
        drop_prob=args.drop_prob,
        seed=args.seed,
        kernel_size=args.kernel_size,
    )

    y_pred, y_true = [], []
    start_time = time.time()

    for batch_idx, (datas, labels) in enumerate(test_loader):
        print(f"Processing batch {batch_idx}/{len(test_loader)}")
        datas = datas.to(device)
        labels = labels.to(device)

        # 原始预测
        with torch.no_grad():
            source_outputs = source_model(datas)
            source_preds = source_outputs.argmax(dim=1)

        # 生成对抗样本
        with torch.enable_grad():
            adversarial_samples = attacker(datas, labels)
            print("L∞ delta:", (adversarial_samples - datas).abs().max().item())

        # 黑盒模型原始预测
        with torch.no_grad():
            blackcorrect_outputs = black_model(datas)
            blackcorrect_preds = blackcorrect_outputs.argmax(dim=1)

        # 白盒模型对抗预测
        with torch.no_grad():
            source_adv_outputs = source_model(adversarial_samples)
            source_adv_preds = source_adv_outputs.argmax(dim=1)

        # 黑盒模型对抗预测
        with torch.no_grad():
            black_outputs = black_model(adversarial_samples)
            black_preds = black_outputs.argmax(dim=1)

        # 统计指标
        for i in range(len(labels)):
            if blackcorrect_preds[i] == labels[i]:
                black_correct += 1

            if source_preds[i] == labels[i]:
                source_correct += 1
                if source_adv_preds[i] != labels[i]:
                    whitebox_success += 1
                    if black_preds[i] != labels[i]:
                        success_transfer += 1

        y_pred.extend(black_preds.cpu().numpy())
        y_true.extend(labels.cpu().numpy())

    # 输出结果
    if source_correct > 0:
        whitebox_success_rate = whitebox_success / source_correct * 100
        transfer_attack_success_rate = success_transfer / source_correct * 100

        print(f"\n=== 攻击成功率统计 ===")
        print(f"源模型：{args.source_model}")
        print(f"黑盒模型：{args.black_model}")
        print(f"源模型对原始样本的准确率: {source_correct / test_sample_count * 100:.2f}%")
        print(f"黑盒模型对原始样本的准确率: {black_correct / test_sample_count * 100:.2f}%")
        print(f"白盒攻击成功率: {whitebox_success_rate:.2f}%")
        print(f"黑盒迁移攻击成功率: {transfer_attack_success_rate:.2f}%")
        print(f"白盒攻击成功样本数: {whitebox_success}/{source_correct}")
        print(f"迁移攻击成功样本数: {success_transfer}/{source_correct}")
    else:
        print("未找到源模型正确分类的样本，无法计算攻击成功率。")

    elapsed = time.time() - start_time
    print(f"\n=== 总运行时间: {elapsed:.2f} 秒 ===")


if __name__ == '__main__':
    main()
