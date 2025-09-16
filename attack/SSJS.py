import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class HSIAttack(nn.Module):
    """
    在空间维采用 高斯平滑卷积；
    在光谱维采用多尺度光谱平滑；
    """
    def __init__(
        self,
        source_model: nn.Module,
        device: torch.device,
        eps: float = 0.03,        # 扰动幅度
        iterations: int = 10,     # 迭代步数
        ensemble_N: int = 10,     # 随机掩码的数量
        momentum: float = 1.0,    # 动量
        drop_prob: float = 0.01,   # 掩码丢弃概率
        seed: int = 0,
        kernel_size: int = 3,     
        sigma: float = 1.0,       
        spectral_scales: List[int] = [1, 3, 5],  # 光谱平滑多尺度卷积核大小
        spectral_sigma: float = 1.0,  # 光谱平滑高斯核标准差
        scale_weights: List[float] = [0.2,0.3,0.5],  # 每个尺度的权重
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)

        self.f = source_model.eval().to(device)
        self.device = device
        self.eps = eps
        self.T = iterations
        self.N = ensemble_N
        self.mu = momentum
        self.pd = drop_prob

        # ------------------ 空间高斯核 ------------------ #
        kernel = self._gaussian_kernel_2d(kernel_size, sigma)          # [ks, ks]
        kernel = kernel.to(device).unsqueeze(0).unsqueeze(0)           # [1,1,ks,ks]
        self.register_buffer("_ti_kernel", kernel)

        # ------------------ 多尺度光谱高斯核 ------------------ #
        self.spectral_scales = spectral_scales
        if scale_weights is None:
            # 默认均匀加权
            self.scale_weights = [1.0 / len(spectral_scales)] * len(spectral_scales)
        else:
            self.scale_weights = [w / sum(scale_weights) for w in scale_weights]
        self.spectral_kernels = nn.ModuleList()
        for ks in spectral_scales:
            k1d = self._gaussian_kernel_1d(ks, spectral_sigma).to(device)  # [ks]
            k1d = k1d.view(1, 1, -1, 1)  # 形状 [1, 1, ks, 1] 适用于光谱卷积
            self.spectral_kernels.append(nn.Conv2d(1, 1, (ks, 1), padding=(ks // 2, 0), bias=False))
            self.spectral_kernels[-1].weight.data = k1d
            self.spectral_kernels[-1].weight.requires_grad = False

    # ------------------ 高斯核生成函数 ------------------ #
    @staticmethod
    def _gaussian_kernel_2d(ks: int, sigma: float) -> torch.Tensor:
        ax = torch.arange(ks) - ks // 2
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        kernel /= kernel.sum()
        return kernel

    @staticmethod
    def _gaussian_kernel_1d(ks: int, sigma: float) -> torch.Tensor:
        ax = torch.arange(ks) - ks // 2
        kernel = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
        kernel /= kernel.sum()
        return kernel

    # ------------------ 空间梯度平滑 ------------------ #
    def _ti_smooth(self, g: torch.Tensor) -> torch.Tensor:
        B, C, H, W = g.shape
        g = g.reshape(B * C, 1, H, W)
        g = F.conv2d(g, self._ti_kernel, padding=self._ti_kernel.shape[-1] // 2)
        return g.reshape(B, C, H, W)

    # ------------------ 多尺度光谱平滑 ------------------ #
    def _spectral_multiscale(self, x: torch.Tensor) -> torch.Tensor:
        """
        对输入 x 在光谱维做多尺度高斯平滑。
        输入: [B, C, H, W]
        输出: 同尺寸平滑后张量
        """
        B, C, H, W = x.shape
        # 将光谱维作为卷积的高度，空间展平到宽度
        x_reshaped = x.permute(0, 2, 3, 1).contiguous().view(-1, 1, C, 1)  # [B*H*W, 1, C, 1]
        smooth_results = []
        for weight, conv in zip(self.scale_weights, self.spectral_kernels):
            smooth_results.append(weight * conv(x_reshaped))
        smoothed = sum(smooth_results)  # [B*H*W, 1, C, 1]
        smoothed = smoothed.view(B, H, W, C).permute(0, 3, 1, 2)  # [B, C, H, W]
        return smoothed

    # ------------------ 随机掩码梯度聚合 ------------------ #
    def _random_masks(self, B: int, C: int, H: int, W: int) -> List[torch.Tensor]:
        return [
            (torch.rand(B, C, H, W, device=self.device) > self.pd).float().unsqueeze(1)
            for _ in range(self.N)
        ]

    def _aggregate_grad(self, adv: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        B, _, C, H, W = adv.shape
        total = torch.zeros_like(adv)
        for m in self._random_masks(B, C, H, W):
            masked = (adv * m).detach().requires_grad_(True)
            self.f.zero_grad(set_to_none=True)
            logits = self.f(masked)
            F.cross_entropy(logits, labels).backward()
            total += masked.grad.detach()
        return total.div(self.N)

    
        # ------------------ 主攻击流程 ------------------ #
    def forward(self, imgs: torch.Tensor, labels: torch.Tensor, fusion_alpha: float=0.3) -> torch.Tensor:
        """
        fusion_alpha ∈ [0,1]: 在空间梯度和平谱梯度融合时的权重
        """
        imgs, labels = imgs.to(self.device), labels.to(self.device)
        B, _, C, H, W = imgs.shape
        step = self.eps / self.T

        orig = imgs.squeeze(1).clone()  # [B, C, H, W]
        adv = orig.clone().detach().requires_grad_(True)
        v = torch.zeros_like(adv)

        for _ in range(self.T):

            # (1) 随机掩码求梯度（原始梯度，不带平滑）
            raw_grad = self._aggregate_grad(adv.unsqueeze(1), labels).squeeze(1)  # [B,C,H,W]

            # (2) 分支计算
            grad_space = self._ti_smooth(raw_grad)          # 空间平滑梯度
            grad_spec  = self._spectral_multiscale(raw_grad) # 光谱平滑梯度

            # # (3) 融合
            grad = fusion_alpha * grad_space + (1 - fusion_alpha) * grad_spec

            norm = grad.abs().reshape(B, -1).mean(dim=1, keepdim=True).reshape(B,1,1,1) + 1e-8
            v = self.mu * v + grad / norm

           
            perturb = step * v.sign()
            adv = adv + perturb
            adv = torch.max(torch.min(adv, orig + self.eps), orig - self.eps)
            adv = adv.clamp(0.0, 1.0).detach().requires_grad_(True)

        return adv.unsqueeze(1)

