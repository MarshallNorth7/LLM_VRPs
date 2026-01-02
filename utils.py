import numpy as np
import torch
import torch.nn as nn


def rle_encode(mask: np.ndarray) -> str:
    """
    将二值掩码矩阵编码为 RLE 字符串（列优先展开），用于生成提交文件。
    mask: 0/1 的二维数组，1 代表建筑物区域。
    """
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def rle_decode(mask_rle: str, shape=(512, 512)) -> np.ndarray:
    """
    将 RLE 字符串解码为二值掩码矩阵，默认输出尺寸为 512x512。
    空字符串或非法输入将返回全零掩码。
    """
    if not isinstance(mask_rle, str) or mask_rle.strip() == "":
        return np.zeros(shape, dtype=np.uint8)

    s = mask_rle.strip().split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0::2], s[1::2])]
    starts -= 1
    ends = starts + lengths
    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    return img.reshape(shape, order="F")


def dice_coeff(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    计算预测与标签之间的 Dice 系数，返回 Python float。
    pred 与 target 应为同形状的 0/1 张量或概率二值化结果。
    """
    eps = 1e-7
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    dice = (2.0 * intersection + eps) / (union + eps)
    return dice.item()


class DiceLoss(nn.Module):
    """基于 Dice 系数的损失函数，常用于前景 / 背景极不平衡的分割任务。"""

    def __init__(self):
        super().__init__()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
        # 先通过 sigmoid 得到概率，再展开为一维向量计算 Dice
        probs = torch.sigmoid(inputs)
        probs = probs.view(-1)
        targets = targets.view(-1)
        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + smooth) / (probs.sum() + targets.sum() + smooth)
        return 1 - dice


class FocalLoss(nn.Module):
    """
    Focal Loss：解决类别不平衡问题，关注困难样本。
    alpha: 平衡因子，gamma: 聚焦参数（越大越关注困难样本）
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(inputs)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = probs_flat * targets_flat + (1 - probs_flat) * (1 - targets_flat)
        focal_weight = (self.alpha * (1 - p_t) ** self.gamma)
        focal_loss = focal_weight.view(-1) * bce_loss.view(-1)
        return focal_loss.mean()


class TverskyLoss(nn.Module):
    """
    Tversky Loss：Dice Loss的泛化版本，可调整假阳性/假阴性的权重。
    alpha: 控制假阴性的权重（越大越关注召回率）
    """
    def __init__(self, alpha=0.7, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.smooth = smooth

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(inputs)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        tp = (probs_flat * targets_flat).sum()
        fp = (probs_flat * (1 - targets_flat)).sum()
        fn = ((1 - probs_flat) * targets_flat).sum()
        
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + (1 - self.alpha) * fp + self.smooth)
        return 1 - tversky


class CombinedLoss(nn.Module):
    """
    BCEWithLogitsLoss 与 DiceLoss 的加权组合损失。
    支持Focal Loss和Tversky Loss选项。
    bce_weight 控制 BCE/Focal 与 Dice/Tversky 的相对权重。
    """

    def __init__(self, bce_weight: float = 0.8, use_focal=False, focal_alpha=0.25, focal_gamma=2.0,
                 use_tversky=False, tversky_alpha=0.7, label_smoothing=0.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.label_smoothing = label_smoothing
        
        if use_focal:
            self.bce = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.bce = nn.BCEWithLogitsLoss()
        
        if use_tversky:
            self.dice = TverskyLoss(alpha=tversky_alpha)
        else:
            self.dice = DiceLoss()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # 标签平滑
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        bce = self.bce(inputs, targets)
        dice = self.dice(inputs, targets)
        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice
