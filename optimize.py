import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from tqdm import tqdm
from .dataset import BuildingDataset
from .model import UNet
from .config import Config
from .utils import dice_coeff


def optimize_threshold():
    """基于 OOF（折外预测）结果搜索最佳阈值与形态学后处理参数。"""
    print("Starting Threshold Optimization using OOF (Out-Of-Fold) predictions...")

    device = Config.DEVICE
    # 使用 mode='val' 构建数据集：不开启数据增强，仅用于评估
    full_dataset = BuildingDataset(
        csv_file=Config.TRAIN_MASK_PATH,
        root_dir=Config.TRAIN_IMAGE_DIR,
        mode="val"
    )

    kfold = KFold(n_splits=Config.FOLDS, shuffle=True, random_state=Config.SEED)

    oof_preds = []
    oof_targets = []

    # 遍历所有折，收集每折验证集的预测结果与真实标签
    for fold, (train_idx, val_idx) in enumerate(kfold.split(full_dataset)):
        print(f"\nProcessing Fold {fold}/{Config.FOLDS}...")

        model_path = Config.MODEL_SAVE_PATH.replace('.pth', f'_fold{fold}.pth')
        if not os.path.exists(model_path):
            print(f"Model {model_path} not found. Skipping this fold.")
            continue

        print(f"Loading model: {model_path}")
        # 加载当前折的最佳模型权重
        model = UNet(n_channels=3, n_classes=1).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        # 构建当前折的验证集 DataLoader
        val_dataset = Subset(full_dataset, val_idx)
        val_loader = DataLoader(
            val_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
        )

        fold_preds = []
        fold_targets = []

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Fold {fold} Inference", ncols=100):
                images = images.to(device)

                # 与正式推理保持一致的 TTA 策略
                # 1. 原始图
                output = torch.sigmoid(model(images))

                # 2. 水平翻转
                images_h = torch.flip(images, [3])
                output_h = torch.sigmoid(model(images_h))
                output_h = torch.flip(output_h, [3])

                # 3. 垂直翻转
                images_v = torch.flip(images, [2])
                output_v = torch.sigmoid(model(images_v))
                output_v = torch.flip(output_v, [2])

                # 4. 旋转 90°
                images_r90 = torch.rot90(images, 1, [2, 3])
                output_r90 = torch.sigmoid(model(images_r90))
                output_r90 = torch.rot90(output_r90, -1, [2, 3])

                # 四个视角取平均，得到更稳定的概率图
                pred = (output + output_h + output_v + output_r90) / 4.0

                # 为节省显存，将 512x512 下采样到 128x128 后再做阈值搜索
                OPTIMIZE_SIZE = 128
                pred_np = pred.cpu().numpy()
                masks_np = masks.numpy()

                batch_preds_small = []
                batch_masks_small = []

                for i in range(pred_np.shape[0]):
                    p = cv2.resize(
                        pred_np[i, 0],
                        (OPTIMIZE_SIZE, OPTIMIZE_SIZE),
                        interpolation=cv2.INTER_AREA,
                    )
                    m = cv2.resize(
                        masks_np[i, 0],
                        (OPTIMIZE_SIZE, OPTIMIZE_SIZE),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    batch_preds_small.append(p)
                    batch_masks_small.append(m)

                fold_preds.append(np.array(batch_preds_small, dtype=np.float16))
                fold_targets.append(np.array(batch_masks_small, dtype=np.uint8))

        oof_preds.append(np.concatenate(fold_preds))
        oof_targets.append(np.concatenate(fold_targets))

    if not oof_preds:
        print("No models found to optimize!")
        return

    print("\nConcatenating OOF data...")
    all_preds = np.concatenate(oof_preds)
    all_targets = np.concatenate(oof_targets)

    print(f"Total samples for optimization: {len(all_preds)}")

    # 一维网格搜索概率阈值
    thresholds = np.arange(0.3, 0.7, 0.01)
    best_threshold = 0.5
    best_dice = 0.0

    print("Searching for optimal threshold...")
    for t in tqdm(thresholds, ncols=100):
        # 向量化 Dice 计算，加速阈值搜索
        pred_mask = (all_preds > t).astype(np.float32)

        intersection = np.sum(pred_mask * all_targets)
        union = np.sum(pred_mask) + np.sum(all_targets)
        dice = (2. * intersection) / (union + 1e-7)

        if dice > best_dice:
            best_dice = dice
            best_threshold = t

    print(f"\n========================================")
    print(f"Optimization Results:")
    print(f"Best Threshold: {best_threshold:.4f}")
    print(f"Best OOF Dice:  {best_dice:.4f}")
    print(f"========================================")
    print(f"Please update Config.PREDICTION_THRESHOLD in src/config.py")

    # 可选：在阈值固定的前提下，进一步搜索形态学参数（仅用子集以节省时间）
    print("\nSearching for optimal Morphology parameters (on subset)...")

    # 仅采样最多 1000 张，用于形态学参数调优
    subset_size = min(1000, len(all_preds))
    indices = np.random.choice(len(all_preds), subset_size, replace=False)
    sub_preds = all_preds[indices]
    sub_targets = all_targets[indices]

    best_min_size = 64
    best_area_threshold = 64
    best_morph_dice = 0.0

    from skimage import morphology

    # 双层网格搜索：不同的小目标面积阈值与孔洞面积阈值组合
    min_sizes = [0, 32, 64, 128]
    area_thresholds = [0, 32, 64, 128]

    for ms in min_sizes:
        for at in area_thresholds:
            # 逐样本应用形态学操作并累积 Dice
            intersection_sum = 0
            union_sum = 0

            for i in range(subset_size):
                p = (sub_preds[i] > best_threshold)
                t = sub_targets[i]

                if ms > 0:
                    p = morphology.remove_small_objects(p, min_size=ms)
                if at > 0:
                    p = morphology.remove_small_holes(p, area_threshold=at)

                intersection_sum += np.sum(p * t)
                union_sum += np.sum(p) + np.sum(t)

            dice = (2. * intersection_sum) / (union_sum + 1e-7)

            if dice > best_morph_dice:
                best_morph_dice = dice
                best_min_size = ms
                best_area_threshold = at

    print(f"\n========================================")
    print(f"Morphology Optimization Results (Subset):")
    print(f"Best Min Size: {best_min_size}")
    print(f"Best Area Threshold: {best_area_threshold}")
    print(f"Best Dice: {best_morph_dice:.4f}")
    print(f"========================================")
    print(f"Please update Config.MIN_SIZE and Config.AREA_THRESHOLD in src/config.py")


if __name__ == "__main__":
    optimize_threshold()
