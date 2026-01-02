
import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .utils import rle_decode
from .config import Config


class BuildingDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None, mode='train'):
        # 读取 RLE 标注或提交示例文件；此处不带表头，因此 header=None
        self.df = pd.read_csv(csv_file, sep='\t', header=None)

        # 按模式为 DataFrame 指定列名（训练 / 验证 / 测试统一为 name, mask）
        if mode in ['train', 'val']:
            self.df.columns = ['name', 'mask']
        else:
            self.df.columns = ['name', 'mask']

        # 根据任务类型判断是否启用调试模式（仅使用少量样本）
        is_debug = False
        if mode == 'train' and Config.DEBUG_TRAIN:
            is_debug = True
        elif mode == 'test' and Config.DEBUG_PREDICT:
            is_debug = True

        if is_debug:
            self.df = self.df.iloc[:Config.DEBUG_SAMPLE_SIZE]
            print(f"DEBUG MODE: Using only {len(self.df)} samples for {mode}")

        self.root_dir = root_dir
        self.transform = transform  # 预留给外部自定义增强（当前未使用）
        self.mode = mode

    @staticmethod
    def _apply_random_scale(image, mask):
        """对图像和掩码进行随机缩放，并通过裁剪 / 补边恢复到固定尺寸。"""
        size = Config.IMAGE_SIZE
        scale = np.random.uniform(Config.AUG_SCALE_MIN, Config.AUG_SCALE_MAX)
        if abs(scale - 1.0) < 1e-2:
            return image, mask

        # 先按比例缩放到 scaled_size，再做随机裁剪或镜像补边
        scaled_size = max(1, int(size * scale))
        image_scaled = cv2.resize(image, (scaled_size, scaled_size))
        mask_scaled = cv2.resize(mask, (scaled_size, scaled_size), interpolation=cv2.INTER_NEAREST)

        if scale > 1.0:
            # 放大后随机裁剪回原始尺寸
            max_offset = scaled_size - size
            top = np.random.randint(0, max_offset + 1)
            left = np.random.randint(0, max_offset + 1)
            image_scaled = image_scaled[top:top + size, left:left + size]
            mask_scaled = mask_scaled[top:top + size, left:left + size]
        else:
            # 缩小后采用镜像填充的方式补边
            pad_total = size - scaled_size
            top = np.random.randint(0, pad_total + 1)
            left = np.random.randint(0, pad_total + 1)
            bottom = pad_total - top
            right = pad_total - left
            image_scaled = cv2.copyMakeBorder(
                image_scaled, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101
            )
            mask_scaled = cv2.copyMakeBorder(
                mask_scaled, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101
            )

        return image_scaled, mask_scaled

    @staticmethod
    def _apply_color_jitter(image):
        """在 HSV 空间进行随机色调 / 饱和度 / 亮度扰动。"""
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        hue_shift = np.random.uniform(-15, 15)  # 增强色调扰动范围
        sat_scale = np.random.uniform(0.8, 1.2)  # 增强饱和度扰动范围
        val_scale = np.random.uniform(0.8, 1.2)  # 增强亮度扰动范围
        val_shift = np.random.uniform(-15, 15)  # 增强亮度偏移范围

        hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * sat_scale, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * val_scale + val_shift, 0, 255)

        jittered = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return jittered

    @staticmethod
    def _apply_mixup(image1, mask1, image2, mask2, alpha=0.4):
        """MixUp增强：混合两张图像和对应的掩码。"""
        lam = np.random.beta(alpha, alpha)
        mixed_image = lam * image1.astype(np.float32) + (1 - lam) * image2.astype(np.float32)
        mixed_mask = lam * mask1.astype(np.float32) + (1 - lam) * mask2.astype(np.float32)
        return mixed_image.astype(np.uint8), mixed_mask.astype(np.float32)

    @staticmethod
    def _apply_cutmix(image1, mask1, image2, mask2, alpha=1.0):
        """CutMix增强：将一张图像的部分区域替换为另一张图像。"""
        lam = np.random.beta(alpha, alpha)
        h, w = image1.shape[:2]
        
        # 随机生成裁剪框
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)
        
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)
        
        # 混合图像和掩码
        mixed_image = image1.copy()
        mixed_mask = mask1.copy()
        mixed_image[bby1:bby2, bbx1:bbx2] = image2[bby1:bby2, bbx1:bbx2]
        mixed_mask[bby1:bby2, bbx1:bbx2] = mask2[bby1:bby2, bbx1:bbx2]
        
        # 调整lambda以反映实际混合比例
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
        return mixed_image, mixed_mask

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 根据索引读取图像名称与路径
        img_name = self.df.iloc[idx]['name']
        img_path = os.path.join(self.root_dir, img_name)

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        # BGR 转 RGB，统一颜色通道顺序
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 将原图缩放到统一尺寸（训练与推理保持一致）
        image = cv2.resize(image, (Config.IMAGE_SIZE, Config.IMAGE_SIZE))

        if self.mode in ['train', 'val']:
            # 训练 / 验证模式需要解码 RLE 掩码
            mask_rle = self.df.iloc[idx]['mask']
            if not isinstance(mask_rle, str):
                mask_rle = ""
            mask = rle_decode(mask_rle)
            mask = cv2.resize(mask, (Config.IMAGE_SIZE, Config.IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)

            if self.mode == 'train':
                # 基础几何增强：随机水平翻转
                if np.random.rand() > 0.5:
                    image = cv2.flip(image, 1)
                    mask = cv2.flip(mask, 1)

                # 随机垂直翻转
                if np.random.rand() > 0.5:
                    image = cv2.flip(image, 0)
                    mask = cv2.flip(mask, 0)

                # 随机 90 度旋转（0, 90, 180, 270）
                k = np.random.randint(0, 4)
                if k > 0:
                    image = np.rot90(image, k).copy()
                    mask = np.rot90(mask, k).copy()

                # 复杂增强流水线：缩放 + 颜色扰动 + 模糊 + 噪声
                if Config.AUGMENTATION and np.random.rand() < Config.AUGMENT_PROB:
                    image, mask = self._apply_random_scale(image, mask)

                    if np.random.rand() < Config.AUG_COLOR_PROB:
                        image = self._apply_color_jitter(image)

                    if np.random.rand() < Config.AUG_BLUR_PROB:
                        kernel_size = np.random.choice([3, 5])
                        image = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

                    # 以一定概率添加高斯噪声，增强鲁棒性
                    if np.random.rand() < 0.3:
                        noise = np.random.normal(0, 8, image.shape).astype(np.float32)
                        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

            # 像素归一化到 [0,1]，并将通道维从 HWC 转为 CHW
            image = image.astype(np.float32) / 255.0
            image = image.transpose(2, 0, 1)  # HWC -> CHW
            image = torch.from_numpy(image)

            # 掩码转为 float32，并增加通道维度 (1, H, W)
            mask = mask.astype(np.float32)
            mask = torch.from_numpy(mask).unsqueeze(0)  # Add channel dim

            return image, mask

        else:
            # 测试模式仅返回图像张量与文件名
            image = image.astype(np.float32) / 255.0
            image = image.transpose(2, 0, 1)
            image = torch.from_numpy(image)

            return image, img_name
