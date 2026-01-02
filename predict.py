
import os
import cv2
import torch
import pandas as pd
import numpy as np
from skimage import morphology
from torch.utils.data import DataLoader
from .dataset import BuildingDataset
from .model import UNet
from .config import Config
from .utils import rle_encode


def predict():
    # 加载可用的 K 折模型，用于集成预测
    models = []
    print("Loading models for ensemble...")

    # 依次尝试加载每一折的权重
    for fold in range(Config.FOLDS):
        fold_model_path = Config.MODEL_SAVE_PATH.replace('.pth', f'_fold{fold}.pth')
        if os.path.exists(fold_model_path):
            print(f"Loading {fold_model_path}...")
            model = UNet(n_channels=3, n_classes=1).to(Config.DEVICE)
            model.load_state_dict(torch.load(fold_model_path, map_location=Config.DEVICE))
            model.eval()
            models.append(model)
        else:
            print(f"Warning: {fold_model_path} not found. Skipping.")

    # 兼容旧版：若找不到折权重，则尝试加载单一 best_model.pth
    if not models and os.path.exists(Config.MODEL_SAVE_PATH):
        print(f"Loading legacy {Config.MODEL_SAVE_PATH}...")
        model = UNet(n_channels=3, n_classes=1).to(Config.DEVICE)
        model.load_state_dict(torch.load(Config.MODEL_SAVE_PATH, map_location=Config.DEVICE))
        model.eval()
        models.append(model)

    if not models:
        raise FileNotFoundError("No model weights found! Please train the model first.")

    print(f"Ensemble size: {len(models)} models")

    # 构建测试集 Dataset（基于官方 sample submit 的文件名顺序）
    test_dataset = BuildingDataset(
        csv_file=Config.TEST_SUBMIT_PATH,
        root_dir=Config.TEST_IMAGE_DIR,
        mode='test'
    )

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

    results = []

    print("Starting inference with Ensemble + TTA...")

    with torch.no_grad():
        for image, img_name in test_loader:
            image = image.to(Config.DEVICE)
            img_name = img_name[0]  # batch size 恒为 1，这里取出字符串

            # ensemble_output 用于累积所有模型 + TTA 的平均结果
            ensemble_output = torch.zeros((1, 1, Config.IMAGE_SIZE, Config.IMAGE_SIZE)).to(Config.DEVICE)

            for model in models:
                tta_outputs = []
                
                # 多尺度TTA
                scales = Config.TTA_SCALES if Config.USE_MULTI_SCALE_TTA else [1.0]
                
                for scale in scales:
                    # 计算缩放后的尺寸，确保是32的倍数（模型要求）
                    if scale != 1.0:
                        scaled_size = int(Config.IMAGE_SIZE * scale)
                        # 向上取整到最近的32的倍数
                        scaled_size = (scaled_size + 31) // 32 * 32
                        scaled_image = torch.nn.functional.interpolate(
                            image, size=(scaled_size, scaled_size), mode='bilinear', align_corners=False
                        )
                        need_resize_back = True
                    else:
                        scaled_image = image
                        scaled_size = Config.IMAGE_SIZE
                        need_resize_back = False
                    
                    # TTA 视角 1：原始图
                    output = torch.sigmoid(model(scaled_image))
                    if need_resize_back:
                        output = torch.nn.functional.interpolate(
                            output, size=(Config.IMAGE_SIZE, Config.IMAGE_SIZE), 
                            mode='bilinear', align_corners=False
                        )
                    tta_outputs.append(output)

                    # TTA 视角 2：水平翻转
                    image_h = torch.flip(scaled_image, [3])
                    output_h = torch.sigmoid(model(image_h))
                    output_h = torch.flip(output_h, [3])
                    if need_resize_back:
                        output_h = torch.nn.functional.interpolate(
                            output_h, size=(Config.IMAGE_SIZE, Config.IMAGE_SIZE), 
                            mode='bilinear', align_corners=False
                        )
                    tta_outputs.append(output_h)

                    # TTA 视角 3：垂直翻转
                    image_v = torch.flip(scaled_image, [2])
                    output_v = torch.sigmoid(model(image_v))
                    output_v = torch.flip(output_v, [2])
                    if need_resize_back:
                        output_v = torch.nn.functional.interpolate(
                            output_v, size=(Config.IMAGE_SIZE, Config.IMAGE_SIZE), 
                            mode='bilinear', align_corners=False
                        )
                    tta_outputs.append(output_v)

                    # TTA 视角 4：顺时针旋转 90°
                    image_r90 = torch.rot90(scaled_image, 1, [2, 3])
                    output_r90 = torch.sigmoid(model(image_r90))
                    output_r90 = torch.rot90(output_r90, -1, [2, 3])
                    if need_resize_back:
                        output_r90 = torch.nn.functional.interpolate(
                            output_r90, size=(Config.IMAGE_SIZE, Config.IMAGE_SIZE), 
                            mode='bilinear', align_corners=False
                        )
                    tta_outputs.append(output_r90)
                    
                    # TTA 视角 5：旋转180度
                    image_r180 = torch.rot90(scaled_image, 2, [2, 3])
                    output_r180 = torch.sigmoid(model(image_r180))
                    output_r180 = torch.rot90(output_r180, -2, [2, 3])
                    if need_resize_back:
                        output_r180 = torch.nn.functional.interpolate(
                            output_r180, size=(Config.IMAGE_SIZE, Config.IMAGE_SIZE), 
                            mode='bilinear', align_corners=False
                        )
                    tta_outputs.append(output_r180)
                    
                    # TTA 视角 6：旋转270度
                    image_r270 = torch.rot90(scaled_image, 3, [2, 3])
                    output_r270 = torch.sigmoid(model(image_r270))
                    output_r270 = torch.rot90(output_r270, -3, [2, 3])
                    if need_resize_back:
                        output_r270 = torch.nn.functional.interpolate(
                            output_r270, size=(Config.IMAGE_SIZE, Config.IMAGE_SIZE), 
                            mode='bilinear', align_corners=False
                        )
                    tta_outputs.append(output_r270)

                # 对所有TTA视角结果取平均
                model_output = torch.stack(tta_outputs).mean(dim=0)
                ensemble_output += model_output

            # 所有模型结果求平均，得到最终概率图
            ensemble_output /= len(models)

            # 转为 numpy，取出单通道概率图
            prob_map = ensemble_output.cpu().numpy()[0, 0]

            # 读取原始图像尺寸，用于恢复分辨率
            original_img_path = os.path.join(Config.TEST_IMAGE_DIR, img_name)
            original_img = cv2.imread(original_img_path)
            h, w = original_img.shape[:2]

            # 如当前概率图尺寸与原图不一致，则使用双线性插值缩放回去
            if prob_map.shape != (h, w):
                prob_map = cv2.resize(prob_map, (w, h), interpolation=cv2.INTER_LINEAR)

            # 概率阈值分割，得到二值掩码
            pred_mask = (prob_map > Config.PREDICTION_THRESHOLD).astype(bool)

            # 形态学后处理：去除小连通域 + 填充小孔洞（仅在阈值大于0时执行）
            if Config.MIN_SIZE > 0:
                pred_mask = morphology.remove_small_objects(pred_mask, min_size=Config.MIN_SIZE)
            if Config.AREA_THRESHOLD > 0:
                pred_mask = morphology.remove_small_holes(pred_mask, area_threshold=Config.AREA_THRESHOLD)

            pred_mask = pred_mask.astype(np.uint8)

            # 理论上此时尺寸应已与原图一致，此处再次兜底检查
            if pred_mask.shape != (h, w):
                pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)

            # 将二值掩码编码为 RLE 字符串
            rle = rle_encode(pred_mask)
            results.append([img_name, rle])

            if len(results) % 100 == 0:
                print(f"Processed {len(results)} images")

    # 保存提交文件：无表头，制表符分隔，格式与官方示例保持一致
    submission_path = Config.SUBMISSION_PATH
    os.makedirs(os.path.dirname(submission_path), exist_ok=True)
    df = pd.DataFrame(results, columns=None)
    df.to_csv(submission_path, sep='\t', index=False, header=False)
    print(f"Submission saved to {submission_path}")


if __name__ == '__main__':
    predict()
