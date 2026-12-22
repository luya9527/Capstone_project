import os
import cv2
import numpy as np
from tqdm import tqdm

def compute_mean_brightness(img_root, extensions=('.jpg', '.jpeg', '.png')):
    """
    计算图像文件夹中所有图像的平均灰度值（每个文件只计数一次）
    """
    # 收集所有文件，并过滤出图片扩展名（不区分大小写）
    image_paths = []
    for file_name in os.listdir(img_root):
        # 获取文件扩展名并转为小写
        ext = os.path.splitext(file_name)[1].lower()
        if ext in extensions:
            image_paths.append(os.path.join(img_root, file_name))
    
    if not image_paths:
        raise ValueError(f"在 {img_root} 中未找到图像（支持的扩展名：{extensions}）")
    
    total = 0.0
    count = 0
    for path in tqdm(image_paths, desc="计算平均亮度"):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            total += img.mean()
            count += 1
        else:
            print(f"警告：无法读取图像 {path}，已跳过")
    
    if count == 0:
        raise ValueError("没有有效的图像")
    
    mean_brightness = total / count
    print(f"数据集平均亮度 = {mean_brightness:.2f}（基于 {count} 张有效图像）")
    return mean_brightness

if __name__ == "__main__":
    import glob  # 虽然未使用，但保留以防需要
    # 替换为你的训练图像根目录
    train_img_root = "F:\\PythonProject\\Capstone_project\\fundus_classifier\\EDDFS\\OriginalImages"
    mean_val = compute_mean_brightness(train_img_root)
    print(f"建议在 config.py 中设置 MEAN_BRIGHTNESS = {mean_val:.2f}")