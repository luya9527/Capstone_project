import cv2
import numpy as np
from PIL import Image

def preprocess_image(image_path, preprocess_type='7', mean_brightness=76.52, cliplimit=2.0, gridsize=8):
    """
    对眼底图像进行预处理
    
    Args:
        image_path: 图像路径
        preprocess_type: 预处理类型，0-7
        mean_brightness: 目标平均亮度
        cliplimit: CLAHE的clipLimit
        gridsize: CLAHE的gridSize
    
    Returns:
        预处理后的PIL图像
    """
    preprocess_dict = {
        '0': [False, False, None],
        '1': [False, False, mean_brightness],
        '2': [False, True,  None],
        '3': [False, True,  mean_brightness],
        '4': [True,  False, None],
        '5': [True,  False, mean_brightness],
        '6': [True,  True,  None],
        '7': [True,  True,  mean_brightness]
    }
    
    bgr = cv2.imread(image_path)
    if bgr is None:
        return Image.new('RGB', (448, 448), color=0)
    
    denoise, contrast, brightness = preprocess_dict[preprocess_type]
    
    if brightness is not None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        current_brightness = gray.mean()
        if current_brightness > 0:
            scale = brightness / current_brightness
            bgr = np.uint8(np.clip(bgr * scale, 0, 255))
    
    if contrast:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=cliplimit, tileGridSize=(gridsize, gridsize))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    if denoise:
        bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 10, 10, 1, 3)
        bgr = cv2.bilateralFilter(bgr, 5, 1, 1)
    
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)
