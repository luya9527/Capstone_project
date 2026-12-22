import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from tqdm import tqdm

class MultiLabelDataset(Dataset):
    def __init__(self, csv_path, img_root, transform=None,
                 label_columns=None, mean_brightness=76.52,
                 preprocess_type='7', cliplimit=2.0, gridsize=8,
                 cache_dir=None, binary_labels=False):
        """
        Args:
            binary_labels: 如果为True，将标签中大于0的值设为1（二值化），否则保留原始等级。
        """
        self.df = pd.read_csv(csv_path)
        self.img_root = img_root
        self.transform = transform
        self.mean_brightness = mean_brightness
        self.preprocess_type = preprocess_type
        self.cliplimit = cliplimit
        self.gridsize = gridsize
        self.cache_dir = cache_dir
        self.binary_labels = binary_labels

        self.preprocess_dict = {
            '0': [False, False, None],
            '1': [False, False, self.mean_brightness],
            '2': [False, True,  None],
            '3': [False, True,  self.mean_brightness],
            '4': [True,  False, None],
            '5': [True,  False, self.mean_brightness],
            '6': [True,  True,  None],
            '7': [True,  True,  self.mean_brightness]
        }

        # 标准化列名
        def normalize(s):
            return str(s).strip().lower().replace('_', '').replace(' ', '')

        self.label_columns = label_columns if label_columns else []
        self.norm_to_orig = {normalize(col): col for col in self.df.columns}
        
        self.label_norm = [normalize(col) for col in self.label_columns]
        self.col_mapping = {}
        for norm in self.label_norm:
            if norm in self.norm_to_orig:
                self.col_mapping[norm] = self.norm_to_orig[norm]
            else:
                orig = norm
                self.df[orig] = 0
                self.norm_to_orig[norm] = orig
                self.col_mapping[norm] = orig

        self.actual_label_columns = [self.col_mapping[norm] for norm in self.label_norm]

        # 文件名列
        filename_norm = normalize('fnames')
        if filename_norm not in self.norm_to_orig:
            filename_norm = normalize('filename')
            if filename_norm not in self.norm_to_orig:
                raise KeyError("CSV文件中未找到文件名列（fnames/filename）")
        self.filename_col = self.norm_to_orig[filename_norm]

        # 过滤不存在的图片
        self.df['full_path'] = self.df[self.filename_col].apply(lambda x: os.path.join(self.img_root, x))
        valid_indices = [idx for idx, row in self.df.iterrows() if os.path.exists(row['full_path'])]
        self.df = self.df.loc[valid_indices].reset_index(drop=True)
        print(f"有效样本数: {len(self.df)}")

        # 缓存预处理
        if self.cache_dir is not None:
            os.makedirs(self.cache_dir, exist_ok=True)
            self._preprocess_and_cache()

    def clahe_gridsize(self, image_path):
        bgr = cv2.imread(image_path)
        if bgr is None:
            return None

        denoise, contrast, brightness = self.preprocess_dict[self.preprocess_type]

        if brightness is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            current_brightness = gray.mean()
            if current_brightness > 0:
                scale = brightness / current_brightness
                bgr = np.uint8(np.clip(bgr * scale, 0, 255))

        if contrast:
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=self.cliplimit,
                                     tileGridSize=(self.gridsize, self.gridsize))
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        if denoise:
            bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 10, 10, 1, 3)
            bgr = cv2.bilateralFilter(bgr, 5, 1, 1)

        return bgr

    def _preprocess_and_cache(self):
        need_preprocess = []
        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            img_name = row[self.filename_col]
            cache_path = os.path.join(self.cache_dir, img_name)
            if not os.path.exists(cache_path):
                need_preprocess.append((idx, img_name))
        if not need_preprocess:
            print("所有图像已缓存，跳过预处理")
            return
        print(f"开始预处理 {len(need_preprocess)} 张图像...")
        for idx, img_name in tqdm(need_preprocess, desc="缓存预处理"):
            row = self.df.iloc[idx]
            img_path = os.path.join(self.img_root, img_name)
            bgr = self.clahe_gridsize(img_path)
            if bgr is not None:
                cache_path = os.path.join(self.cache_dir, img_name)
                cv2.imwrite(cache_path, bgr)
        print("预处理缓存完成")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row[self.filename_col]

        if self.cache_dir is not None:
            cache_path = os.path.join(self.cache_dir, img_name)
            if os.path.exists(cache_path):
                bgr = cv2.imread(cache_path)
            else:
                img_path = os.path.join(self.img_root, img_name)
                bgr = self.clahe_gridsize(img_path)
        else:
            img_path = os.path.join(self.img_root, img_name)
            bgr = self.clahe_gridsize(img_path)

        if bgr is None:
            image = Image.new('RGB', (448, 448), color=0)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)

        if self.transform:
            image = self.transform(image)

        # 获取原始标签
        labels = [row[self.col_mapping[norm]] for norm in self.label_norm]
        if self.binary_labels:
            labels = [1 if x > 0 else 0 for x in labels]
        labels = torch.tensor(labels, dtype=torch.float32)

        return {
            'image': image,
            'labels': labels,
            'filename': img_name
        }