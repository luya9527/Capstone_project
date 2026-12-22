#!/usr/bin/env python
"""
自动清理权重文件脚本
直接执行，无需交互
"""
import os
import sys
import torch
from pathlib import Path

BASE_DIR = Path(__file__).parent / 'diagnosis' / 'weights'

def clean_weight_file(weight_path):
    """清理权重文件，移除元数据"""
    if not os.path.exists(weight_path):
        return False

    try:
        checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)

        if isinstance(checkpoint, dict):
            keys_to_remove = []
            for key in list(checkpoint.keys()):
                value = checkpoint[key]
                # 移除非tensor的值（如numpy、int、float等）
                if not isinstance(value, torch.Tensor):
                    keys_to_remove.append(key)

            for key in keys_to_remove:
                checkpoint.pop(key)

            # 保存清理后的权重
            output_path = weight_path.with_name(weight_path.stem + '_cleaned.pt')
            torch.save(checkpoint, output_path)

            # 备份并替换
            backup_path = weight_path.with_suffix(weight_path.suffix + '.orig')
            if not backup_path.exists():
                weight_path.rename(backup_path)
                output_path.rename(weight_path)

            return True

    except Exception as e:
        print(f"  ❌ {weight_path.name}: {e}")

    return False

def main():
    print("=" * 60)
    print("权重文件自动清理")
    print("=" * 60)

    weight_files = []
    for model_dir in ['convnext', 'swin', 'efficientnetv2', 'dr_grading_fusion', 'amd_grading_fusion']:
        model_path = BASE_DIR / model_dir
        if model_path.exists():
            for ext in ['*.pth', '*.pt']:
                weight_files.extend(list(model_path.glob(ext)))

    print(f"\n找到 {len(weight_files)} 个权重文件\n")

    cleaned_count = 0
    for weight_file in weight_files:
        print(f"处理: {weight_file.relative_to(BASE_DIR)}")
        if clean_weight_file(weight_file):
            print(f"  ✅ 已清理")
            cleaned_count += 1

    print("\n" + "=" * 60)
    print(f"清理完成: {cleaned_count}/{len(weight_files)} 个文件")
    print("=" * 60)

if __name__ == '__main__':
    main()
