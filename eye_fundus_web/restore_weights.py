#!/usr/bin/env python
"""
恢复权重文件备份
"""
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent / 'diagnosis' / 'weights'

def restore_backups():
    print("=" * 60)
    print("恢复权重文件备份")
    print("=" * 60)

    backup_files = []
    for model_dir in ['convnext', 'swin', 'efficientnetv2', 'dr_grading_fusion', 'amd_grading_fusion']:
        model_path = BASE_DIR / model_dir
        if model_path.exists():
            for ext in ['*.pth.orig', '*.pt.orig']:
                backup_files.extend(list(model_path.glob(ext)))

    print(f"\n找到 {len(backup_files)} 个备份文件\n")

    restored_count = 0
    for backup_file in backup_files:
        print(f"恢复: {backup_file.relative_to(BASE_DIR)}")
        original_path = backup_file.parent / backup_file.name.replace('.orig', '')
        # 先删除已损坏的文件
        if original_path.exists():
            original_path.unlink()
        backup_file.rename(original_path)
        restored_count += 1

        # 清理清理失败的文件
        cleaned_file = backup_file.parent / (backup_file.name.replace('.pth.orig', '_cleaned.pt').replace('.pt.orig', '_cleaned.pt'))
        if cleaned_file.exists():
            cleaned_file.unlink()

    print("\n" + "=" * 60)
    print(f"恢复完成: {restored_count}/{len(backup_files)} 个文件")
    print("=" * 60)

if __name__ == '__main__':
    restore_backups()
