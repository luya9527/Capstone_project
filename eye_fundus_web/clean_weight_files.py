#!/usr/bin/env python
"""
清理权重文件脚本
移除训练时保存的元数据（如best_kappa等），只保留模型权重
"""
import os
import sys
import torch
from pathlib import Path

# 添加项目路径
BASE_DIR = Path(__file__).parent / 'diagnosis' / 'weights'
BACKUP_DIR = Path(__file__).parent / 'diagnosis' / 'weights_backup_cleaned'

def clean_weight_file(weight_path):
    """清理权重文件，移除元数据"""
    print(f"\n处理文件: {weight_path.name}")
    print("-" * 60)

    if not os.path.exists(weight_path):
        print(f"  ❌ 文件不存在")
        return False

    try:
        # 加载原始权重
        checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)
        print(f"  ✅ 权重文件加载成功")

        # 如果是字典，检查并移除元数据
        if isinstance(checkpoint, dict):
            print(f"  原始键: {list(checkpoint.keys())}")

            # 定义要移除的元数据字段
            metadata_keys = [
                'best_kappa', 'best_epoch', 'best_accuracy', 'best_f1',
                'train_loss', 'val_loss', 'val_accuracy', 'val_f1',
                'optimizer_state_dict', 'scheduler_state_dict',
                'epoch', 'history', 'config', 'metadata'
            ]

            # 找出要移除的键
            keys_to_remove = []
            for key in checkpoint.keys():
                # 移除包含best_的数值型元数据
                if any(meta in key for meta in metadata_keys):
                    keys_to_remove.append(key)
                # 移除非tensor的值（如float、int等）
                elif not isinstance(checkpoint[key], torch.Tensor):
                    keys_to_remove.append(key)

            # 移除元数据
            for key in keys_to_remove:
                value = checkpoint.pop(key)
                value_type = type(value).__name__
                if isinstance(value, (int, float)):
                    print(f"    移除: {key} = {value} ({value_type})")
                else:
                    print(f"    移除: {key} ({value_type})")

            print(f"    保留键: {list(checkpoint.keys())}")

            # 检查是否只包含权重
            if len(checkpoint) == 0:
                print(f"    ⚠️ 警告：清理后文件为空！")
                return False

            # 保存清理后的权重
            output_path = weight_path.with_name(weight_path.stem + '_cleaned.pt')
            torch.save(checkpoint, output_path)
            print(f"    ✅ 已保存清理后的权重: {output_path.name}")

            # 备份并替换原文件
            backup_path = weight_path.with_suffix(weight_path.suffix + '.orig')
            if not weight_path.with_suffix(weight_path.suffix + '.orig').exists():
                weight_path.rename(backup_path)
                output_path.rename(weight_path)
                print(f"    ✅ 已替换原文件，原始文件备份为: {backup_path.name}")
            else:
                print(f"    ⚠️ 备份文件已存在，跳过替换")

            return True
        else:
            print(f"  ⚠️ 权重文件不是字典格式，无需清理")
            return False

    except Exception as e:
        print(f"  ❌ 处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("=" * 60)
    print("权重文件清理工具")
    print("=" * 60)
    print("\n此脚本将:")
    print("1. 移除权重文件中的训练元数据（如best_kappa等）")
    print("2. 只保留模型权重（state_dict）")
    print("3. 备份原始文件")
    print("\n清理后的文件可以安全使用 weights_only=True 加载")

    print("\n" + "=" * 60)
    print("⚠️  重要提示")
    print("=" * 60)
    print("• 清理前会备份原始文件")
    print("• 备份位置: {weight_path}.orig")
    print("• 元数据（如best_kappa）对推理无实际用途")
    print("• 清理后可消除PyTorch安全警告")

    print("\n" + "=" * 60)
    response = input("是否继续? (y/n): ").strip().lower()

    if response != 'y':
        print("\n已取消")
        return

    # 查找所有权重文件
    weight_files = []
    for model_dir in ['convnext', 'swin', 'efficientnetv2', 'dr_grading_fusion', 'amd_grading_fusion']:
        model_path = BASE_DIR / model_dir
        if model_path.exists():
            for ext in ['*.pth', '*.pt']:
                weight_files.extend(list(model_path.glob(ext)))

    if not weight_files:
        print("\n❌ 未找到权重文件")
        return

    print(f"\n找到 {len(weight_files)} 个权重文件:")
    for wf in weight_files:
        print(f"  - {wf.relative_to(BASE_DIR)}")

    print("\n开始清理...")

    cleaned_count = 0
    for weight_file in weight_files:
        if clean_weight_file(weight_file):
            cleaned_count += 1

    print("\n" + "=" * 60)
    print("清理完成!")
    print("=" * 60)
    print(f"成功清理: {cleaned_count}/{len(weight_files)} 个文件")

    if cleaned_count > 0:
        print("\n✅ 权重文件已清理，现在可以:")
        print("  1. 使用 weights_only=True 安全加载")
        print("  2. 消除PyTorch安全警告")
        print("\n原始文件已备份为 .orig 后缀")
        print("\n如需恢复，运行:")
        print("  for f in $(find . -name '*.pth.orig'); do mv $f ${f%.orig}; done")

if __name__ == '__main__':
    main()
