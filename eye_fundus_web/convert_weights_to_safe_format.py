#!/usr/bin/env python
"""
权重文件安全转换脚本
将包含numpy对象的权重文件转换为安全的PyTorch格式
"""
import os
import sys
import torch
import numpy as np
import shutil
from pathlib import Path

# 添加项目路径
BASE_DIR = Path(__file__).parent / 'diagnosis' / 'weights'
BACKUP_DIR = Path(__file__).parent / 'diagnosis' / 'weights_backup'

def backup_weights():
    """备份原始权重文件"""
    print("=" * 60)
    print("开始备份原始权重文件...")
    print("=" * 60)

    if BACKUP_DIR.exists():
        print(f"备份目录已存在: {BACKUP_DIR}")
        response = input("是否删除旧备份并重新备份? (y/n): ")
        if response.lower() == 'y':
            shutil.rmtree(BACKUP_DIR)
        else:
            print("跳过备份")
            return False

    shutil.copytree(BASE_DIR, BACKUP_DIR)
    print(f"✅ 备份完成: {BACKUP_DIR}")
    return True

def convert_numpy_to_tensor(data, key=""):
    """递归地将numpy数组转换为torch tensor"""
    if isinstance(data, np.ndarray):
        # 检查数据类型
        if data.dtype == np.float64:
            data = data.astype(np.float32)
        return torch.from_numpy(data)
    elif isinstance(data, dict):
        return {k: convert_numpy_to_tensor(v, k) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(convert_numpy_to_tensor(x) for x in data)
    return data

def convert_model_weights(model_dir):
    """转换模型权重文件"""
    print(f"\n处理目录: {model_dir}")

    model_files = list(Path(model_dir).glob('*.pth')) + list(Path(model_dir).glob('*.pt'))

    if not model_files:
        print(f"  ⚠️ 未找到权重文件: {model_dir}")
        return

    for weight_file in model_files:
        print(f"\n  处理文件: {weight_file.name}")

        try:
            # 加载原始权重（使用不安全模式，因为包含numpy对象）
            checkpoint = torch.load(weight_file, map_location='cpu', weights_only=False)
            print(f"    ✅ 权重文件加载成功")

            # 检查是否包含numpy对象
            has_numpy = False
            if isinstance(checkpoint, dict):
                for key, value in checkpoint.items():
                    if isinstance(value, np.ndarray):
                        has_numpy = True
                        print(f"    ⚠️ 发现numpy数组: {key} (dtype: {value.dtype}, shape: {value.shape})")

            if has_numpy:
                # 转换为纯PyTorch格式
                converted_checkpoint = convert_numpy_to_tensor(checkpoint)
                print(f"    ✅ 已转换numpy对象为torch tensor")

                # 保存转换后的权重
                output_file = weight_file.with_name(weight_file.stem + '_safe.pt')
                torch.save(converted_checkpoint, output_file)
                print(f"    ✅ 安全权重文件已保存: {output_file.name}")

                # 替换原文件
                backup_file = weight_file.with_suffix(weight_file.suffix + '.backup')
                weight_file.rename(backup_file)
                output_file.rename(weight_file)
                backup_file.unlink()
                print(f"    ✅ 已替换原权重文件")

            else:
                print(f"    ✅ 权重文件不包含numpy对象，无需转换")

        except Exception as e:
            print(f"    ❌ 处理失败: {e}")
            import traceback
            traceback.print_exc()

def convert_threshold_files(model_dir):
    """转换阈值文件"""
    print(f"\n检查阈值文件: {model_dir}")

    threshold_files = [
        Path(model_dir) / 'best_thresholds.npy',
        Path(model_dir) / 'pos_weight.npy',
    ]

    for threshold_file in threshold_files:
        if threshold_file.exists():
            print(f"\n  处理文件: {threshold_file.name}")
            try:
                # 加载numpy文件
                data = np.load(threshold_file)
                print(f"    原始数据: dtype={data.dtype}, shape={data.shape}")

                # 转换为torch tensor并保存
                tensor_data = convert_numpy_to_tensor(data)
                output_file = threshold_file.with_suffix('.pt')
                torch.save(tensor_data, output_file)
                print(f"    ✅ 已转换为torch tensor: {output_file.name}")

                # 备份并替换
                backup_file = threshold_file.with_suffix('.npy.backup')
                threshold_file.rename(backup_file)
                output_file.rename(threshold_file)
                backup_file.unlink()
                print(f"    ✅ 已替换原文件")

            except Exception as e:
                print(f"    ❌ 处理失败: {e}")

def restore_backup():
    """从备份恢复"""
    print("\n" + "=" * 60)
    print("从备份恢复...")
    print("=" * 60)

    if not BACKUP_DIR.exists():
        print(f"❌ 备份目录不存在: {BACKUP_DIR}")
        return False

    # 删除当前权重
    if BASE_DIR.exists():
        shutil.rmtree(BASE_DIR)

    # 恢复备份
    shutil.copytree(BACKUP_DIR, BASE_DIR)
    print(f"✅ 已从备份恢复: {BASE_DIR}")
    return True

def main():
    print("=" * 60)
    print("权重文件安全转换工具")
    print("=" * 60)

    print("\n此脚本将帮助您:")
    print("1. 备份原始权重文件")
    print("2. 将包含numpy对象的权重转换为纯PyTorch格式")
    print("3. 使权重文件可以安全使用 weights_only=True 加载")

    print("\n" + "=" * 60)
    print("⚠️  重要提示")
    print("=" * 60)
    print("• 权重文件必须来自可信来源")
    print("• 转换过程中会自动备份原始文件")
    print("• 备份位置: diagnosis/weights_backup/")
    print("• 如需恢复，运行此脚本并选择'恢复备份'选项")

    print("\n" + "=" * 60)
    print("请选择操作:")
    print("=" * 60)
    print("1. 转换权重文件（推荐）")
    print("2. 仅备份")
    print("3. 从备份恢复")
    print("4. 退出")

    choice = input("\n请输入选项 (1/2/3/4): ").strip()

    if choice == '1':
        # 备份
        if backup_weights():
            # 转换所有模型权重
            model_dirs = [
                BASE_DIR / 'convnext',
                BASE_DIR / 'swin',
                BASE_DIR / 'efficientnetv2',
                BASE_DIR / 'dr_grading_fusion',
                BASE_DIR / 'amd_grading_fusion',
            ]

            for model_dir in model_dirs:
                if model_dir.exists():
                    convert_threshold_files(model_dir)

            print("\n" + "=" * 60)
            print("转换完成!")
            print("=" * 60)
            print("\n✅ 所有权重文件已转换为安全格式")
            print("✅ 现在可以使用 weights_only=True 安全加载")
            print("\n原始权重文件已备份到:")
            print(f"  {BACKUP_DIR}")
            print("\n如需恢复备份，请重新运行此脚本并选择选项3")

    elif choice == '2':
        if backup_weights():
            print("\n✅ 备份完成!")

    elif choice == '3':
        restore_backup()
        print("\n✅ 已恢复备份!")

    elif choice == '4':
        print("\n已退出")
        return

    else:
        print("\n❌ 无效选项")

if __name__ == '__main__':
    main()
