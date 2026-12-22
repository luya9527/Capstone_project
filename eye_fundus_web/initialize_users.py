#!/usr/bin/env python3
"""
初始化用户脚本 - 创建预设的管理员、医生和普通用户账户
"""

import os
import sys

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import django
from django.conf import settings

# 配置Django设置
if not settings.configured:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "eye_fundus_web.settings")
    django.setup()

from accounts.models import UserProfile
from django.contrib.auth.models import User
from django.db import transaction

def create_user(username, email, password, role, phone, real_name, gender):
    """
    创建用户及其用户资料
    
    Args:
        username: 用户名
        email: 邮箱
        password: 密码
        role: 角色 (admin/doctor/user)
        phone: 手机号
        real_name: 真实姓名
        gender: 性别 (male/female)
    """
    try:
        # 检查用户是否已存在
        existing_user = User.objects.filter(username=username).first()
        if existing_user:
            print(f"[警告] 用户 {username} 已存在，跳过创建")
            return None
        
        # 创建用户
        user = User.objects.create_user(
            username=username,
            email=email,
            password=password,
        )
        
        # 创建用户资料
        profile, created = UserProfile.objects.get_or_create(user=user)
        profile.role = role
        profile.phone = phone
        profile.real_name = real_name
        profile.gender = gender
        profile.save()
        
        print(f"[成功] 成功创建用户: {username} ({real_name}) - 角色: {role}")
        return user
        
    except Exception as e:
        print(f"[错误] 创建用户 {username} 失败: {e}")
        return None

def initialize_users():
    """
    初始化所有预设用户
    """
    print("=" * 60)
    print("开始初始化系统用户...")
    print("=" * 60)
    
    users = [
        # 管理员
        {
            'username': 'admin',
            'email': 'admin@example.com',
            'password': 'admin123456',
            'role': 'admin',
            'phone': '13800138000',
            'real_name': '系统管理员',
            'gender': 'male',
        },
        # 医生1
        {
            'username': 'doctor1',
            'email': 'doctor1@example.com',
            'password': 'doctor123',
            'role': 'doctor',
            'phone': '13800138001',
            'real_name': '张医生',
            'gender': 'male',
        },
        # 医生2
        {
            'username': 'doctor2',
            'email': 'doctor2@example.com',
            'password': 'doctor123',
            'role': 'doctor',
            'phone': '13800138002',
            'real_name': '李医生',
            'gender': 'female',
        },
        # 普通用户1
        {
            'username': 'patient1',
            'email': 'patient1@example.com',
            'password': 'patient123',
            'role': 'user',
            'phone': '13900139001',
            'real_name': '王患者',
            'gender': 'male',
        },
        # 普通用户2
        {
            'username': 'patient2',
            'email': 'patient2@example.com',
            'password': 'patient123',
            'role': 'user',
            'phone': '13900139002',
            'real_name': '刘患者',
            'gender': 'female',
        },
    ]
    
    created_count = 0
    
    with transaction.atomic():
        for user_data in users:
            user = create_user(**user_data)
            if user:
                created_count += 1
    
    print("\n" + "=" * 60)
    print(f"初始化完成！成功创建 {created_count} 个用户")
    print("=" * 60)
    print("\n用户登录信息:")
    print("-" * 40)
    print("管理员:")
    print("  用户名: admin")
    print("  密码: admin123456")
    print("\n医生:")
    print("  用户名: doctor1 / doctor2")
    print("  密码: doctor123")
    print("\n普通用户:")
    print("  用户名: patient1 / patient2")
    print("  密码: patient123")
    print("-" * 40)

if __name__ == "__main__":
    initialize_users()
