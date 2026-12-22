#!/usr/bin/env python3
"""
为现有用户添加性别标签，默认设置为男性
"""

import os
import sys

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import django
from django.conf import settings

# 配置Django设置
if not settings.configured:
    settings.configure(
        DEBUG=True,
        DATABASES={
            'default': {
                'ENGINE': 'django.db.backends.sqlite3',
                'NAME': 'db.sqlite3',
            }
        },
        INSTALLED_APPS=[
            'django.contrib.admin',
            'django.contrib.auth',
            'django.contrib.contenttypes',
            'django.contrib.sessions',
            'django.contrib.messages',
            'django.contrib.staticfiles',
            'accounts',
            'core',
        ],
        ROOT_URLCONF='eye_fundus_web.urls',
    )
    django.setup()

from accounts.models import UserProfile
from django.contrib.auth.models import User

def add_gender_to_existing_users():
    """
    为所有现有用户的UserProfile添加性别字段，默认设置为男性
    """
    print("开始为现有用户添加性别标签...")
    
    # 获取所有用户
    users = User.objects.all()
    total_users = users.count()
    print(f"总用户数: {total_users}")
    
    updated_count = 0
    
    for user in users:
        try:
            # 获取或创建UserProfile
            profile, created = UserProfile.objects.get_or_create(user=user)
            
            # 如果没有性别字段或性别为空，设置为男性
            if not hasattr(profile, 'gender') or not profile.gender:
                profile.gender = 'male'
                profile.save()
                updated_count += 1
                print(f"已更新用户: {user.username}")
            else:
                print(f"用户 {user.username} 已有性别设置: {profile.gender}")
        except Exception as e:
            print(f"处理用户 {user.username} 时出错: {e}")
    
    print(f"\n完成！已更新 {updated_count} 个用户的性别设置，默认设置为男性。")

if __name__ == "__main__":
    add_gender_to_existing_users()
