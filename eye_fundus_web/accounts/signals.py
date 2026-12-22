from __future__ import annotations

import random
import string
from django.contrib.auth.models import User
from django.db.models.signals import post_save
from django.dispatch import receiver

from .models import UserProfile, UserRole


def generate_unique_doctor_id():
    """生成唯一的4位医生识别码"""
    while True:
        # 生成4位随机字符，包含大小写字母和数字
        doctor_id = ''.join(random.choices(string.ascii_letters + string.digits, k=4))
        # 检查是否已存在
        if not UserProfile.objects.filter(doctor_id=doctor_id).exists():
            return doctor_id


@receiver(post_save, sender=User)
def ensure_profile(sender, instance: User, created: bool, **kwargs):  # noqa: ARG001
    """
    自动为所有 Django 用户创建/补齐资料：
    - 默认普通用户
    - 若是超级用户或 staff，则标记为管理员角色
    - 若是医生，自动生成个人识别码
    """
    base_role = UserRole.ADMIN if instance.is_superuser or instance.is_staff else UserRole.USER
    if created:
        profile = UserProfile.objects.create(user=instance, role=base_role, nickname=instance.username)
    else:
        profile, _ = UserProfile.objects.get_or_create(user=instance, defaults={"role": base_role})
        if profile.role == UserRole.USER and base_role == UserRole.ADMIN:
            profile.role = UserRole.ADMIN
            profile.save(update_fields=["role", "updated_at"])
    
    # 为医生生成个人识别码（如果没有）
    if profile.role == UserRole.DOCTOR and not profile.doctor_id:
        doctor_id = generate_unique_doctor_id()
        profile.doctor_id = doctor_id
        profile.save(update_fields=["doctor_id", "updated_at"])

