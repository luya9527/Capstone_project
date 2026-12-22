from __future__ import annotations

from django.contrib.auth.models import User
from django.db import models


class UserRole(models.TextChoices):
    USER = "user", "普通用户"
    DOCTOR = "doctor", "医生"
    ADMIN = "admin", "管理员"


class UserProfile(models.Model):
    class GenderChoices(models.TextChoices):
        MALE = "male", "男"
        FEMALE = "female", "女"

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name="profile")
    role = models.CharField(max_length=16, choices=UserRole.choices, default=UserRole.USER)

    nickname = models.CharField("昵称", max_length=64, blank=True, default="")
    gender = models.CharField("性别", max_length=16, choices=GenderChoices.choices, default=GenderChoices.MALE)

    phone = models.CharField("手机号", max_length=32, blank=True, default="")

    # 医生信息（普通用户可为空）
    hospital = models.CharField("医院/机构", max_length=128, blank=True, default="")
    title = models.CharField("职称", max_length=64, blank=True, default="")
    doctor_id = models.CharField("医生识别码", max_length=4, blank=True, default="")

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "用户资料"
        verbose_name_plural = "用户资料"

    def __str__(self) -> str:
        name = self.nickname or self.user.username
        return f"{name}({self.get_role_display()})"

    @property
    def is_user(self) -> bool:
        return self.role == UserRole.USER

    @property
    def is_doctor(self) -> bool:
        return self.role == UserRole.DOCTOR

    @property
    def is_admin(self) -> bool:
        return self.role == UserRole.ADMIN
