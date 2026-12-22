import random
import string
from django.core.management.base import BaseCommand
from accounts.models import UserProfile, UserRole


def generate_unique_doctor_id():
    """生成唯一的4位医生识别码"""
    while True:
        # 生成4位随机字符，包含大小写字母和数字
        doctor_id = ''.join(random.choices(string.ascii_letters + string.digits, k=4))
        # 检查是否已存在
        if not UserProfile.objects.filter(doctor_id=doctor_id).exists():
            return doctor_id


class Command(BaseCommand):
    help = '为所有医生生成唯一的个人识别码'

    def handle(self, *args, **options):
        # 获取所有医生用户
        doctor_profiles = UserProfile.objects.filter(role=UserRole.DOCTOR, doctor_id='')
        
        self.stdout.write(f'找到 {doctor_profiles.count()} 个未分配识别码的医生')
        
        for profile in doctor_profiles:
            doctor_id = generate_unique_doctor_id()
            profile.doctor_id = doctor_id
            profile.save()
            self.stdout.write(f'为医生 {profile.user.username} 分配识别码: {doctor_id}')
        
        self.stdout.write(self.style.SUCCESS('医生识别码生成完成'))
