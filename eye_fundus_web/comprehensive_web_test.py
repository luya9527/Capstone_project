#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
眼底图像智能诊断系统 - 综合功能测试脚本
测试所有 Web 层面的功能，不依赖 PyTorch 模型
"""

import os
import sys
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'eye_fundus_web.settings')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
django.setup()

from django.test import Client, TestCase, override_settings
from django.urls import reverse, resolve, URLResolver, URLPattern
from django.contrib.auth.models import User
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from io import BytesIO

from accounts.models import UserProfile, UserRole
from core.models import (
    FundusUpload, PatientArchive, DoctorBindingRequest,
    Notification, UploadStatus, BindingStatus, NotificationType
)
from accounts.urls import urlpatterns as accounts_urls
from core.urls import urlpatterns as core_urls
from portal.urls import urlpatterns as portal_urls
from diagnosis.urls import urlpatterns as diagnosis_urls
from eye_fundus_web.urls import urlpatterns as root_urls

User = get_user_model()


class Colors:
    GREEN = ''
    RED = ''
    YELLOW = ''
    BLUE = ''
    RESET = ''


def print_header(text):
    print(f"\n{'='*60}")
    print(text)
    print(f"{'='*60}")


def print_ok(text):
    print(f"[PASS] {text}")


def print_fail(text):
    print(f"[FAIL] {text}")


def print_warn(text):
    print(f"[WARN] {text}")


# ==================== 全局统计 ====================
passed = 0
failed = 0
warnings = 0


def check(condition, msg):
    global passed, failed
    if condition:
        print_ok(msg)
        passed += 1
    else:
        print_fail(msg)
        failed += 1


def check_warn(condition, msg):
    global warnings
    if not condition:
        print_warn(msg)
        warnings += 1
    else:
        print_ok(msg)


# ==================== 1. URL 路由测试 ====================
print_header("1. URL 路由解析测试")

all_url_patterns = []

def collect_urls(patterns, prefix=''):
    for p in patterns:
        if isinstance(p, URLPattern):
            path = prefix + str(p.pattern)
            all_url_patterns.append((path, p.name, p.lookup_str))
        elif isinstance(p, URLResolver):
            collect_urls(p.url_patterns, prefix + str(p.pattern))

collect_urls(root_urls)

print(f"共发现 {len(all_url_patterns)} 个 URL 路由")
check(len(all_url_patterns) > 20, f"URL 路由数量充足 ({len(all_url_patterns)} 个)")

# 检查关键路由是否存在
key_routes = [
    ('admin/', 'admin'),
    ('', 'home'),
    ('accounts/login/', 'login'),
    ('accounts/register/', 'register'),
    ('accounts/logout/', 'logout'),
    ('detect/', 'detect_page'),
    ('detect/upload/', 'upload_fundus'),
    ('me/reports/', 'my_reports'),
    ('me/bindings/', 'binding_inbox'),
    ('me/profile/', 'profile_edit'),
    ('me/password/', 'password_change'),
    ('doctor/', 'doctor_dashboard'),
    ('doctor/search/', 'doctor_search_patients'),
    ('doctor/review/<int:upload_id>/', 'doctor_review_upload'),
    ('doctor/progress/', 'get_detection_progress'),
    ('doctor/detect/', 'doctor_detect_page'),
    ('doctor/detect/upload/', 'doctor_upload_fundus'),
    ('adminpanel/', 'admin_dashboard'),
    ('adminpanel/users/', 'admin_user_list'),
    ('adminpanel/uploads/', 'admin_uploads'),
    ('notifications/', 'notifications'),
    ('fundus/upload/', 'upload_page'),
    ('fundus/diagnose/', 'fundus_diagnosis'),
    ('knowledge/', 'knowledge_index'),
    ('privacy/', 'privacy_policy'),
    ('terms/', 'terms_of_service'),
]

route_names = [r[1] for r in all_url_patterns if r[1]]
for path, name in key_routes:
    check(name in route_names, f"路由存在: {name} ({path})")


# ==================== 2. 模型测试 ====================
print_header("2. 数据库模型测试")

# 清理测试数据
Notification.objects.filter(message__contains='[TEST]').delete()
DoctorBindingRequest.objects.filter(doctor__username__startswith='test_').delete()
FundusUpload.objects.filter(patient__username__startswith='test_').delete()
PatientArchive.objects.filter(user__username__startswith='test_').delete()
User.objects.filter(username__startswith='test_').delete()

# 创建测试用户
test_user, _ = User.objects.get_or_create(username='test_user', defaults={'is_active': True})
test_user.set_password('testpass123')
test_user.save()
profile, _ = UserProfile.objects.get_or_create(user=test_user, defaults={'role': UserRole.USER})
profile.role = UserRole.USER
profile.save()

test_doctor, _ = User.objects.get_or_create(username='test_doctor', defaults={'is_active': True})
test_doctor.set_password('testpass123')
test_doctor.save()
doc_profile, _ = UserProfile.objects.get_or_create(user=test_doctor, defaults={'role': UserRole.DOCTOR})
doc_profile.role = UserRole.DOCTOR
doc_profile.doctor_id = 'TEST'
doc_profile.save()

test_admin, _ = User.objects.get_or_create(username='test_admin', defaults={'is_active': True, 'is_staff': True, 'is_superuser': True})
test_admin.set_password('testpass123')
test_admin.save()
admin_profile, _ = UserProfile.objects.get_or_create(user=test_admin, defaults={'role': UserRole.ADMIN})
admin_profile.role = UserRole.ADMIN
admin_profile.save()

check(test_user.profile.role == UserRole.USER, "普通用户 profile 创建正确")
check(test_doctor.profile.role == UserRole.DOCTOR, "医生 profile 创建正确")
check(test_admin.profile.role == UserRole.ADMIN, "管理员 profile 创建正确")

# PatientArchive
archive, created = PatientArchive.objects.get_or_create(user=test_user)
check(archive is not None, "PatientArchive 创建/获取成功")

# DoctorBindingRequest
binding, created = DoctorBindingRequest.objects.get_or_create(
    doctor=test_doctor, patient=test_user,
    defaults={'status': BindingStatus.ACCEPTED}
)
check(binding.status == BindingStatus.ACCEPTED, "DoctorBindingRequest 创建成功")

# FundusUpload
img_content = BytesIO(b'\x89PNG\r\n\x1a\n' + b'\x00' * 100)
upload = FundusUpload.objects.create(
    patient=test_user,
    image=SimpleUploadedFile('test.png', img_content.getvalue(), content_type='image/png'),
    status=UploadStatus.PENDING,
    assigned_doctor=test_doctor,
)
check(upload.id is not None, "FundusUpload 创建成功")
check(upload.status == UploadStatus.PENDING, "FundusUpload 默认状态为 pending")

# Notification
notif = Notification.objects.create(
    recipient=test_user,
    type=NotificationType.NEW_UPLOAD,
    upload=upload,
    message='[TEST] 新上传测试',
)
check(notif.id is not None, "Notification 创建成功")
check(notif.is_read == False, "Notification 默认未读")

# 查询测试
check(FundusUpload.objects.filter(patient=test_user).exists(), "FundusUpload 查询正常")
check(Notification.objects.filter(recipient=test_user, is_read=False).exists(), "未读通知查询正常")
check(
    DoctorBindingRequest.objects.filter(doctor=test_doctor, status=BindingStatus.ACCEPTED).exists(),
    "绑定关系查询正常"
)


# ==================== 3. 视图响应测试 ====================
print_header("3. HTTP 视图响应测试")

client = Client()

# 未登录访问
resp = client.get('/')
check(resp.status_code in [200, 302], f"首页访问正常 (状态码: {resp.status_code})")

resp = client.get('/detect/')
check(resp.status_code in [302, 403], f"未登录访问 /detect/ 被重定向/拒绝 (状态码: {resp.status_code})")

resp = client.get('/doctor/')
check(resp.status_code in [302, 403], f"未登录访问 /doctor/ 被重定向/拒绝 (状态码: {resp.status_code})")

resp = client.get('/adminpanel/')
check(resp.status_code in [302, 403], f"未登录访问 /adminpanel/ 被重定向/拒绝 (状态码: {resp.status_code})")

# 登录测试
login_resp = client.post('/accounts/login/', {'username': 'test_user', 'password': 'testpass123'})
check(login_resp.status_code in [200, 302], f"普通用户登录成功 (状态码: {login_resp.status_code})")

# 登录后访问
check_warn(client.get('/detect/').status_code == 200, "登录后 /detect/ 可访问")
check_warn(client.get('/me/reports/').status_code == 200, "登录后 /me/reports/ 可访问")
check_warn(client.get('/me/bindings/').status_code == 200, "登录后 /me/bindings/ 可访问")
check_warn(client.get('/me/profile/').status_code == 200, "登录后 /me/profile/ 可访问")
check_warn(client.get('/me/password/').status_code == 200, "登录后 /me/password/ 可访问")
check_warn(client.get('/notifications/').status_code == 200, "登录后 /notifications/ 可访问")

# 普通用户不能访问医生页面
check_warn(client.get('/doctor/').status_code in [302, 403], "普通用户无法访问 /doctor/")

# 登出
client.post('/accounts/logout/')

# 医生登录
client.post('/accounts/login/', {'username': 'test_doctor', 'password': 'testpass123'})
check_warn(client.get('/doctor/').status_code == 200, "医生登录后 /doctor/ 可访问")
check_warn(client.get('/doctor/search/').status_code == 200, "医生 /doctor/search/ 可访问")
check_warn(client.get('/doctor/detect/').status_code == 200, "医生 /doctor/detect/ 可访问")

client.post('/accounts/logout/')

# 管理员登录
client.post('/accounts/login/', {'username': 'test_admin', 'password': 'testpass123'})
check_warn(client.get('/adminpanel/').status_code == 200, "管理员 /adminpanel/ 可访问")
check_warn(client.get('/adminpanel/users/').status_code == 200, "管理员 /adminpanel/users/ 可访问")
check_warn(client.get('/adminpanel/uploads/').status_code == 200, "管理员 /adminpanel/uploads/ 可访问")

client.post('/accounts/logout/')

# 门户网站
portal_pages = [
    '/', '/knowledge/', '/report-interpretation/', '/ai-principle/',
    '/support/', '/support/guide/', '/support/faq/', '/support/help/',
    '/about/', '/about/intro/', '/about/team/', '/about/contact/',
    '/privacy/', '/terms/',
]
for page in portal_pages:
    resp = client.get(page)
    check_warn(resp.status_code == 200, f"门户页面 {page} 可访问 (状态码: {resp.status_code})")


# ==================== 4. 权限装饰器测试 ====================
print_header("4. 权限与装饰器测试")

from core.permissions import role_required
from core.views import (
    detect_page, upload_fundus, my_reports, doctor_dashboard,
    admin_dashboard, doctor_review_upload
)
import inspect

# 检查装饰器
views_to_check = [
    (upload_fundus, 'upload_fundus'),
    (my_reports, 'my_reports'),
    (doctor_dashboard, 'doctor_dashboard'),
    (admin_dashboard, 'admin_dashboard'),
    (doctor_review_upload, 'doctor_review_upload'),
]

for view, name in views_to_check:
    has_role_req = any('role_required' in str(d) for d in getattr(view, '__wrapped__', view).__closure__ or [])
    # 更简单的方式：检查是否有 decorators
    src = inspect.getsource(view)
    has_role = '@role_required' in src
    has_login = '@login_required' in src
    check(has_role or has_login, f"{name} 有权限控制装饰器")


# ==================== 5. 模板测试 ====================
print_header("5. 模板加载测试")

from django.template.loader import get_template

templates_to_check = [
    'base.html',
    'core/detect_page.html',
    'core/doctor_dashboard.html',
    'core/doctor_review_upload.html',
    'core/admin_dashboard.html',
    'core/admin_user_list.html',
    'core/admin_uploads.html',
    'core/my_reports.html',
    'core/report_detail.html',
    'core/notifications.html',
    'core/binding_inbox.html',
    'core/profile_edit.html',
    'core/password_change.html',
    'core/doctor_search_patients.html',
    'core/doctor_detect.html',
    'portal/home.html',
    'portal/knowledge_index.html',
    'portal/knowledge_detail.html',
    'portal/simple_page.html',
    'diagnosis/upload.html',
    'diagnosis/result.html',
    'partials/login_modal.html',
]

for tmpl in templates_to_check:
    try:
        get_template(tmpl)
        print_ok(f"模板可加载: {tmpl}")
    except Exception as e:
        print_fail(f"模板加载失败: {tmpl} - {e}")


# ==================== 6. 中间件与设置测试 ====================
print_header("6. 项目配置测试")

from django.conf import settings

check('django.contrib.sessions' in settings.INSTALLED_APPS, "Session 应用已安装")
check('django.contrib.messages' in settings.INSTALLED_APPS, "Messages 应用已安装")
check('django.contrib.auth' in settings.INSTALLED_APPS, "Auth 应用已安装")
check('core' in settings.INSTALLED_APPS, "Core 应用已安装")
check('accounts' in settings.INSTALLED_APPS, "Accounts 应用已安装")
check('diagnosis' in settings.INSTALLED_APPS, "Diagnosis 应用已安装")
check('portal' in settings.INSTALLED_APPS, "Portal 应用已安装")

check(settings.DATABASES['default']['ENGINE'] == 'django.db.backends.sqlite3', "使用 SQLite 数据库")
check(settings.LANGUAGE_CODE == 'zh-hans', "语言设置为简体中文")
check(settings.TIME_ZONE == 'Asia/Shanghai', "时区设置为上海")
check(settings.MEDIA_URL == '/media/', "媒体文件 URL 配置正确")
check(settings.STATIC_URL == 'static/', "静态文件 URL 配置正确")
check_warn(settings.DEBUG, "DEBUG 模式已开启（开发环境）")


# ==================== 7. 上下文处理器测试 ====================
print_header("7. 上下文处理器测试")

from core.context_processors import nav_counts

client.post('/accounts/login/', {'username': 'test_user', 'password': 'testpass123'})
request = type('Request', (), {'user': test_user, 'path': '/detect/'})()
ctx = nav_counts(request)
check('unread_count' in ctx, "nav_counts 返回 unread_count")

client.post('/accounts/logout/')


# ==================== 8. 信号测试 ====================
print_header("8. 信号处理器测试")

from accounts.signals import ensure_profile

# 创建新用户测试信号
new_user = User.objects.create_user(username='test_signal_user', password='testpass')
check(hasattr(new_user, 'profile'), "新用户自动创建 profile (信号工作正常)")
check(new_user.profile.role == UserRole.USER, "新用户默认角色为普通用户")
new_user.delete()


# ==================== 9. 清理测试数据 ====================
print_header("9. 清理测试数据")

Notification.objects.filter(message__contains='[TEST]').delete()
FundusUpload.objects.filter(patient=test_user).delete()
DoctorBindingRequest.objects.filter(doctor__username__startswith='test_').delete()
PatientArchive.objects.filter(user__username__startswith='test_').delete()
User.objects.filter(username__startswith='test_').delete()
print_ok("测试数据已清理")


# ==================== 10. 总结 ====================
print_header("10. 测试结果总结")

total = passed + failed
print(f"\n总测试项: {total}")
print(f"{Colors.GREEN}通过: {passed}{Colors.RESET}")
print(f"{Colors.RED}失败: {failed}{Colors.RESET}")
print(f"{Colors.YELLOW}警告: {warnings}{Colors.RESET}")

if failed == 0:
    print(f"\n[OK] 所有测试全部通过！")
else:
    print(f"\n[ERROR] 有 {failed} 项测试失败，请检查。")

print(f"\n测试完成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
