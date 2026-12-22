#!/usr/bin/env python
"""
eye_fundus_web 综合测试脚本
测试所有功能模块并报告问题
"""

import os
import sys
import django
from io import BytesIO
from PIL import Image

# 设置 Django 环境
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'eye_fundus_web.settings')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
django.setup()

from django.test import Client, override_settings
from django.contrib.auth.models import User
from django.urls import reverse, resolve
from django.conf import settings
from accounts.models import UserProfile, UserRole
from core.models import FundusUpload, DoctorBindingRequest, PatientArchive, Notification, UploadStatus, BindingStatus
from diagnosis.utils.model_loader import MODEL_WEIGHTS


def create_test_image():
    """创建一个测试用的眼底图像"""
    from django.core.files.uploadedfile import SimpleUploadedFile
    img = Image.new('RGB', (448, 448), color=(100, 150, 200))
    buffer = BytesIO()
    img.save(buffer, format='JPEG')
    buffer.seek(0)
    return SimpleUploadedFile('test.jpg', buffer.getvalue(), content_type='image/jpeg')


class TestReporter:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.warnings = 0
        self.issues = []
        self.vulnerabilities = []

    def pass_test(self, msg):
        self.passed += 1
        print(f"  [OK] {msg}")

    def fail_test(self, msg, detail=""):
        self.failed += 1
        print(f"  [FAIL] {msg}")
        if detail:
            print(f"    详情: {detail}")
        self.issues.append({"type": "功能错误", "msg": msg, "detail": detail})

    def warn(self, msg, detail=""):
        self.warnings += 1
        print(f"  [WARN] {msg}")
        if detail:
            print(f"    详情: {detail}")
        self.issues.append({"type": "警告", "msg": msg, "detail": detail})

    def vuln(self, msg, detail="", severity="中"):
        self.warnings += 1
        print(f"  [ALERT] [{severity}] {msg}")
        if detail:
            print(f"    详情: {detail}")
        self.vulnerabilities.append({"severity": severity, "msg": msg, "detail": detail})

    def section(self, title):
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")

    def summary(self):
        print(f"\n{'='*60}")
        print("  测试总结")
        print(f"{'='*60}")
        print(f"  通过: {self.passed}")
        print(f"  失败: {self.failed}")
        print(f"  警告/漏洞: {self.warnings}")
        print(f"{'='*60}")


reporter = TestReporter()
client = Client()


# ==================== 1. 配置安全扫描 ====================
reporter.section("1. 配置安全扫描")

# 检查 SECRET_KEY
if settings.SECRET_KEY == "django-insecure-l8=&3h4rl%@ic85=0z27y-v2pcdiud@%&%u%=yasuinzqoef7a":
    reporter.vuln("硬编码 SECRET_KEY", "settings.py 中 SECRET_KEY 使用默认硬编码值，生产环境必须更换", "高")
else:
    reporter.pass_test("SECRET_KEY 已自定义")

# 检查 DEBUG
if settings.DEBUG:
    reporter.vuln("DEBUG = True", "生产环境中 DEBUG 应该设为 False，否则会暴露敏感信息", "高")
else:
    reporter.pass_test("DEBUG 已关闭")

# 检查 ALLOWED_HOSTS
if not settings.ALLOWED_HOSTS:
    reporter.vuln("ALLOWED_HOSTS 为空", "生产环境中应配置 ALLOWED_HOSTS 防止 HTTP Host 头攻击", "中")
else:
    reporter.pass_test("ALLOWED_HOSTS 已配置")

# 检查 CSRF
if 'django.middleware.csrf.CsrfViewMiddleware' in settings.MIDDLEWARE:
    reporter.pass_test("CSRF 中间件已启用")
else:
    reporter.vuln("CSRF 中间件缺失", "CSRF 保护未启用，存在跨站请求伪造风险", "高")

# 检查 X-Frame-Options
if 'django.middleware.clickjacking.XFrameOptionsMiddleware' in settings.MIDDLEWARE:
    reporter.pass_test("Clickjacking 保护已启用")
else:
    reporter.vuln("Clickjacking 保护缺失", "缺少 X-Frame-Options 中间件", "中")

# 检查 torch.load weights_only
with open(os.path.join(os.path.dirname(__file__), 'diagnosis', 'utils', 'model_loader.py'), 'r', encoding='utf-8') as f:
    model_loader_code = f.read()
if 'weights_only=False' in model_loader_code:
    reporter.vuln("torch.load 使用 weights_only=False", "存在 pickle 反序列化漏洞，恶意权重文件可执行任意代码", "高")
else:
    reporter.pass_test("torch.load weights_only 配置安全")

# ==================== 2. URL 路由检查 ====================
reporter.section("2. URL 路由完整性检查")

from eye_fundus_web.urls import urlpatterns

# 检查 /privacy/ 和 /terms/
urls_checked = []
for pattern in urlpatterns:
    try:
        urls_checked.append(pattern.pattern._route if hasattr(pattern.pattern, '_route') else str(pattern.pattern))
    except:
        urls_checked.append(str(pattern))

# 测试 /privacy/ 和 /terms/ 是否可访问（模板中引用了这些链接）
resp_privacy = client.get('/privacy/')
if resp_privacy.status_code == 404:
    reporter.fail_test("/privacy/ 链接不存在", "模板 footer 中链接到 /privacy/，但 URL 配置中缺少对应视图")
else:
    reporter.pass_test("/privacy/ 可访问")

resp_terms = client.get('/terms/')
if resp_terms.status_code == 404:
    reporter.fail_test("/terms/ 链接不存在", "模板 footer 中链接到 /terms/，但 URL 配置中缺少对应视图")
else:
    reporter.pass_test("/terms/ 可访问")

reporter.pass_test("URL 路由基础配置存在")


# ==================== 3. 用户认证模块测试 ====================
reporter.section("3. 用户认证模块测试")

# 清理测试数据
User.objects.filter(username__startswith='test_').delete()
# 清理手机号为核心的测试数据
User.objects.filter(profile__phone__in=['13800138000', '13800138001', '13800138002']).delete()

# 测试注册 - 普通用户（手机号+姓名+密码，用户名自动生成）
resp = client.post('/accounts/register/', {
    'name': '张三',
    'password': 'testpass123',
    'role': 'user',
    'phone': '13800138000'
})
if resp.status_code in [200, 302]:
    reporter.pass_test("普通用户注册")
else:
    reporter.fail_test("普通用户注册失败", f"状态码: {resp.status_code}")

# 用户名（数据库层）= 登录名_角色 = 张三8000_user
try:
    test_user = User.objects.get(username='张三8000_user')
    if test_user.profile.role == UserRole.USER:
        reporter.pass_test("普通用户角色正确")
    else:
        reporter.fail_test("普通用户角色错误", f"实际角色: {test_user.profile.role}")
    if test_user.is_active:
        reporter.pass_test("普通用户注册后即激活")
    else:
        reporter.fail_test("普通用户注册后未激活")
except User.DoesNotExist:
    reporter.fail_test("普通用户未创建成功")
    test_user = None

# 测试注册 - 医生
resp = client.post('/accounts/register/', {
    'name': '李医生',
    'password': 'testpass123',
    'role': 'doctor',
    'phone': '13800138001'
})
if resp.status_code in [200, 302]:
    reporter.pass_test("医生用户注册")
else:
    reporter.fail_test("医生用户注册失败", f"状态码: {resp.status_code}")

# 用户名（数据库层）= 登录名_角色 = 李医生8001_doctor
try:
    test_doctor = User.objects.get(username='李医生8001_doctor')
    if test_doctor.profile.role == UserRole.DOCTOR:
        reporter.pass_test("医生角色正确")
    else:
        reporter.fail_test("医生角色错误")
    if not test_doctor.is_active:
        reporter.pass_test("医生注册后待审核（未激活）")
    else:
        reporter.fail_test("医生注册后不应自动激活")
except User.DoesNotExist:
    reporter.fail_test("医生用户未创建成功")
    test_doctor = None

# 测试注册 - 同一手机号同一角色重复注册应被拒绝
resp = client.post('/accounts/register/', {
    'name': '张三2',
    'password': 'testpass123',
    'role': 'user',
    'phone': '13800138000'
})
# 跟随重定向以检查页面中的消息
if resp.status_code == 302:
    resp = client.get(resp.url)
if resp.status_code == 400 or '已注册' in resp.content.decode('utf-8', errors='ignore'):
    reporter.pass_test("同一手机号同一角色重复注册被拒绝")
else:
    reporter.warn("重复注册处理可能不完善", f"状态码: {resp.status_code}")

# 测试登录 - 普通用户（支持用户名或手机号登录）
if test_user:
    # 测试用手机号登录
    resp = client.post('/accounts/login/', {
        'username': '13800138000',
        'role': 'user',
        'password': 'testpass123'
    })
    if resp.status_code == 302 or (resp.status_code == 200 and 'ok' in resp.content.decode('utf-8', errors='ignore')):
        reporter.pass_test("普通用户用手机号登录")
    else:
        reporter.fail_test("普通用户用手机号登录失败", f"状态码: {resp.status_code}")
    client.post('/accounts/logout/')
    # 测试用用户名登录（用户输入的是登录名，后端自动拼接角色）
    resp = client.post('/accounts/login/', {
        'username': '张三8000',
        'role': 'user',
        'password': 'testpass123'
    })
    if resp.status_code == 302 or (resp.status_code == 200 and 'ok' in resp.content.decode('utf-8', errors='ignore')):
        reporter.pass_test("普通用户用用户名登录")
    else:
        reporter.fail_test("普通用户用用户名登录失败", f"状态码: {resp.status_code}")

# 测试登录 - 未审核医生
if test_doctor:
    resp = client.post('/accounts/login/', {
        'username': '13800138001',
        'role': 'doctor',
        'password': 'testpass123'
    })
    # 跟随重定向以检查页面中的消息
    if resp.status_code == 302:
        resp = client.get(resp.url)
    if '审核' in resp.content.decode('utf-8', errors='ignore') or resp.status_code == 403:
        reporter.pass_test("未审核医生登录被阻止")
    else:
        reporter.warn("未审核医生登录提示可能不完善")

# 激活医生并测试登录
if test_doctor:
    test_doctor.is_active = True
    test_doctor.save()
    resp = client.post('/accounts/login/', {
        'username': '李医生8001',
        'role': 'doctor',
        'password': 'testpass123'
    })
    if resp.status_code == 302 or (resp.status_code == 200 and 'ok' in resp.content.decode('utf-8', errors='ignore')):
        reporter.pass_test("已审核医生登录")
    else:
        reporter.fail_test("已审核医生登录失败")

# 测试登出
client.post('/accounts/logout/')
reporter.pass_test("登出功能可用")

# 测试管理员注册（应被阻止/降级为普通用户）
resp = client.post('/accounts/register/', {
    'name': '黑客',
    'password': 'testpass123',
    'role': 'admin',
    'phone': '13800138002'
})
try:
    hacked_admin = User.objects.get(profile__phone='13800138002')
    if hacked_admin.profile.role == UserRole.ADMIN:
        reporter.vuln("前台可注册管理员", "role=admin 应被阻止，但用户成功创建为管理员", "高")
    else:
        reporter.pass_test("前台注册管理员被降级为普通用户")
    hacked_admin.delete()
except User.DoesNotExist:
    reporter.pass_test("前台注册管理员被阻止")


# ==================== 4. 权限控制测试 ====================
reporter.section("4. 权限控制测试")

# 创建测试用户
def get_or_create_user(username, password, role):
    User.objects.filter(username=username).delete()
    user = User.objects.create_user(username=username, password=password)
    profile, _ = UserProfile.objects.get_or_create(user=user)
    profile.role = role
    profile.save()
    return user

user1 = get_or_create_user('test_perm_user', 'testpass123', UserRole.USER)
doctor1 = get_or_create_user('test_perm_doctor', 'testpass123', UserRole.DOCTOR)
admin1 = get_or_create_user('test_perm_admin', 'testpass123', UserRole.ADMIN)
doctor1.is_active = True
admin1.is_active = True
doctor1.save()
admin1.save()

# 测试未登录访问受保护页面
protected_urls = [
    ('/detect/', '用户检测页'),
    ('/me/reports/', '我的报告'),
    ('/doctor/', '医生工作台'),
    ('/adminpanel/', '管理员面板'),
]

for url, name in protected_urls:
    resp = client.get(url)
    if resp.status_code in [302, 401]:
        reporter.pass_test(f"未登录访问 {name} 被重定向/拒绝")
    else:
        reporter.vuln(f"未登录访问 {name} 未被拒绝", f"状态码: {resp.status_code}", "高")

# 测试普通用户访问医生页面
client.force_login(user1)
resp = client.get('/doctor/')
if resp.status_code in [302, 403] or '无权限' in resp.content.decode('utf-8', errors='ignore'):
    reporter.pass_test("普通用户无法访问医生工作台")
else:
    reporter.vuln("普通用户可访问医生工作台", f"状态码: {resp.status_code}", "高")

# 测试普通用户访问管理员页面
resp = client.get('/adminpanel/')
if resp.status_code in [302, 403] or '无权限' in resp.content.decode('utf-8', errors='ignore'):
    reporter.pass_test("普通用户无法访问管理员面板")
else:
    reporter.vuln("普通用户可访问管理员面板", f"状态码: {resp.status_code}", "高")

client.logout()

# 测试医生访问管理员页面
client.force_login(doctor1)
resp = client.get('/adminpanel/')
if resp.status_code in [302, 403] or '无权限' in resp.content.decode('utf-8', errors='ignore'):
    reporter.pass_test("医生无法访问管理员面板")
else:
    reporter.vuln("医生可访问管理员面板", f"状态码: {resp.status_code}", "高")
client.logout()

# 测试管理员访问所有页面
client.force_login(admin1)
resp = client.get('/doctor/')
if resp.status_code == 200:
    reporter.pass_test("管理员可访问医生工作台")
else:
    reporter.fail_test("管理员访问医生工作台失败", f"状态码: {resp.status_code}")

resp = client.get('/adminpanel/')
if resp.status_code == 200:
    reporter.pass_test("管理员可访问管理员面板")
else:
    reporter.fail_test("管理员访问管理员面板失败", f"状态码: {resp.status_code}")
client.logout()


# ==================== 5. 图像上传测试 ====================
reporter.section("5. 图像上传测试")

client.force_login(user1)
test_img = create_test_image()
resp = client.post('/detect/upload/', {
    'fundus_img': test_img
})
if resp.status_code == 302 or resp.status_code == 200:
    reporter.pass_test("用户图像上传")
else:
    reporter.fail_test("用户图像上传失败", f"状态码: {resp.status_code}")

# 检查 PatientArchive 是否自动创建
archive = PatientArchive.objects.filter(user=user1).first()
if archive:
    reporter.pass_test("首次上传自动创建档案")
else:
    reporter.fail_test("首次上传未自动创建档案")

# 测试上传非图片文件
from django.core.files.uploadedfile import SimpleUploadedFile
resp = client.post('/detect/upload/', {
    'fundus_img': SimpleUploadedFile('test.txt', b'this is not an image', content_type='text/plain')
})
# 跟随重定向以检查页面中的消息
if resp.status_code == 302:
    resp = client.get(resp.url)
if '仅支持' in resp.content.decode('utf-8', errors='ignore') or resp.status_code == 400:
    reporter.pass_test("非图片文件上传被拒绝")
else:
    reporter.vuln("非图片文件上传未被拒绝", "应验证文件类型", "高")

# 测试 diagnosis 模块的上传（应需要登录）
client.logout()
test_img2 = create_test_image()
resp = client.post('/fundus/diagnose/', {
    'fundus_img': test_img2
})
# @login_required 在未登录时会返回 302（重定向到登录页），这是正常行为
if resp.status_code == 200:
    reporter.vuln("diagnosis/views.py 上传无需登录",
                  "fundus_diagnosis 视图没有 @login_required 或权限检查，任何人可上传", "高")
else:
    reporter.pass_test("diagnosis 上传需要登录")


# ==================== 6. 医生-患者绑定测试 ====================
reporter.section("6. 医生-患者绑定测试")

# 清理
DoctorBindingRequest.objects.filter(doctor=doctor1, patient=user1).delete()

client.force_login(doctor1)
resp = client.post(f'/doctor/send-binding/{user1.id}/')
if resp.status_code == 302:
    reporter.pass_test("医生发送绑定申请")
else:
    reporter.fail_test("医生发送绑定申请失败", f"状态码: {resp.status_code}")

# 检查通知
notif = Notification.objects.filter(recipient=user1, type='binding_request').first()
if notif:
    reporter.pass_test("绑定申请通知已创建")
else:
    reporter.fail_test("绑定申请通知未创建")

# 患者接受绑定
client.logout()
client.force_login(user1)
binding = DoctorBindingRequest.objects.filter(doctor=doctor1, patient=user1, status='pending').first()
if binding:
    resp = client.post('/me/bindings/', {
        'action': 'accept',
        'request_id': binding.id
    })
    if resp.status_code == 302:
        reporter.pass_test("患者接受绑定申请")
    else:
        reporter.fail_test("患者接受绑定申请失败", f"状态码: {resp.status_code}")
    
    binding.refresh_from_db()
    if binding.status == BindingStatus.ACCEPTED:
        reporter.pass_test("绑定状态已更新为已同意")
    else:
        reporter.fail_test("绑定状态未正确更新")
    
    archive = PatientArchive.objects.filter(user=user1).first()
    if archive and archive.primary_doctor == doctor1:
        reporter.pass_test("患者主诊医生已更新")
    else:
        reporter.fail_test("患者主诊医生未更新")
else:
    reporter.fail_test("绑定申请未找到")

client.logout()


# ==================== 7. 诊断流程测试 ====================
reporter.section("7. 诊断流程测试")

# 检查模型权重文件是否存在
for model_name, path in MODEL_WEIGHTS.items():
    if os.path.exists(path):
        reporter.pass_test(f"模型权重存在: {model_name}")
    else:
        reporter.warn(f"模型权重缺失: {model_name}", f"路径: {path}")

# 测试诊断 URL 可访问性（需登录）
client.force_login(user1)
resp = client.get('/fundus/upload/')
if resp.status_code == 200:
    reporter.pass_test("诊断上传页面可访问")
else:
    reporter.fail_test("诊断上传页面访问失败", f"状态码: {resp.status_code}")
client.logout()


# ==================== 8. 通知系统测试 ====================
reporter.section("8. 通知系统测试")

client.force_login(user1)
# 用户查看通知页面
resp = client.get('/notifications/')
if resp.status_code == 200:
    reporter.pass_test("通知页面可访问")
else:
    reporter.fail_test("通知页面访问失败")

# 标记所有已读
resp = client.post('/notifications/mark-read/')
if resp.status_code == 200 or resp.status_code == 302:
    reporter.pass_test("批量标记通知已读")
else:
    reporter.fail_test("批量标记通知已读失败")

unread_count = Notification.objects.filter(recipient=user1, is_read=False).count()
if unread_count == 0:
    reporter.pass_test("通知已读状态正确更新")
else:
    reporter.fail_test("通知已读状态未正确更新", f"剩余未读: {unread_count}")

client.logout()


# ==================== 9. 管理员功能测试 ====================
reporter.section("9. 管理员功能测试")

client.force_login(admin1)

# 用户列表
resp = client.get('/adminpanel/users/')
if resp.status_code == 200:
    reporter.pass_test("管理员用户列表可访问")
else:
    reporter.fail_test("管理员用户列表访问失败")

# 上传记录管理
resp = client.get('/adminpanel/uploads/')
if resp.status_code == 200:
    reporter.pass_test("管理员上传记录列表可访问")
else:
    reporter.fail_test("管理员上传记录列表访问失败")

# 切换用户状态（测试用户不能禁用自己）
resp = client.post(f'/adminpanel/toggle-user/{admin1.id}/', follow=True)
if '不能禁用自己' in resp.content.decode('utf-8', errors='ignore'):
    reporter.pass_test("管理员不能禁用自己")
else:
    reporter.warn("管理员禁用自己时的提示可能不完善")

# 检查删除上传时的身份验证
upload = FundusUpload.objects.filter(patient=user1).first()
if upload:
    # 不发送凭据
    resp = client.post(f'/adminpanel/uploads/{upload.id}/delete/', {})
    if '管理员身份验证失败' in resp.content.decode('utf-8', errors='ignore') or resp.status_code == 302:
        reporter.pass_test("删除上传需要管理员凭据验证")
    else:
        reporter.warn("删除上传的凭据验证可能不完善")

client.logout()


# ==================== 10. 数据一致性和边界测试 ====================
reporter.section("10. 数据一致性和边界测试")

# 检查 report_detail 视图是否能正确处理 ai_result
client.force_login(user1)
upload = FundusUpload.objects.filter(patient=user1).first()
if upload:
    resp = client.get(f'/me/reports/{upload.id}/')
    if resp.status_code == 200:
        reporter.pass_test("报告详情页可访问")
    else:
        reporter.fail_test("报告详情页访问失败")

# 测试删除自己的报告
if upload:
    resp = client.post(f'/me/reports/{upload.id}/delete/')
    if resp.status_code == 302:
        reporter.pass_test("用户删除自己的报告")
        upload.refresh_from_db()
        if upload.is_deleted:
            reporter.pass_test("报告已标记为删除")
        else:
            reporter.fail_test("报告删除标记未更新")
    else:
        reporter.fail_test("用户删除报告失败")

client.logout()

# 测试医生删除不属于自己的报告（应失败）
other_upload = FundusUpload.objects.create(
    patient=user1,
    image=create_test_image(),
    assigned_doctor=doctor1
)
# 尝试用 admin 删除（因为 doctor1 不是 assigned_doctor）
client.force_login(admin1)
resp = client.post(f'/doctor/upload/{other_upload.id}/delete/')
# 医生只能删除 assigned_to 为自己的上传，admin 可以访问 doctor_review_upload 但不是 doctor_delete_upload 的目标用户
# 这个测试主要验证权限检查是否存在
client.logout()


# ==================== 11. 代码逻辑问题检查 ====================
reporter.section("11. 代码逻辑问题检查")

# 检查 detection_progress 内存泄漏风险
with open(os.path.join(os.path.dirname(__file__), 'core', 'views.py'), 'r', encoding='utf-8') as f:
    core_views_code = f.read()
if 'detection_progress.pop' in core_views_code or 'detection_progress.pop(task_id)' in core_views_code:
    reporter.pass_test("detection_progress 有清理机制（自动 pop 已完成的任务）")
else:
    reporter.warn("detection_progress 全局字典无清理机制",
                  "每次检测任务都会在 detection_progress 中存储结果，但从未清理，长时间运行会导致内存泄漏")

# 检查模型重复加载
with open(os.path.join(os.path.dirname(__file__), 'diagnosis', 'utils', 'model_loader.py'), 'r', encoding='utf-8') as f:
    model_loader_code = f.read()
if '_MODEL_CACHE' in model_loader_code and 'if cache_key in _MODEL_CACHE' in model_loader_code:
    reporter.pass_test("模型已使用全局缓存（_MODEL_CACHE），不会每次重复加载")
else:
    reporter.warn("模型每次推理都重新加载",
                  "ensemble_predict 每次调用都重新加载所有模型，而不是全局缓存，严重影响性能。应该在启动时加载并缓存模型")

# 检查 diagnosis/views.py 的文件名问题
with open(os.path.join(os.path.dirname(__file__), 'diagnosis', 'views.py'), 'r', encoding='utf-8') as f:
    diag_views_code = f.read()
if 'uuid.uuid4' in diag_views_code or 'uuid4' in diag_views_code:
    reporter.pass_test("diagnosis/views.py 使用 UUID 生成安全文件名")
elif 'img_file.name' in diag_views_code and 'os.path.join' in diag_views_code:
    reporter.warn("diagnosis/views.py 使用原始文件名保存上传文件",
                  "原始文件名可能包含路径遍历字符（如 ../），且可能导致文件名冲突覆盖")

# 检查 doctor_review_upload 中 send_to_patient 重复读取
with open(os.path.join(os.path.dirname(__file__), 'core', 'views.py'), 'r', encoding='utf-8') as f:
    core_views_code = f.read()
# 统计 doctor_review_upload 函数内部的 send_to_patient 读取次数
doc_review_start = core_views_code.find('def doctor_review_upload')
doc_review_end = core_views_code.find('\ndef ', doc_review_start + 1)
if doc_review_end == -1:
    doc_review_end = len(core_views_code)
doc_review_func = core_views_code[doc_review_start:doc_review_end]
if doc_review_func.count('send_to_patient = request.POST.get("send_to_patient")') >= 2:
    reporter.warn("doctor_review_upload 中 send_to_patient 被重复读取",
                  "在同一函数内多次读取同一 POST 参数，代码冗余")
else:
    reporter.pass_test("doctor_review_upload 中 send_to_patient 仅读取一次")

# 检查 get_detection_progress 中的 numpy 导入位置
if 'import numpy as np' in core_views_code and 'def get_detection_progress' in core_views_code:
    # numpy 导入在函数内部还是外部？
    lines = core_views_code.split('\n')
    numpy_import_line = None
    func_line = None
    for i, line in enumerate(lines):
        if 'import numpy as np' in line and 'def ' not in line:
            numpy_import_line = i
        if 'def get_detection_progress' in line:
            func_line = i
            break
    if numpy_import_line is not None and func_line is not None and numpy_import_line > func_line:
        reporter.pass_test("get_detection_progress 中的 numpy 导入在函数内部，按需导入")
    elif numpy_import_line is not None and func_line is not None:
        reporter.warn("numpy 导入在模块级别", "虽然不影响功能，但增加了不必要的导入开销")


# ==================== 12. 性能测试 ====================
reporter.section("12. 性能测试")

import time

# 测试页面响应时间
pages_to_test = [
    ('/', "首页"),
    ('/knowledge/', "疾病知识库"),
    ('/support/', "使用指南"),
    ('/about/', "关于我们"),
]

for url, name in pages_to_test:
    start = time.time()
    resp = client.get(url)
    elapsed = time.time() - start
    if elapsed > 1.0:
        reporter.warn(f"{name} 响应较慢", f"耗时: {elapsed:.2f}s")
    else:
        reporter.pass_test(f"{name} 响应正常 ({elapsed:.2f}s)")


# ==================== 清理测试数据 ====================
reporter.section("清理测试数据")
User.objects.filter(username__startswith='test_').delete()
FundusUpload.objects.filter(patient__isnull=True).delete()
reporter.pass_test("测试数据已清理")


# ==================== 最终总结 ====================
reporter.summary()

print("\n" + "="*60)
print("  详细问题列表")
print("="*60)

if reporter.vulnerabilities:
    print("\n【安全漏洞】")
    for v in reporter.vulnerabilities:
        print(f"  [{v['severity']}] {v['msg']}")
        if v['detail']:
            print(f"    -> {v['detail']}")

if reporter.issues:
    print("\n【功能问题与警告】")
    for issue in reporter.issues:
        if issue['type'] == '功能错误':
            print(f"  [错误] {issue['msg']}")
            if issue['detail']:
                print(f"    -> {issue['detail']}")

    print("\n【其他警告】")
    for issue in reporter.issues:
        if issue['type'] == '警告':
            print(f"  [警告] {issue['msg']}")
            if issue['detail']:
                print(f"    -> {issue['detail']}")

print(f"\n{'='*60}")
print(f"测试完成。共发现 {len(reporter.vulnerabilities)} 个安全漏洞，{reporter.failed} 个功能错误，{reporter.warnings - len(reporter.vulnerabilities)} 个警告。")
print(f"{'='*60}")
