from __future__ import annotations

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.http import JsonResponse
from django.shortcuts import redirect
from django.views.decorators.http import require_http_methods

from .models import UserRole


def _wants_json(request) -> bool:
    accept = request.headers.get("Accept", "")
    return "application/json" in accept or request.headers.get("X-Requested-With") == "XMLHttpRequest"


@require_http_methods(["POST"])
def login_view(request):
    """
    登录：支持用户名或手机号登录，必须选择角色类型
    """
    account = (request.POST.get("username") or "").strip()
    password = request.POST.get("password") or ""
    role = (request.POST.get("role") or "").strip()
    next_url = request.POST.get("next") or request.GET.get("next") or "/"

    if not account or not password or not role:
        if _wants_json(request):
            return JsonResponse({"ok": False, "msg": "请输入账号/手机号、密码并选择角色类型"}, status=400)
        messages.error(request, "请输入账号/手机号、密码并选择角色类型")
        return redirect(next_url)

    # 依次尝试三种方式查找用户：
    # 1) 旧账号直接按 username + role 查找（如 hong/admin, 123/user）
    # 2) 新账号按 登录名_角色 查找（如 张三8000_user）
    # 3) 按手机号 + role 查找
    user = None

    # 方式1：直接 username + role（兼容旧账号）
    try:
        user = User.objects.get(username=account, profile__role=role)
    except User.DoesNotExist:
        # 方式2：登录名_角色（新账号的简化登录名）
        try:
            user = User.objects.get(username=f"{account}_{role}")
        except User.DoesNotExist:
            # 方式3：手机号 + role
            if len(account) == 11 and account.isdigit():
                try:
                    user = User.objects.get(profile__phone=account, profile__role=role)
                except User.DoesNotExist:
                    pass

    if user is None:
        if _wants_json(request):
            return JsonResponse({"ok": False, "msg": "账号、手机号或角色类型错误"}, status=400)
        messages.error(request, "账号、手机号或角色类型错误")
        return redirect(next_url)

    # 验证密码
    user = authenticate(request, username=user.username, password=password)
    if user is None:
        if _wants_json(request):
            return JsonResponse({"ok": False, "msg": "密码错误"}, status=400)
        messages.error(request, "密码错误")
        return redirect(next_url)

    if not user.is_active:
        try:
            if user.profile.role == UserRole.DOCTOR:
                msg = "账号待审核，请联系管理员审核后再登录"
            else:
                msg = "账号已被禁用"
        except AttributeError:
            msg = "账号已被禁用"
        if _wants_json(request):
            return JsonResponse({"ok": False, "msg": msg}, status=403)
        messages.error(request, msg)
        return redirect("/")

    login(request, user)
    if _wants_json(request):
        return JsonResponse({"ok": True})
    return redirect(next_url)


@require_http_methods(["POST"])
def register_view(request):
    """
    注册：用手机号+姓名+密码+角色注册
    登录名 = 姓名+手机尾号后4位（不同角色下可复用）
    数据库 username = 登录名_角色（保证Django唯一性）
    同一角色下一个手机号只能注册一个账号
    """
    phone = (request.POST.get("phone") or "").strip()
    name = (request.POST.get("name") or "").strip()
    password = request.POST.get("password") or ""
    role = (request.POST.get("role") or UserRole.USER).strip()
    next_url = request.POST.get("next") or request.GET.get("next") or "/"

    if not phone or not name or not password:
        if _wants_json(request):
            return JsonResponse({"ok": False, "msg": "请输入手机号、姓名和密码"}, status=400)
        messages.error(request, "请输入手机号、姓名和密码")
        return redirect(next_url)

    # 手机号格式基础验证
    if len(phone) != 11 or not phone.isdigit():
        if _wants_json(request):
            return JsonResponse({"ok": False, "msg": "请输入有效的11位手机号"}, status=400)
        messages.error(request, "请输入有效的11位手机号")
        return redirect(next_url)

    # 管理员不能通过前台注册
    if role not in {UserRole.USER, UserRole.DOCTOR} or role == UserRole.ADMIN:
        role = UserRole.USER

    # 同一角色下手机号唯一
    existing_same_role = User.objects.filter(
        profile__phone=phone,
        profile__role=role
    ).first()
    if existing_same_role:
        role_display = "普通用户" if role == UserRole.USER else "医生"
        msg = f"该手机号已注册过{role_display}账号"
        if _wants_json(request):
            return JsonResponse({"ok": False, "msg": msg}, status=400)
        messages.error(request, msg)
        return redirect(next_url)

    # 生成登录名：姓名+手机尾号后4位
    phone_suffix = phone[-4:]
    base_login_name = f"{name}{phone_suffix}"

    # 数据库用户名 = 登录名_角色（保证Django层面唯一）
    username = f"{base_login_name}_{role}"
    suffix = 1
    while User.objects.filter(username=username).exists():
        # 极端情况：不同手机号、同姓名、同尾号、同角色，登录名加序号
        base_login_name = f"{name}{phone_suffix}_{suffix}"
        username = f"{base_login_name}_{role}"
        suffix += 1

    # 创建用户
    if role == UserRole.DOCTOR:
        user = User.objects.create_user(
            username=username,
            password=password,
            first_name=name,
            is_active=False
        )
        tip = "医生账号注册成功，请等待管理员审核后再登录。"
    else:
        user = User.objects.create_user(
            username=username,
            password=password,
            first_name=name
        )
        tip = "注册成功，已自动登录。"

    # 确保用户资料存在
    from .models import UserProfile
    gender = (request.POST.get("gender") or "male").strip()
    profile, _ = UserProfile.objects.get_or_create(
        user=user,
        defaults={"role": role, "nickname": name, "phone": phone, "gender": gender}
    )
    profile.role = role
    profile.phone = phone
    profile.gender = gender
    profile.save()

    if role == UserRole.DOCTOR:
        if _wants_json(request):
            return JsonResponse({"ok": True, "pending": True, "msg": tip, "username": base_login_name})
        messages.success(request, tip)
        return redirect(next_url)

    login(request, user)
    if _wants_json(request):
        return JsonResponse({"ok": True, "pending": False, "username": base_login_name})
    messages.success(request, tip)
    return redirect(next_url)


@require_http_methods(["POST"])
def logout_view(request):
    logout(request)
    if _wants_json(request):
        return JsonResponse({"ok": True})
    return redirect("/")
