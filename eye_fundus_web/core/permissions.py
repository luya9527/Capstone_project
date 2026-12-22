from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from django.contrib import messages
from django.http import HttpRequest, HttpResponse
from django.shortcuts import redirect


def role_required(roles: set[str]):
    """
    简易角色权限装饰器：依赖 UserProfile.role。
    未登录 -> 返回首页并提示登录；角色不匹配 -> 返回首页并提示无权限。
    对于AJAX请求，返回JSON错误响应而不是重定向。
    """

    def decorator(view_func: Callable[..., HttpResponse]):
        @wraps(view_func)
        def _wrapped(request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
            if not request.user.is_authenticated:
                # 检查是否是AJAX请求
                if request.headers.get("X-Requested-With") == "XMLHttpRequest" or "application/json" in (request.headers.get("Accept", "")):
                    from django.http import JsonResponse
                    return JsonResponse({"error": "请先登录"}, status=401)
                messages.info(request, "请先登录")
                return redirect("/")
            role = getattr(getattr(request.user, "profile", None), "role", "user")
            if role not in roles:
                # 检查是否是AJAX请求
                if request.headers.get("X-Requested-With") == "XMLHttpRequest" or "application/json" in (request.headers.get("Accept", "")):
                    from django.http import JsonResponse
                    return JsonResponse({"error": "无权限访问"}, status=403)
                messages.error(request, "无权限访问该页面")
                return redirect("/")
            return view_func(request, *args, **kwargs)

        return _wrapped

    return decorator

