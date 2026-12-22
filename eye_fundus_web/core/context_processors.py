from __future__ import annotations

from django.db.models import Count

from .models import Notification


def nav_counts(request):
    """
    顶部导航红点数据：未读通知总数与按类型计数。
    """
    if not getattr(request, "user", None) or not request.user.is_authenticated:
        return {"nav_unread_total": 0, "nav_unread_by_type": {}}

    qs = (
        Notification.objects.filter(recipient=request.user, is_read=False)
        .values("type")
        .annotate(c=Count("id"))
    )
    by_type = {row["type"]: row["c"] for row in qs}
    total = sum(by_type.values())
    return {"nav_unread_total": total, "nav_unread_by_type": by_type}

