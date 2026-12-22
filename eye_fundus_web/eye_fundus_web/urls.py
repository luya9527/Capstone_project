"""eye_fundus_web URL Configuration

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/4.1/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""

# fundus_web/urls.py
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),
    path('fundus/', include('diagnosis.urls')),  # 挂载诊断模块：访问http://localhost:8000/fundus/upload/
    path("", include("portal.urls")),
    path("accounts/", include("accounts.urls")),
    path("", include("core.urls")),
]

# 始终挂载媒体文件路由（本项目无Nginx，需要Django直接提供媒体文件）
urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)