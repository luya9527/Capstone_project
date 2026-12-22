# diagnosis/urls.py
from django.urls import path
from . import views

urlpatterns = [
    path('upload/', views.upload_page, name='upload_page'),  # 上传页面
    path('diagnose/', views.fundus_diagnosis, name='fundus_diagnosis'),  # 推理接口
]