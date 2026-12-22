from django.apps import AppConfig


class DiagnosisConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "diagnosis"

    def ready(self):
        """Django 启动时预加载 AI 模型到缓存"""
        import os
        import sys

        # 避免在 migrate / collectstatic 等管理命令时触发
        is_server = (
            'runserver' in sys.argv
            or 'gunicorn' in sys.argv[0]
            or 'daphne' in sys.argv[0]
        )
        if not is_server:
            return

        # Django runserver 的 autoreloader 会启动两个进程：
        #   - 主进程（监控文件变化）: RUN_MAIN 未设置
        #   - 子进程（实际服务请求）: RUN_MAIN='true'
        # 只在实际服务的进程中加载模型，避免日志重复。
        # 使用 --noreload 时 RUN_MAIN 未设置，由唯一进程加载。
        if 'runserver' in sys.argv and os.environ.get('RUN_MAIN') != 'true':
            return

        from diagnosis.utils.model_loader import preload_models
        preload_models()
