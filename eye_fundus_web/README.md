# Eye Fundus Web - 眼底图像智能诊断系统

基于Django的眼底图像智能诊断系统，提供医生和患者用户界面，支持上传眼底图像、智能诊断、报告生成和管理功能。

## 📋 项目概述

本项目是一个基于 **Django + PyTorch** 的眼底图像智能诊断 Web 平台，提供以下核心能力：

- **患者端**：上传眼底图片、查看 AI 初筛结果与医生诊断报告、管理绑定医生
- **医生端**：审核患者上传图片、运行多模型 AI 推理、生成诊断报告、管理患者绑定
- **管理端**：用户管理、上传记录管理、数据统计、账号注销（需密码确认）
- **AI 诊断**：Swin + EfficientNetV2 + ConvNeXt 三模型集成预测，支持 AMD/DR 分级
- **门户页面**：疾病知识库、检测报告解读、AI 技术原理、隐私政策、使用条款

## 🛠️ 技术栈

| 层级 | 技术 | 版本 |
|------|------|------|
| 前端 | HTML5 + Tailwind CSS (CDN) + JavaScript | - |
| 后端 | Django | 5.0.6 |
| 后端 | Python | 3.12+ |
| 数据库 | SQLite3 | 3.40+ |
| 深度学习 | PyTorch | 2.5.1+cu121 |
| 图像处理 | OpenCV | 4.8+ |
| 模型库 | timm | 0.9+ |

## 📁 目录结构

```
eye_fundus_web/
├── accounts/              # 用户账户管理
│   ├── management/        # 管理命令
│   ├── migrations/        # 数据库迁移文件
│   ├── __init__.py
│   ├── admin.py           # 后台管理配置
│   ├── apps.py            # 应用配置
│   ├── models.py          # 用户模型（UserProfile）
│   ├── signals.py         # 信号处理（自动创建profile）
│   ├── tests.py           # 测试文件
│   ├── urls.py            # URL配置
│   └── views.py           # 视图函数（注册/登录/登出）
├── core/                  # 核心功能
│   ├── migrations/        # 数据库迁移文件
│   ├── templatetags/      # 模板标签
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── context_processors.py  # 上下文处理器（通知计数）
│   ├── models.py          # 核心模型（FundusUpload, Notification等）
│   ├── permissions.py     # 权限管理（@role_required装饰器）
│   ├── tests.py
│   ├── urls.py
│   └── views.py           # 核心视图函数
├── diagnosis/             # 诊断功能
│   ├── model_files/       # 模型文件
│   ├── models/            # 模型定义
│   ├── templates/         # 诊断相关模板
│   ├── utils/             # 工具函数
│   │   ├── model_loader.py  # 模型加载与推理
│   │   └── preprocess.py  # 图像预处理
│   ├── weights/           # 模型权重（Swin/EfficientNetV2/ConvNeXt）
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── models.py
│   ├── tests.py
│   ├── urls.py
│   └── views.py           # 诊断视图函数
├── eye_fundus_web/        # 项目配置
│   ├── __init__.py
│   ├── asgi.py            # ASGI配置
│   ├── settings.py        # 项目设置
│   ├── urls.py            # 项目URL配置
│   └── wsgi.py            # WSGI配置
├── media/                 # 媒体文件
│   ├── disease_images/    # 疾病示例图像
│   └── fundus_uploads/    # 上传的眼底图像
├── portal/                # 门户网站
│   ├── migrations/        # 数据库迁移文件
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── models.py          # 门户模型
│   ├── tests.py
│   ├── urls.py
│   └── views.py           # 门户视图函数
├── static/                # 静态文件
├── templates/             # 模板文件
│   ├── core/              # 核心模板
│   ├── partials/          # 部分模板
│   ├── portal/            # 门户模板
│   └── base.html          # 基础模板
├── db.sqlite3             # SQLite数据库
├── manage.py              # 管理脚本
├── run_comprehensive_tests.py  # 综合测试脚本
└── comprehensive_web_test.py   # Web功能测试脚本
```

## 🔑 核心功能

### 1. 用户管理
- **角色系统**: 管理员、医生、普通用户
- **用户注册和登录**（支持手机号/用户名登录）
- **个人资料管理**
- **密码修改**

### 2. 眼底图像上传和管理
- **支持多种格式**: JPG、JPEG、PNG
- **上传队列管理**
- **历史记录查看**
- **报告管理**

### 3. 智能诊断
- **模型融合**: 结合Swin、EfficientNetV2和ConvNeXt模型
- **多疾病检测**: 健康样本、DR、AMD、青光眼、近视、RVO、LASIK斑、高血压视网膜病变、其他疾病
- **分级诊断**: DR和AMD的严重程度分级
- **实时进度显示**

### 4. 报告生成和管理
- **自动报告生成**
- **医生审核和修改**
- **患者报告查看**
- **通知系统**（7种通知类型）

### 5. 医生-患者绑定
- **绑定申请与审核**
- **解绑申请与处理**
- **患者管理**

### 6. 通知系统
| 通知类型 | 触发时机 | 接收者 |
|---------|---------|-------|
| BINDING_REQUEST | 医生发送绑定申请 | 患者 |
| BINDING_ACCEPTED | 患者接受绑定 | 医生 |
| UNBINDING_REQUEST | 医生发送解绑申请 | 患者 |
| UNBINDING_ACCEPTED | 患者同意解绑 | 医生 |
| UNBINDING_REJECTED | 患者拒绝解绑 | 医生 |
| NEW_UPLOAD | 患者上传图像 | 医生 |
| NEW_REPORT | 医生生成报告 | 患者 |

## 🚀 运行环境

### 依赖项
```bash
pip install -r requirements.txt
```

### 安装和运行
1. 安装依赖项: `pip install -r requirements.txt`
2. 初始化数据库: `python manage.py migrate`
3. 创建超级用户: `python manage.py createsuperuser`
4. 启动开发服务器: `python manage.py runserver`

### 访问地址
- 首页: http://localhost:8000/
- 管理后台: http://localhost:8000/admin/
- Django管理: http://localhost:8000/adminpanel/

## 📊 测试

### 运行综合测试
```bash
python run_comprehensive_tests.py
```

### 测试覆盖范围
1. 安全扫描（SECRET_KEY、DEBUG、CSRF、Clickjacking）
2. URL路由完整性检查
3. 用户认证模块测试（注册/登录/登出）
4. 权限控制测试（角色访问限制）
5. 图像上传测试
6. 医生-患者绑定测试
7. 诊断流程测试
8. 通知系统测试
9. 管理员功能测试
10. 代码逻辑检查

## 🛡️ 安全注意事项

1. **模型权重**: 确保模型权重文件已正确放置在`diagnosis/weights/`目录中
2. **数据安全**: 上传的图像符合医疗数据安全要求
3. **密码安全**: 使用Django默认的PBKDF2哈希算法
4. **生产环境**: 关闭DEBUG模式，配置ALLOWED_HOSTS，使用安全的SECRET_KEY

## 📝 更新历史

### 2026-05-19 - 通知系统修复
- 添加了缺失的 `UNBINDING_ACCEPTED` 和 `UNBINDING_REJECTED` 通知类型
- 修复了 `patient_handle_unbinding` 函数中通知类型错误的问题
- 更新了通知页面模板，支持新通知类型的展示
- 数据库迁移已应用

### 2026-05-07 - 初始版本
- 完成系统架构设计
- 实现用户认证与权限管理
- 实现图像上传与诊断功能
- 实现报告生成与通知系统

## 📄 相关文档

- [SYSTEM_DESIGN.md](../SYSTEM_DESIGN.md) - 系统设计文档
- [SYSTEM_IMPLEMENTATION.md](../SYSTEM_IMPLEMENTATION.md) - 系统实现文档
- [MODEL_TRAINING_GUIDE.md](../MODEL_TRAINING_GUIDE.md) - 模型训练指南

---

**项目状态**: ✅ 已完成核心功能开发和测试验证
