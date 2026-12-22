# 眼底图像智能诊断系统
文件路径"F:\PythonProject\Capstone_project"
基于Django和PyTorch的眼底图像智能诊断Web平台，支持多标签分类、DR/AMD分级诊断，提供完整的患者-医生诊疗流程。

## 📋 项目概述

本项目是一个完整的眼底图像智能诊断系统，包含：

- **Web应用层** (`eye_fundus_web/`)：Django后端 + HTML/CSS/JavaScript前端
- **模型训练层** (`fundus_classifier/`)：PyTorch模型训练框架
- **数据层** (`mydata/`)：EDDFS、ODIR等眼底图像数据集

## 🎯 核心功能

### 1. 用户管理
- **角色系统**: 管理员、医生、普通用户
- **安全认证**: 手机号+姓名注册，支持多种登录方式
- **权限控制**: 基于角色的访问控制（RBAC）

### 2. 智能诊断
- **多模型融合**: Swin + EfficientNetV2 + ConvNeXt
- **多疾病检测**: 9类眼底疾病同时检测
- **分级诊断**: DR(0-4级)和AMD(0-3级)严重程度分级

### 3. 诊疗流程
- **图像上传**: 支持JPG/JPEG/PNG格式
- **AI推理**: 实时进度显示，3秒内完成推理
- **报告生成**: 自动生成专业诊断报告
- **通知系统**: 7种通知类型，完整消息通知

### 4. 医生-患者绑定
- **绑定申请**: 医生发起，患者确认
- **解绑管理**: 申请制解绑，完整可追溯

## 📁 项目结构

```
Capstone_project/
├── eye_fundus_web/          # Django Web应用
│   ├── accounts/            # 用户账户管理
│   ├── core/                # 核心功能
│   ├── diagnosis/           # AI诊断模块
│   ├── portal/              # 门户网站
│   ├── templates/           # HTML模板
│   ├── media/               # 媒体文件
│   └── manage.py            # Django管理脚本
├── fundus_classifier/       # 模型训练框架
│   ├── EDDFS/               # EDDFS数据集
│   ├── configs/             # 配置文件
│   ├── datasets/            # 数据集定义
│   ├── models/              # 模型定义
│   ├── scripts/             # 训练脚本
│   └── utils/               # 工具函数
├── mydata/                  # 数据集存储
│   ├── EDDFS/               # EDDFS数据集副本
│   ├── ODIR/                # ODIR数据集
│   └── ND/                  # 其他数据集
├── SYSTEM_DESIGN.md         # 系统设计文档
├── SYSTEM_IMPLEMENTATION.md # 系统实现文档
└── MODEL_TRAINING_GUIDE.md  # 模型训练指南
```

## 🛠️ 技术栈

| 层级 | 技术 | 版本 |
|------|------|------|
| 前端 | HTML5 + Tailwind CSS + JavaScript | - |
| 后端 | Django | 5.0.6 |
| 后端 | Python | 3.12+ |
| 数据库 | SQLite3 | 3.40+ |
| 深度学习 | PyTorch | 2.5.1+cu121 |
| 图像处理 | OpenCV | 4.8+ |
| 模型库 | timm | 0.9+ |

## 🚀 快速开始

### 环境要求
- Python 3.12+
- CUDA 12.1+（推荐用于GPU加速）
- 至少 8GB 可用内存

### 安装步骤

#### 1. 进入项目目录
```bash
cd F:\PythonProject\Capstone_project\eye_fundus_web
```

#### 2. 安装依赖
```bash
pip install -r requirements.txt
```

#### 3. 初始化数据库
```bash
python manage.py migrate
```

#### 4. 初始化用户（创建默认账户）
```bash
python initialize_users.py
```

#### 5. 启动开发服务器
```bash
python manage.py runserver
```

### 访问地址
- 首页: http://localhost:8000/
- 管理后台: http://localhost:8000/admin/
- 系统管理: http://localhost:8000/adminpanel/

### 默认账户信息

#### 管理员账户
- **用户名**: `admin`
- **密码**: `admin123456`
- **角色**: 系统管理员
- **功能**: 用户管理、系统配置、数据统计

#### 医生账户
- **用户名**: `doctor1`
- **密码**: `doctor123`
- **角色**: 医生
- **功能**: 患者绑定、图像诊断、报告生成

- **用户名**: `doctor2`
- **密码**: `doctor123`
- **角色**: 医生
- **功能**: 同上

#### 普通用户账户
- **用户名**: `patient1`
- **密码**: `patient123`
- **角色**: 普通用户
- **功能**: 图像上传、查看报告、绑定医生

- **用户名**: `patient2`
- **密码**: `patient123`
- **角色**: 普通用户
- **功能**: 同上

## 📖 使用说明

### 1. 用户登录
- 访问首页 http://localhost:8000/
- 点击右上角"登录"
- 使用上述任一账户登录

### 2. 患者使用流程
1. **登录系统**: 使用普通用户账户登录
2. **绑定医生**: 在"医生绑定"页面申请绑定医生
3. **上传图像**: 在"眼底图像检测"页面上传眼底图像
4. **查看报告**: 在"我的报告"页面查看诊断结果和医生评价

### 3. 医生使用流程
1. **登录系统**: 使用医生账户登录
2. **处理绑定申请**: 在"绑定管理"页面处理患者绑定申请
3. **诊断图像**: 在"患者上传"页面查看和诊断患者上传的图像
4. **生成报告**: 完成诊断后，发送报告给患者

### 4. 管理员使用流程
1. **登录系统**: 使用管理员账户登录
2. **访问管理后台**: 进入系统管理页面
3. **用户管理**: 查看和管理所有用户
4. **系统监控**: 查看系统运行状态和统计数据

### 5. 图像要求
- 支持格式: JPG、JPEG、PNG
- 推荐尺寸: 大于 512x512 像素
- 文件大小: 建议不超过 10MB

### 6. 诊断说明
系统会自动进行以下检测：
- **9类疾病初筛**: 健康样本、DR、AMD、青光眼、近视、RVO、LASIK斑、高血压视网膜病变、其他疾病
- **DR分级**: 0-4级严重程度分级
- **AMD分级**: 0-3级严重程度分级

## 📊 测试

### 运行综合测试
```bash
cd eye_fundus_web
python run_comprehensive_tests.py
```

### 测试覆盖
1. 安全扫描（SECRET_KEY、DEBUG、CSRF）
2. URL路由完整性检查
3. 用户认证模块测试
4. 权限控制测试
5. 图像上传测试
6. 医生-患者绑定测试
7. 通知系统测试

## 📄 文档结构

| 文档 | 说明 |
|------|------|
| `SYSTEM_DESIGN.md` | 系统架构设计文档 |
| `SYSTEM_IMPLEMENTATION.md` | 系统实现文档 |
| `MODEL_TRAINING_GUIDE.md` | 模型训练指南 |
| `eye_fundus_web/README.md` | Web应用说明 |
| `fundus_classifier/README.md` | 训练框架说明 |

## 🛡️ 安全特性

- **密码加密**: PBKDF2哈希算法
- **权限控制**: 基于角色的访问控制
- **CSRF保护**: Django内置CSRF中间件
- **XSS防护**: 模板自动转义

## 📈 性能指标

| 指标 | 结果 |
|------|------|
| 图像预处理 | <0.1秒 |
| 多标签分类推理 | <2秒 |
| DR分级推理 | <1秒 |
| AMD分级推理 | <1秒 |
| 端到端延迟 | <3秒 |


## 📧 联系方式

如有问题或建议，请联系开发团队。
QQ：1944738646
邮箱：1944738646@qq.com
---

**项目状态**: ✅ 已完成核心功能开发和测试验证

---

## 📦 GitHub 仓库说明

为满足 GitHub 文件大小限制并避免上传隐私数据，本仓库未包含以下内容：

- `fundus_classifier/EDDFS/`：训练数据集（约 2.9 GB）
- `fundus_classifier/weights/`、`eye_fundus_web/model_weights/`、`eye_fundus_web/diagnosis/weights/`、`eye_fundus_web/diagnosis/model_files/`、`pretrained/`：模型权重（不进入 Git 仓库，已通过 [Releases](https://github.com/luya9527/Capstone_project/releases/tag/weights-v1) 提供下载）
- `eye_fundus_web/media/fundus_uploads/`：用户上传的图片
- `eye_fundus_web/db.sqlite3`：本地数据库

如需运行 AI 诊断功能，请从 [Releases](https://github.com/luya9527/Capstone_project/releases/tag/weights-v1) 下载权重压缩包并解压到项目根目录，然后通过 `python manage.py migrate` 重新初始化数据库。
`eye_fundus_web/media/disease_images/` 中的疾病示例图已保留，用于门户页面展示。
