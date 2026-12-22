# EYE健康 - 眼底图像智能诊断系统 项目文档

> 生成时间：2026-05-07
> 项目路径：F:\PythonProject\Capstone\_project\eye\_fundus\_web\
> Django 版本：5.0.6 | Python 版本：3.12 | 数据库：SQLite3

***

## 一、项目概述

本项目是一个基于 Django + PyTorch 的眼底图像智能诊断 Web 平台，提供以下核心能力：

- **患者端**：上传眼底图片、查看 AI 初筛结果与医生诊断报告、管理绑定医生
- **医生端**：审核患者上传图片、运行多模型 AI 推理、生成诊断报告、管理患者绑定
- **管理端**：用户管理、上传记录管理、数据统计、账号注销（需密码确认）
- **AI 诊断**：Swin + EfficientNetV2 + ConvNeXt 三模型集成预测，支持 AMD/DR 分级
- **门户页面**：疾病知识库、检测报告解读、AI 技术原理、隐私政策、使用条款

### 技术栈

| 层级   | 技术                                      |
| ---- | --------------------------------------- |
| 前端   | HTML5 + Tailwind CSS (CDN) + JavaScript |
| 后端   | Django 5.0.6 + Python 3.12              |
| 数据库  | SQLite3 (db.sqlite3)                    |
| 深度学习 | PyTorch + timm + OpenCV                 |
| 图像处理 | Pillow + OpenCV (CLAHE/降噪/亮度归一化)        |
| 部署   | Django 开发服务器 + 内置静态文件服务                 |

***

## 二、测试结果摘要

### 2.1 Django 系统检查

System check identified no issues (0 silenced).

### 2.2 综合功能测试 (run\_comprehensive\_tests.py)

| 类别 | 通过 | 失败 | 警告/漏洞 |
| -- | -- | -- | ----- |
| 总计 | 50 | 1  | 13    |

**测试模块覆盖**：

1. 安全扫描（SECRET\_KEY、DEBUG、CSRF、Clickjacking、torch.load）
2. URL 路由与响应
3. 用户认证（注册/登录/登出/角色分配）
4. 权限控制（未登录/普通用户/医生/管理员访问限制）
5. 图片上传（文件类型验证、自动创建档案）
6. 医生-患者绑定（发送/接受/拒绝/解绑）
7. 模型权重检查（5 组权重文件存在性验证）
8. 通知系统（未读/已读/批量标记）
9. 管理员功能（用户列表/上传记录/删除认证）
10. 边界测试（首页/删除/重复操作）
11. 代码逻辑审计（重复代码/内存泄漏/文件名安全）
12. 性能测试（首页/知识库/指南/关于页面响应时间）

### 2.3 模型加载测试 (test\_model.py)

| 模型               | 状态 |
| ---------------- | -- |
| Swin-Tiny        | 通过 |
| EfficientNetV2-S | 通过 |

***

## 三、目录结构与文件功能对照表

```
eye_fundus_web/
|                                    # ===== 项目配置 =====
├── manage.py                        # Django 管理命令入口
├── db.sqlite3                       # SQLite 数据库文件
├── README.md                        # 项目原始说明文档
├── requirements.txt                 # Python 依赖包列表
|                                    # ===== 测试脚本 =====
├── test_model.py                    # 模型加载与预测测试（已修复）
├── test_model_consistency.py        # 模型一致性测试
├── test_performance.py              # 性能基准测试
├── run_comprehensive_tests.py       # 综合安全/功能/权限测试（已修复）
├── comprehensive_web_test.py        # Django Web 功能测试
├── fix_unicode.py                   # Unicode 字符修复工具
|                                    # ===== 项目配置模块 =====
├── eye_fundus_web/
│   ├── __init__.py
│   ├── settings.py                  # Django 全局配置
│   ├── urls.py                      # 根 URL 路由配置
│   ├── asgi.py                      # ASGI 入口
│   └── wsgi.py                      # WSGI 入口
|                                    # ===== 用户账户模块 =====
├── accounts/
│   ├── models.py                    # UserProfile 模型
│   ├── signals.py                   # post_save 信号处理器
│   ├── views.py                     # 登录/注册/登出
│   ├── urls.py                      # 账户路由
│   ├── admin.py                     # Admin 配置
│   ├── apps.py                      # 应用配置
│   ├── tests.py
│   └── management/commands/
│       └── generate_doctor_ids.py   # 批量生成医生识别码
|                                    # ===== 核心功能模块 =====
├── core/
│   ├── models.py                    # 核心业务模型
│   ├── views.py                     # 27+ 视图函数
│   ├── urls.py                      # 核心路由
│   ├── permissions.py               # @role_required 装饰器
│   ├── context_processors.py        # nav_counts 上下文处理器
│   ├── templatetags/core_extras.py  # 自定义模板过滤器 zip
│   ├── admin.py
│   ├── apps.py
│   └── tests.py
|                                    # ===== AI 诊断模块 =====
├── diagnosis/
│   ├── models.py
│   ├── views.py                     # upload_page / fundus_diagnosis
│   ├── urls.py
│   ├── utils/model_loader.py        # 模型定义/加载/预测/缓存
│   ├── utils/preprocess.py          # 图像预处理
│   ├── models/convnext.py           # ConvNeXt 模型定义
│   ├── weights/                     # 模型权重目录
│   ├── model_files/
│   ├── templates/diagnosis/
│   ├── admin.py
│   ├── apps.py
│   └── tests.py
|                                    # ===== 门户网站模块 =====
├── portal/
│   ├── views.py                     # 首页/知识库/支持/关于/隐私/条款
│   ├── urls.py
│   ├── templates/portal/
│   ├── models.py
│   ├── admin.py
│   ├── apps.py
│   └── tests.py
|                                    # ===== 模板文件 =====
├── templates/
│   ├── base.html                    # 基础模板（导航/页脚/登录弹窗）
│   ├── partials/login_modal.html    # 登录注册弹窗
│   └── core/                        # 14 个核心页面模板
|                                    # ===== 静态与媒体文件 =====
├── static/report_template.html      # 报告导出模板
├── media/disease_images/            # 疾病示例图片
├── media/fundus_uploads/            # 用户上传图片（按日期分目录）
└── model_weights/                   # 额外模型权重备份
```

***

## 四、数据库模型详细说明

### 4.1 accounts.UserProfile（用户资料扩展）

| 字段         | 类型                  | 说明                    |
| ---------- | ------------------- | --------------------- |
| user       | OneToOneField(User) | 关联 Django 内置 User     |
| role       | CharField           | user / doctor / admin |
| nickname   | CharField           | 昵称                    |
| gender     | CharField           | male / female         |
| phone      | CharField           | 手机号                   |
| hospital   | CharField           | 医院/机构（医生）             |
| title      | CharField           | 职称（医生）                |
| doctor\_id | CharField           | 4 位唯一医生识别码            |

### 4.2 core.FundusUpload（眼底上传记录）

| 字段               | 类型                  | 说明                 |
| ---------------- | ------------------- | ------------------ |
| patient          | FK(User, null=True) | 上传患者               |
| image            | ImageField          | 眼底图片文件             |
| status           | CharField           | pending / reviewed |
| is\_deleted      | BooleanField        | 患者软删除标记            |
| assigned\_doctor | FK(User, null=True) | 分配的审核医生            |
| ai\_result       | JSONField           | AI 预测结果            |
| doctor\_comment  | TextField           | 医生诊断文字             |
| reviewed\_by     | FK(User, null=True) | 实际审核医生             |
| reviewed\_at     | DateTimeField       | 审核时间               |
| report\_code     | CharField           | 报告编码               |
| is\_reported     | BooleanField        | 是否已发送给患者           |

### 4.3 core.PatientArchive（患者档案）

| 字段              | 类型                  | 说明   |
| --------------- | ------------------- | ---- |
| user            | OneToOneField(User) | 患者   |
| primary\_doctor | FK(User, null=True) | 主诊医生 |

### 4.4 core.DoctorBindingRequest（医生-患者绑定申请）

| 字段            | 类型            | 说明                            |
| ------------- | ------------- | ----------------------------- |
| doctor        | FK(User)      | 发起申请的医生                       |
| patient       | FK(User)      | 接收申请的患者                       |
| status        | CharField     | pending / accepted / rejected |
| created\_at   | DateTimeField | 申请时间                          |
| responded\_at | DateTimeField | 响应时间                          |

### 4.5 core.Notification（通知系统）

| 字段        | 类型                                  | 说明                                                               |
| --------- | ----------------------------------- | ---------------------------------------------------------------- |
| recipient | FK(User)                            | 接收者                                                              |
| type      | CharField                           | binding\_request / binding\_accepted / new\_upload / new\_report |
| is\_read  | BooleanField                        | 是否已读                                                             |
| upload    | FK(FundusUpload, null=True)         | 关联上传                                                             |
| binding   | FK(DoctorBindingRequest, null=True) | 关联绑定                                                             |
| message   | CharField                           | 消息内容                                                             |

***

## 五、URL 路由完整列表

### 5.1 根路由 (eye\_fundus\_web/urls.py)

| 路径        | 包含              | 说明           |
| --------- | --------------- | ------------ |
| admin/    | admin.site.urls | Django 后台管理  |
| fundus/   | diagnosis.urls  | AI 诊断模块      |
| ""        | portal.urls     | 门户网站         |
| accounts/ | accounts.urls   | 用户认证         |
| ""        | core.urls       | 核心业务         |
| media/    | static()        | 媒体文件服务（始终挂载） |

### 5.2 用户认证 (accounts/urls.py)

| 路径                  | 视图             | 方法   | 说明               |
| ------------------- | -------------- | ---- | ---------------- |
| /accounts/login/    | login\_view    | POST | 登录（支持 AJAX）      |
| /accounts/register/ | register\_view | POST | 注册（用户立即激活/医生待审核） |
| /accounts/logout/   | logout\_view   | POST | 登出               |

### 5.3 核心业务 (core/urls.py)

#### 患者端

| 路径                       | 视图               | 方法       | 角色   | 说明      |
| ------------------------ | ---------------- | -------- | ---- | ------- |
| /detect/                 | detect\_page     | GET      | USER | 上传检测页   |
| /detect/upload/          | upload\_fundus   | POST     | USER | 上传眼底图片  |
| /me/reports/             | my\_reports      | GET      | USER | 我的报告列表  |
| /me/reports/<id>/        | report\_detail   | GET      | USER | 报告详情    |
| /me/reports/<id>/delete/ | delete\_report   | POST     | USER | 软删除报告   |
| /me/bindings/            | binding\_inbox   | GET/POST | USER | 绑定申请收件箱 |
| /me/profile/             | profile\_edit    | GET/POST | ALL  | 编辑资料    |
| /me/password/            | password\_change | GET/POST | ALL  | 修改密码    |

#### 医生端

| 路径                                 | 视图                              | 方法       | 角色           | 说明          |
| ---------------------------------- | ------------------------------- | -------- | ------------ | ----------- |
| /doctor/                           | doctor\_dashboard               | GET      | DOCTOR       | 医生工作台       |
| /doctor/search/                    | doctor\_search\_patients        | GET      | DOCTOR       | 搜索已绑定患者     |
| /doctor/send-binding/<id>/         | doctor\_send\_binding\_request  | POST     | DOCTOR       | 发送绑定申请      |
| /doctor/unbind-patient/<id>/       | doctor\_unbind\_patient         | POST     | DOCTOR       | 解绑患者        |
| /doctor/review/<id>/               | doctor\_review\_upload          | GET/POST | DOCTOR/ADMIN | 审核/AI推理/报告  |
| /doctor/progress/                  | get\_detection\_progress        | GET      | DOCTOR       | AI 推理进度     |
| /doctor/detect/                    | doctor\_detect\_page            | GET      | DOCTOR       | 医生直接检测      |
| /doctor/detect/upload/             | doctor\_upload\_fundus          | POST     | DOCTOR       | 代患者上传       |
| /doctor/detect/patient-search/     | doctor\_detect\_patient\_search | GET      | DOCTOR       | AJAX 搜索绑定患者 |
| /doctor/upload/<id>/update-status/ | doctor\_update\_upload\_status  | POST     | DOCTOR       | 切换状态        |
| /doctor/upload/<id>/delete/        | doctor\_delete\_upload          | POST     | DOCTOR       | 软删除报告       |

#### 管理端

| 路径                                | 视图                            | 方法   | 角色    | 说明          |
| --------------------------------- | ----------------------------- | ---- | ----- | ----------- |
| /adminpanel/                      | admin\_dashboard              | GET  | ADMIN | 仪表盘统计       |
| /adminpanel/users/                | admin\_user\_list             | GET  | ADMIN | 用户管理列表      |
| /adminpanel/toggle-user/<id>/     | admin\_toggle\_user           | POST | ADMIN | 启用/禁用账号     |
| /adminpanel/delete-user/<id>/     | admin\_delete\_user           | POST | ADMIN | 注销账号（需密码确认） |
| /adminpanel/uploads/              | admin\_uploads                | GET  | ADMIN | 上传记录管理      |
| /adminpanel/uploads/<id>/delete/  | admin\_delete\_upload         | POST | ADMIN | 删除单条（需密码确认） |
| /adminpanel/uploads/batch-delete/ | admin\_batch\_delete\_uploads | POST | ADMIN | 批量删除（需密码确认） |

#### 通知

| 路径                             | 视图                        | 方法   | 说明     |
| ------------------------------ | ------------------------- | ---- | ------ |
| /notifications/                | notifications             | GET  | 通知列表   |
| /notifications/mark-read/      | notifications\_mark\_read | POST | 全部标记已读 |
| /notifications/<id>/mark-read/ | notification\_mark\_read  | POST | 单条标记已读 |

### 5.4 门户网站 (portal/urls.py)

| 路径                      | 视图                     | 说明      |
| ----------------------- | ---------------------- | ------- |
| /                       | home                   | 首页      |
| /knowledge/             | knowledge\_index       | 疾病知识库   |
| /knowledge/<slug>/      | knowledge\_detail      | 疾病详情    |
| /report-interpretation/ | report\_interpretation | 检测报告解读  |
| /ai-principle/          | ai\_principle          | AI 技术原理 |
| /support/               | support\_index         | 使用指南与支持 |
| /support/guide/         | support\_guide         | 拍摄指南    |
| /support/faq/           | support\_faq           | 常见问题    |
| /support/help/          | support\_help          | 在线客服    |
| /about/                 | about\_index           | 关于我们    |
| /about/intro/           | about\_intro           | 机构介绍    |
| /about/team/            | about\_team            | 专家团队    |
| /about/contact/         | about\_contact         | 联系我们    |
| /privacy/               | privacy\_policy        | 隐私政策    |
| /terms/                 | terms\_of\_service     | 使用条款    |

### 5.5 AI 诊断 (diagnosis/urls.py)

| 路径                | 视图                | 方法       | 说明      |
| ----------------- | ----------------- | -------- | ------- |
| /fundus/upload/   | upload\_page      | GET      | 上传页面    |
| /fundus/diagnose/ | fundus\_diagnosis | GET/POST | 上传+AI诊断 |

***

## 六、核心视图函数详细说明

### 6.1 患者端视图

| 视图               | 核心逻辑                                                           |
| ---------------- | -------------------------------------------------------------- |
| detect\_page     | 查询患者所有已绑定医生，传入模板供上传时选择                                         |
| upload\_fundus   | 验证图片格式；若绑定1个医生直接分配，若多个需前端选择 assigned\_doctor\_id               |
| my\_reports      | 查询 Q(patient=user) or Q(notification\_\_recipient=user) 的报告，去重 |
| report\_detail   | 构建疾病概率列表，优先使用 ai\_result\["labels"] 对应 probs                   |
| binding\_inbox   | GET 显示待处理申请；POST 接受/拒绝，接受时设置 primary\_doctor                   |
| profile\_edit    | 编辑昵称/手机号/医院/职称                                                 |
| password\_change | 验证旧密码+新密码强度（8位以上含字母数字）                                         |

### 6.2 医生端视图

| 视图                              | 核心逻辑                                                                    |
| ------------------------------- | ----------------------------------------------------------------------- |
| doctor\_dashboard               | 显示待处理/已处理/历史记录；已绑定患者列表；个人/平台疾病分布统计                                      |
| doctor\_search\_patients        | 仅搜索自己已绑定（status=accepted）的患者，支持 AJAX JSON 返回                            |
| doctor\_send\_binding\_request  | 向患者发送绑定申请，创建 BINDING\_REQUEST 通知                                        |
| doctor\_unbind\_patient         | 解除与患者的绑定关系，删除 DoctorBindingRequest 记录                                   |
| doctor\_review\_upload          | 最复杂视图：GET 加载保存的 AI 结果；POST analyze 启动后台线程推理；POST doctor\_comment 提交诊断报告 |
| get\_detection\_progress        | AJAX 轮询 detection\_progress\[task\_id]，完成后自动清理                          |
| doctor\_upload\_fundus          | 医生代患者上传，验证患者是否已绑定，启动后台 AI 推理                                            |
| doctor\_detect\_patient\_search | AJAX 搜索已绑定患者（用于医生上传页面）                                                  |
| doctor\_update\_upload\_status  | 在 PENDING 和 REVIEWED 之间切换状态                                             |
| doctor\_delete\_upload          | 软删除（is\_deleted=True）                                                   |

### 6.3 管理端视图

| 视图                            | 核心逻辑                                              |
| ----------------------------- | ------------------------------------------------- |
| admin\_dashboard              | 统计用户数（按角色）/上传数（按状态）                               |
| admin\_user\_list             | 分页列表，支持按账号/手机号搜索、按角色/状态筛选                         |
| admin\_toggle\_user           | 切换 is\_active，禁止禁用自己和其他管理员                        |
| admin\_delete\_user           | 注销账号：验证管理员密码 -> 不能删自己/其他管理员 -> user.delete() 级联删除 |
| admin\_uploads                | 分页列表，支持按患者/医生/审核人搜索、按日期/状态筛选                      |
| admin\_delete\_upload         | 硬删除单条，需管理员密码二次确认                                  |
| admin\_batch\_delete\_uploads | 硬删除多条，需管理员密码二次确认                                  |

***

## 七、AI 诊断引擎说明

### 7.1 模型架构

| 模型               | 类型            | 用途        | 权重路径                                                         |
| ---------------- | ------------- | --------- | ------------------------------------------------------------ |
| Swin-Tiny        | 特征提取 + Linear | 多标签分类     | diagnosis/weights/swin/best\_model.pth                       |
| EfficientNetV2-S | 特征提取 + Linear | 多标签分类     | diagnosis/weights/efficientnetv2/best\_model.pth             |
| ConvNeXt-Tiny    | 端到端分类         | 多标签分类     | diagnosis/weights/convnext/best\_model.pth                   |
| GradingFusion    | EFN+Swin 特征融合 | DR/AMD 分级 | diagnosis/weights/dr\_grading\_fusion/ amd\_grading\_fusion/ |

### 7.2 疾病标签（9 类）

\['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']

### 7.3 推理流程

1. 图像预处理：OpenCV 读取 -> 亮度归一化 -> CLAHE 对比度增强 -> 双边滤波降噪 -> 转为 PIL Image
2. 模型加载：全局缓存 \_MODEL\_CACHE 避免重复加载
3. 集成预测：Swin + EfficientNetV2 概率平均（ConvNeXt 如可用则三模型平均）
4. 分级诊断：如检测到 DR/AMD，运行对应 GradingFusion 模型输出严重程度
5. 结果保存：labels + probs + model\_type 存入 FundusUpload.ai\_result

### 7.4 模型缓存机制

\_MODEL\_CACHE = {}

def load\_model(model\_name, num\_classes):
cache\_key = f"{model\_name}\_{num\_classes}"
if cache\_key in \_MODEL\_CACHE:
return \_MODEL\_CACHE\[cache\_key]
\# 加载逻辑
\_MODEL\_CACHE\[cache\_key] = model
return model

***

## 八、使用逻辑与数据流

### 8.1 患者使用流程

1. 注册/登录 -> 2. 搜索并绑定医生 -> 3. 上传眼底图片 -> 4. 等待医生处理
   |
2. 收到 NEW\_REPORT 通知 <- 6. 查看诊断报告 <- 医生审核完成

- 上传时若绑定 1 个医生，自动分配
- 若绑定多个医生，需选择发送给哪位医生
- 患者可删除自己的报告（软删除）

### 8.2 医生使用流程

1. 注册（待管理员审核）/登录 -> 2. 搜索患者并发送绑定申请
   |
2. 患者接受绑定 <- 4. 查看待处理上传 <- 患者上传图片
   |
3. 运行 AI 分析（可选模型） -> 6. 查看 AI 结果 -> 7. 勾选诊断/分级
   |
4. 提交诊断报告 -> 9. 患者收到通知

- 医生搜索患者时只能搜索自己已绑定的患者
- 医生可以解绑患者
- 医生可以代患者上传图片并直接检测

### 8.3 管理员使用流程

1. 登录 -> 2. 审核新注册医生（启用账号）
   -> 3. 管理用户（搜索/筛选/禁用/注销）
   -> 4. 管理上传播记录（搜索/删除/批量删除）

- 删除/注销操作需输入管理员账号密码二次确认
- 不能禁用/注销自己和其他管理员

***

## 九、权限控制矩阵

| 功能     | 未登录 | 普通用户 | 医生     | 管理员 |
| ------ | --- | ---- | ------ | --- |
| 首页/门户  | 可访问 | 可访问  | 可访问    | 可访问 |
| 上传检测   | 重定向 | 可访问  | 重定向    | 重定向 |
| 我的报告   | 重定向 | 可访问  | -      | -   |
| 医生工作台  | 重定向 | 重定向  | 可访问    | 可访问 |
| 管理员面板  | 重定向 | 重定向  | 重定向    | 可访问 |
| 查看他人报告 | -   | 不可   | 不可     | 可   |
| AI 分析  | -   | -    | 可      | 可   |
| 删除记录   | -   | 仅自己  | 仅分配给自己 | 全部  |

***

## 十、已知问题汇总

### 10.1 安全相关

| 问题                                     | 状态   | 说明                                  |
| -------------------------------------- | ---- | ----------------------------------- |
| SECRET\_KEY 硬编码                        | 缓解   | 改为 os.environ.get()，保留默认值防崩溃        |
| DEBUG = True                           | 开发环境 | 生产环境需设为 False                       |
| torch.load weights\_only               | 缓解   | 默认尝试 weights\_only=True，失败回退到 False |
| diagnosis/views.py 缺少 @login\_required | 已知   | fundus\_diagnosis 视图无登录限制           |
| 非图片文件上传未拒绝                             | 已知   | 应加强文件类型验证                           |

### 10.2 功能相关

| 问题                              | 状态  | 说明                             |
| ------------------------------- | --- | ------------------------------ |
| ConvNeXt 模型权重键名不匹配              | 已知  | state\_dict 前缀 model. 与代码期望不匹配 |
| run\_comprehensive\_tests.py 编码 | 已修复 | 替换非 ASCII 字符                   |
| test\_model.py 导入错误             | 已修复 | 重写为使用实际存在的 API                 |

### 10.3 代码质量警告

| 问题                       | 说明                                   |
| ------------------------ | ------------------------------------ |
| detection\_progress 全局字典 | 内存中存储，完成后自动清理                        |
| diagnosis/views.py 原始文件名 | 上传使用原始文件名，有路径遍历风险                    |
| send\_to\_patient 重复获取   | doctor\_review\_upload 中重复读取 POST 参数 |

***

## 十一、运行与部署

### 11.1 安装依赖

pip install -r requirements.txt

### 11.2 初始化数据库

python manage.py migrate
python manage.py createsuperuser

### 11.3 启动开发服务器

python manage.py runserver

### 11.4 运行测试

python manage.py check              # Django 系统检查
python manage.py test               # Django 单元测试
python run\_comprehensive\_tests.py   # 综合功能/安全测试
python test\_model.py                # 模型加载测试
python test\_performance.py          # 性能基准测试
python test\_model\_consistency.py    # 模型一致性测试

### 11.5 环境变量（推荐生产配置）

SECRET\_KEY=your-secret-key-here
DEBUG=False
ALLOWED\_HOSTS=your-domain.com

***

## 十二、最近修改记录

| 时间         | 修改内容                       |
| ---------- | -------------------------- |
| 2026-05-07 | 删除手动创建新患者功能，仅保留搜索选择已有患者    |
| 2026-05-07 | 患者可绑定多个医生，上传时需选择发送对象       |
| 2026-05-07 | 医生搜索患者限制为仅自己绑定的患者          |
| 2026-05-07 | 新增医生解绑患者功能                 |
| 2026-05-07 | 新增管理员注销账号功能（需密码二次确认）       |
| 2026-05-07 | 删除 5 个测试患者账号               |
| 2026-05-07 | 修复测试脚本 Unicode 编码问题        |
| 2026-05-07 | 重写 test\_model.py 匹配实际 API |

***

文档结束
