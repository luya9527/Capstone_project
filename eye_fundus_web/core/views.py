from __future__ import annotations

import json
import random
import re
from datetime import datetime

from django.contrib import messages
from django.contrib.auth.models import User
from django.db.models import Q
from django.http import Http404, JsonResponse
from django.core.paginator import Paginator
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_http_methods

from accounts.models import UserProfile, UserRole
# from diagnosis.utils.model_loader import get_fundus_bundle

from .models import (
    BindingStatus,
    DoctorBindingRequest,
    FundusUpload,
    Notification,
    NotificationType,
    PatientArchive,
    UploadStatus,
)
from .permissions import role_required


DISEASE_NAMES = [
    "健康样本",
    "糖尿病视网膜病变(DR)",
    "年龄相关性黄斑变性(AMD)",
    "青光眼",
    "近视",
    "视网膜静脉阻塞(RVO)",
    "LASIK斑",
    "高血压视网膜病变",
    "其他疾病",
]


def _wants_json(request) -> bool:
    accept = request.headers.get("Accept", "")
    return "application/json" in accept or request.headers.get("X-Requested-With") == "XMLHttpRequest"


def _run_ai_inference(image_path: str, model_type: str = "ensemble") -> dict:
    """
    返回结构化 AI 结果（模型不可用则返回错误信息，不使用模拟数据）。
    
    Args:
        image_path: 图片路径
        model_type: 模型类型，可选值: "ensemble" (模型融合), "dr_grading", "amd_grading"
    """
    import logging
    logger = logging.getLogger(__name__)
    
    logger.info(f"开始AI推理，模型类型: {model_type}")
    
    try:
        from PIL import Image
        from diagnosis.utils.preprocess import preprocess_image
        from diagnosis.utils.model_loader import get_transform, ensemble_predict, grading_predict
        
        # 图像预处理
        preprocessed_img = preprocess_image(image_path)
        logger.info(f"图片预处理完成")
        
        # 准备数据变换
        transform = get_transform(448)
        
        # 根据模型类型选择不同的预测函数
        if model_type == "ensemble":
            # 多标签分类（模型融合）
            ensemble_probs, error, thresholds = ensemble_predict([preprocessed_img], transform)

            if error:
                logger.error(f"模型融合失败: {error}")
                # 返回错误信息，不使用模拟数据
                return {
                    "mode": "error",
                    "reason": f"模型加载失败: {error}",
                    "labels": [],
                    "probs": [],
                    "model_type": model_type
                }

            # 处理多标签分类结果
            pred_prob = ensemble_probs[0]

            # 记录使用的阈值
            if thresholds is not None:
                import numpy as np
                thresholds = np.array(thresholds).tolist()
                logger.info(f"使用最佳阈值进行后处理: {thresholds}")
            
            # 确保使用正确的标签映射
            disease_labels = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
            disease_names = [
                "健康样本",
                "糖尿病视网膜病变(DR)",
                "年龄相关性黄斑变性(AMD)",
                "青光眼",
                "近视",
                "视网膜静脉阻塞(RVO)",
                "LASIK斑",
                "高血压视网膜病变",
                "其他疾病"
            ]
            
            # 创建标签到名称和阈值的映射
            label_to_name = dict(zip(disease_labels, disease_names))
            label_to_threshold = dict(zip(disease_labels, thresholds)) if thresholds else None
            
            # 构建疾病概率列表，保留标签信息用于正确匹配阈值
            disease_probs = []
            for i, prob in enumerate(pred_prob):
                if i < len(disease_labels):
                    label = disease_labels[i]
                    name = label_to_name.get(label, label)
                    disease_probs.append((label, name, prob))  # 保留标签
            
            # 按概率排序（排序后仍然保留标签信息）
            disease_probs.sort(key=lambda x: x[2], reverse=True)

            # 获取所有概率大于阈值的疾病
            # 使用最佳阈值（如果有），否则使用默认阈值0.5
            detected_diseases = []
            if label_to_threshold is not None:
                # 使用最佳阈值进行疾病检测（根据疾病标签匹配正确的阈值）
                for label, name, prob in disease_probs:
                    threshold = label_to_threshold.get(label, 0.5)
                    if prob > threshold:
                        detected_diseases.append((name, prob))
                        logger.info(f"  {name}: 概率={prob:.4f} > 阈值={threshold:.4f} ✅")
                    else:
                        logger.info(f"  {name}: 概率={prob:.4f} ≤ 阈值={threshold:.4f} (过滤)")
            else:
                # 使用默认阈值 0.5
                detected_diseases = [(name, prob) for label, name, prob in disease_probs if prob > 0.5]
                logger.info("使用默认阈值 0.5")

            # 如果没有检测到疾病，取概率最高的3个
            if not detected_diseases:
                logger.warning("未检测到疾病，取概率最高的3个")
                detected_diseases = [(d[1], d[2]) for d in disease_probs[:3]]  # 只取 name, prob
            
            # 准备返回的标签和概率，确保转换为Python float类型
            labels = [d[1] for d in disease_probs]  # 返回所有疾病名称 (d[1] 是 name)
            probs = [float(d[2]) for d in disease_probs]  # 返回所有疾病的概率 (d[2] 是 prob)
            
            logger.info(f"检测到的疾病: {[d[0] for d in detected_diseases]}")
            
            # DR和AMD分级检测
            dr_grade = None
            amd_grade = None
            dr_probs = None
            amd_probs = None
            
            # 检查是否检测到DR
            if pred_prob[disease_labels.index('DR')] > 0.5:
                dr_grade, dr_probs, dr_error = grading_predict('dr_grading', preprocessed_img, transform)
                if dr_error:
                    dr_grade = '无法分级'
                    logger.warning(f"DR分级失败: {dr_error}")
            
            # 检查是否检测到AMD
            if pred_prob[disease_labels.index('AMD')] > 0.5:
                amd_grade, amd_probs, amd_error = grading_predict('amd_grading', preprocessed_img, transform)
                if amd_error:
                    amd_grade = '无法分级'
                    logger.warning(f"AMD分级失败: {amd_error}")
            
            return {
                "mode": "model", 
                "labels": labels,
                "probs": probs,
                "model_type": model_type,
                "detailed_results": {
                    "all_diseases": [{'name': d[1], 'prob': round(float(d[2]), 4)} for d in disease_probs],  # d[1]=name, d[2]=prob
                    "detected_diseases": [{'name': d[0], 'prob': round(float(d[1]), 4)} for d in detected_diseases],  # d[0]=name, d[1]=prob
                    "dr_grade": dr_grade,
                    "amd_grade": amd_grade,
                    "dr_probs": [round(float(p), 4) for p in dr_probs] if dr_probs is not None else None,
                    "amd_probs": [round(float(p), 4) for p in amd_probs] if amd_probs is not None else None
                }
            }
        elif model_type == "dr_grading" or model_type == "amd_grading":
            # 分级模型预测
            pred_label, probs, error = grading_predict(model_type, preprocessed_img, transform)
            
            if error:
                logger.error(f"分级模型失败: {error}")
                # 返回错误信息，不使用模拟数据
                return {
                    "mode": "error",
                    "reason": f"模型加载失败: {error}",
                    "labels": [],
                    "probs": [],
                    "model_type": model_type
                }
            
            # 从model_loader导入中文标签
            from diagnosis.utils.model_loader import DR_GRADING_LABELS, AMD_GRADING_LABELS
            
            # 获取分级标签列表
            if model_type == "dr_grading":
                grading_labels = DR_GRADING_LABELS
            else:  # amd_grading
                grading_labels = AMD_GRADING_LABELS
            
            # 构建分级结果列表，与ensemble模型格式一致
            grading_probs = []
            for i, prob in enumerate(probs):
                if i < len(grading_labels):
                    grading_probs.append((grading_labels[i], prob))
            
            # 按概率降序排序
            grading_probs.sort(key=lambda x: x[1], reverse=True)
            
            # 找到预测类别的概率
            pred_prob = max(probs)
            logger.info(f"分级结果: {pred_label}, 概率: {pred_prob}")
            
            # 准备返回的标签和概率，确保转换为Python float类型
            labels = [d[0] for d in grading_probs]  # 返回所有分级，按概率排序
            probs = [float(d[1]) for d in grading_probs]  # 返回所有分级的概率，转换为float
            
            return {
                "mode": "model",
                "labels": labels,
                "probs": probs,
                "model_type": model_type
            }
        else:
            # 未知模型类型
            logger.error(f"未知模型类型: {model_type}")
            return {
                "mode": "error",
                "reason": f"未知模型类型: {model_type}",
                "labels": [],
                "probs": [],
                "model_type": model_type
            }
    except Exception as e:
        logger.error(f"AI推理失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        
        # 返回错误信息，不使用模拟数据
        return {
            "mode": "error",
            "reason": str(e),
            "labels": [],
            "probs": [],
            "model_type": model_type
        }


def _get_role(user: User) -> str:
    return getattr(getattr(user, "profile", None), "role", UserRole.USER)


def _ensure_patient_archive(user: User) -> PatientArchive:
    archive, _ = PatientArchive.objects.get_or_create(user=user)
    return archive


def detect_page(request):
    if not request.user.is_authenticated:
        return redirect("/")

    role = _get_role(request.user)
    if role == UserRole.DOCTOR:
        return redirect("/doctor/")
    if role == UserRole.ADMIN:
        return redirect("/adminpanel/")

    uploads = FundusUpload.objects.filter(patient=request.user, is_deleted=False)[:10]
    archive = PatientArchive.objects.filter(user=request.user).select_related("primary_doctor").first()
    
    # 查询所有已绑定的医生
    bound_doctors = User.objects.filter(
        binding_requests_sent__patient=request.user,
        binding_requests_sent__status=BindingStatus.ACCEPTED,
        profile__role=UserRole.DOCTOR,
    ).distinct().select_related("profile")
    
    return render(request, "core/detect_page.html", {
        "uploads": uploads,
        "archive": archive,
        "bound_doctors": bound_doctors,
    })


@role_required({UserRole.USER})
@require_http_methods(["POST"])
def upload_fundus(request):
    file = request.FILES.get("fundus_img")
    if not file:
        messages.error(request, "请选择要上传的眼底图片")
        return redirect("/detect/")

    if not file.name.lower().endswith((".jpg", ".jpeg", ".png")):
        msg = "仅支持 jpg/jpeg/png 格式图片"
        if _wants_json(request):
            return JsonResponse({"ok": False, "msg": msg}, status=400)
        messages.error(request, msg)
        return redirect("/detect/")

    archive = _ensure_patient_archive(request.user)
    
    # 获取已绑定的所有医生
    bound_doctors = User.objects.filter(
        binding_requests_sent__patient=request.user,
        binding_requests_sent__status=BindingStatus.ACCEPTED,
        profile__role=UserRole.DOCTOR,
    ).distinct()
    
    assigned_doctor = None
    if bound_doctors.count() == 1:
        # 只绑定了一个医生，直接分配
        assigned_doctor = bound_doctors.first()
    elif bound_doctors.count() > 1:
        # 绑定了多个医生，需要从前端选择
        doctor_id = request.POST.get("assigned_doctor_id")
        if doctor_id:
            try:
                assigned_doctor = bound_doctors.get(id=int(doctor_id))
            except (User.DoesNotExist, ValueError):
                messages.error(request, "选择的医生无效")
                return redirect("/detect/")
        else:
            messages.error(request, "您绑定了多个医生，请选择要发送给哪位医生")
            return redirect("/detect/")
    # 如果没有绑定医生，assigned_doctor 保持为 None

    upload = FundusUpload.objects.create(
        patient=request.user,
        image=file,
        status=UploadStatus.PENDING,
        assigned_doctor=assigned_doctor,
    )

    if assigned_doctor:
        Notification.objects.create(
            recipient=assigned_doctor,
            type=NotificationType.NEW_UPLOAD,
            upload=upload,
            message=f"患者 {request.user.username} 上传了新的眼底图片待处理",
        )

    messages.success(request, "上传成功，已进入检测队列")
    return redirect("/detect/")


@role_required({UserRole.USER})
def my_reports(request):
    # 查询两种方式关联的报告：1) 直接绑定为patient 2) 通过NEW_REPORT通知关联
    uploads = (
        FundusUpload.objects.filter(
            Q(patient=request.user) | Q(notification__recipient=request.user, notification__type=NotificationType.NEW_REPORT),
            is_deleted=False,
        )
        .distinct()
        .order_by("-created_at")
    )
    # 用户进入“我的报告”即认为已查看新报告红点
    # 标记当前页面展示的所有报告关联的通知为已读
    Notification.objects.filter(
        recipient=request.user,
        is_read=False,
        type=NotificationType.NEW_REPORT,
        upload__in=uploads,
    ).update(is_read=True)
    return render(request, "core/my_reports.html", {"uploads": uploads})


@role_required({UserRole.USER})
@require_http_methods(["POST"])
def delete_report(request, upload_id: int):
    upload = get_object_or_404(FundusUpload, id=upload_id, patient=request.user, is_deleted=False)
    upload.is_deleted = True
    upload.save(update_fields=["is_deleted"])
    messages.success(request, "报告已删除")
    return redirect("/me/reports/")


@role_required({UserRole.USER})
def report_detail(request, upload_id: int):
    upload = (
        FundusUpload.objects.filter(
            Q(id=upload_id, patient=request.user) | Q(id=upload_id, notification__recipient=request.user, notification__type=NotificationType.NEW_REPORT),
            is_deleted=False,
        )
        .distinct()
        .first()
    )
    if not upload:
        raise Http404("报告不存在")
    Notification.objects.filter(
        recipient=request.user,
        is_read=False,
        type=NotificationType.NEW_REPORT,
        upload=upload,
    ).update(is_read=True)
    # 优先使用保存结果中的 labels 和 probs 对应关系（避免排序后索引错位）
    scored = []
    if isinstance(upload.ai_result, dict):
        saved_labels = upload.ai_result.get("labels") or []
        saved_probs = upload.ai_result.get("probs") or []
        if saved_labels and len(saved_labels) == len(saved_probs):
            # 使用保存的对应关系
            for label, prob in zip(saved_labels, saved_probs):
                try:
                    scored.append((label, float(prob)))
                except Exception:  # noqa: BLE001
                    scored.append((label, 0.0))
        else:
            # 回退到固定索引
            probs = saved_probs
            for i, name in enumerate(DISEASE_NAMES):
                val = 0.0
                if i < len(probs):
                    try:
                        val = float(probs[i])
                    except Exception:  # noqa: BLE001
                        val = 0.0
                scored.append((name, val))
    else:
        # 没有AI结果时显示固定疾病列表
        for name in DISEASE_NAMES:
            scored.append((name, 0.0))

    # 如果结果不是从保存的 labels 构建的，需要排序
    if not (isinstance(upload.ai_result, dict) and upload.ai_result.get("labels")):
        scored.sort(key=lambda x: x[1], reverse=True)

    # 显示全部9类疾病
    rows = [{"name": name, "prob": round(prob, 4)} for name, prob in scored]
    return render(request, "core/report_detail.html", {"upload": upload, "rows": rows})


@role_required({UserRole.USER})
@require_http_methods(["GET", "POST"])
def binding_inbox(request):
    if request.method == "POST":
        action = request.POST.get("action")
        req_id = int(request.POST.get("request_id") or "0")
        req = get_object_or_404(DoctorBindingRequest, id=req_id, patient=request.user)
        if req.status != BindingStatus.PENDING:
            messages.info(request, "该申请已处理")
            return redirect("/me/bindings/")

        req.responded_at = timezone.now()
        if action == "accept":
            req.status = BindingStatus.ACCEPTED
            req.save(update_fields=["status", "responded_at"])

            archive = _ensure_patient_archive(request.user)
            if archive.primary_doctor is None:
                archive.primary_doctor = req.doctor
                archive.save(update_fields=["primary_doctor"])

            Notification.objects.filter(
                recipient=request.user,
                type=NotificationType.BINDING_REQUEST,
                binding=req,
            ).update(is_read=True)

            Notification.objects.create(
                recipient=req.doctor,
                type=NotificationType.BINDING_ACCEPTED,
                binding=req,
                message=f"患者 {request.user.username} 已同意你的绑定申请",
            )
            messages.success(request, "已同意绑定申请")
        else:
            req.status = BindingStatus.REJECTED
            req.save(update_fields=["status", "responded_at"])
            Notification.objects.filter(
                recipient=request.user,
                type=NotificationType.BINDING_REQUEST,
                binding=req,
            ).update(is_read=True)
            messages.success(request, "已拒绝绑定申请")

        return redirect("/me/bindings/")

    pending = (
        DoctorBindingRequest.objects.filter(patient=request.user, status=BindingStatus.PENDING)
        .select_related("doctor")
        .order_by("-created_at")
    )
    # 解绑申请通知
    unbinding_notifications = (
        Notification.objects.filter(
            recipient=request.user,
            type=NotificationType.UNBINDING_REQUEST,
            is_read=False,
        )
        .select_related("binding", "binding__doctor")
        .order_by("-created_at")
    )
    response = render(request, "core/binding_inbox.html", {
        "pending": pending,
        "unbinding_notifications": unbinding_notifications,
    })
    response['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response['Pragma'] = 'no-cache'
    response['Expires'] = '0'
    return response


@role_required({UserRole.USER, UserRole.DOCTOR, UserRole.ADMIN})
@require_http_methods(["GET", "POST"])
def profile_edit(request):
    profile = request.user.profile
    if request.method == "POST":
        nickname = (request.POST.get("nickname") or "").strip()
        phone = (request.POST.get("phone") or "").strip()
        hospital = (request.POST.get("hospital") or "").strip()
        title = (request.POST.get("title") or "").strip()
        
        if not nickname:
            messages.error(request, "昵称不能为空")
        else:
            # 如果修改了手机号，检查是否与同角色的其他用户冲突
            if phone and phone != profile.phone:
                existing = UserProfile.objects.filter(
                    phone=phone, role=profile.role
                ).exclude(user=request.user).first()
                if existing:
                    role_display = "普通用户" if profile.role == UserRole.USER else "医生"
                    messages.error(request, f"该手机号已被其他{role_display}账号使用")
                    return redirect("/me/profile/")
            
            profile.nickname = nickname
            profile.phone = phone
            if profile.role == UserRole.DOCTOR:
                profile.hospital = hospital
                profile.title = title
            profile.save()
            messages.success(request, "个人资料已更新")
        return redirect("/me/profile/")

    return render(request, "core/profile_edit.html", {"profile": profile})


@role_required({UserRole.USER, UserRole.DOCTOR, UserRole.ADMIN})
@require_http_methods(["GET", "POST"])
def password_change(request):
    if request.method == "POST":
        old_password = request.POST.get("old_password") or ""
        new_password = request.POST.get("new_password") or ""
        confirm_password = request.POST.get("confirm_password") or ""
        
        if not old_password:
            messages.error(request, "请输入当前密码")
        elif not new_password:
            messages.error(request, "请输入新密码")
        elif len(new_password) < 8:
            messages.error(request, "新密码长度至少为8位")
        elif not any(char.isalpha() for char in new_password) or not any(char.isdigit() for char in new_password):
            messages.error(request, "新密码必须包含字母和数字")
        elif new_password != confirm_password:
            messages.error(request, "两次输入的新密码不一致")
        else:
            user = request.user
            if user.check_password(old_password):
                user.set_password(new_password)
                user.save()
                messages.success(request, "密码修改成功，请重新登录")
                return redirect("/accounts/logout/")
            else:
                messages.error(request, "当前密码错误")
        return redirect("/me/password/")

    return render(request, "core/password_change.html")


@role_required({UserRole.DOCTOR, UserRole.ADMIN})
def doctor_dashboard(request):
    q = (request.GET.get("q") or "").strip()
    
    # 待处理上传（支持搜索）
    pending_uploads_query = FundusUpload.objects.filter(
        assigned_doctor=request.user, 
        status=UploadStatus.PENDING,
        is_deleted=False
    ).select_related("patient").order_by("-created_at")
    
    if q:
        # 搜索患者相关信息时，只显示有患者的记录
        pending_uploads_query = pending_uploads_query.filter(
            Q(patient__username__icontains=q) | 
            Q(patient__profile__phone__icontains=q)
        )
    
    pending_uploads = pending_uploads_query
    
    # 已处理上传（支持搜索）
    processed_uploads_query = FundusUpload.objects.filter(
        assigned_doctor=request.user, 
        status=UploadStatus.REVIEWED,
        is_deleted=False
    ).select_related("patient").order_by("-created_at")
    
    if q:
        # 搜索患者相关信息时，只显示有患者的记录
        processed_uploads_query = processed_uploads_query.filter(
            Q(patient__username__icontains=q) | 
            Q(patient__profile__phone__icontains=q)
        )
    
    processed_uploads = processed_uploads_query
    
    # 历史检测记录（支持搜索）
    all_uploads_query = FundusUpload.objects.filter(
        assigned_doctor=request.user,
        is_deleted=False
    ).select_related("patient").order_by("-created_at")
    
    if q:
        # 搜索患者相关信息时，只显示有患者的记录
        all_uploads_query = all_uploads_query.filter(
            Q(patient__username__icontains=q) | 
            Q(patient__profile__phone__icontains=q)
        )
    
    all_uploads = all_uploads_query
    
    # 已绑定患者（支持搜索）
    accepted_patients_query = DoctorBindingRequest.objects.filter(
        doctor=request.user, 
        status=BindingStatus.ACCEPTED
    ).select_related("patient").order_by("-responded_at")
    
    if q:
        accepted_patients_query = accepted_patients_query.filter(
            Q(patient__username__icontains=q) | 
            Q(patient__profile__phone__icontains=q)
        )
    
    accepted_patients = accepted_patients_query
    
    # 统计分析数据
    # 只统计已生成报告的数据（有reviewed_at时间戳表示已生成报告）
    
    # 个人已处理病例分布
    personal_disease_distribution = {}
    personal_uploads = FundusUpload.objects.filter(
        assigned_doctor=request.user, 
        status=UploadStatus.REVIEWED, 
        reviewed_at__isnull=False,  # 确保已生成报告
        ai_result__isnull=False,
        is_deleted=False
    )
    
    for upload in personal_uploads:
        # 检查是否有医生选择的诊断结果
        if isinstance(upload.ai_result, dict):
            # 优先使用医生选择的诊断（如果有）
            doctor_diagnosis = upload.ai_result.get("doctor_diagnosis", [])
            if doctor_diagnosis:
                for diagnosis in doctor_diagnosis:
                    if diagnosis in personal_disease_distribution:
                        personal_disease_distribution[diagnosis] += 1
                    else:
                        personal_disease_distribution[diagnosis] = 1
            # 如果没有医生选择的诊断，使用AI分析结果作为备选
            elif upload.ai_result.get("labels"):
                for label in upload.ai_result.get("labels")[:3]:  # 取前3个结果
                    if label in personal_disease_distribution:
                        personal_disease_distribution[label] += 1
                    else:
                        personal_disease_distribution[label] = 1
    
    # 全平台已处理病例分布
    platform_disease_distribution = {}
    platform_uploads = FundusUpload.objects.filter(
        status=UploadStatus.REVIEWED, 
        reviewed_at__isnull=False,  # 确保已生成报告
        ai_result__isnull=False,
        is_deleted=False
    )
    
    for upload in platform_uploads:
        # 检查是否有医生选择的诊断结果
        if isinstance(upload.ai_result, dict):
            # 优先使用医生选择的诊断（如果有）
            doctor_diagnosis = upload.ai_result.get("doctor_diagnosis", [])
            if doctor_diagnosis:
                for diagnosis in doctor_diagnosis:
                    if diagnosis in platform_disease_distribution:
                        platform_disease_distribution[diagnosis] += 1
                    else:
                        platform_disease_distribution[diagnosis] = 1
            # 如果没有医生选择的诊断，使用AI分析结果作为备选
            elif upload.ai_result.get("labels"):
                for label in upload.ai_result.get("labels")[:3]:  # 取前3个结果
                    if label in platform_disease_distribution:
                        platform_disease_distribution[label] += 1
                    else:
                        platform_disease_distribution[label] = 1
    
    # 病例趋势变化（最近30天）
    import datetime
    thirty_days_ago = datetime.datetime.now() - datetime.timedelta(days=30)
    
    personal_trend = {}
    personal_trend_uploads = FundusUpload.objects.filter(
        assigned_doctor=request.user, 
        status=UploadStatus.REVIEWED, 
        reviewed_at__isnull=False,  # 确保已生成报告
        created_at__gte=thirty_days_ago,
        is_deleted=False
    )
    
    for upload in personal_trend_uploads:
        date_key = upload.created_at.strftime("%Y-%m-%d")
        if date_key in personal_trend:
            personal_trend[date_key] += 1
        else:
            personal_trend[date_key] = 1
    
    # 排序日期
    sorted_personal_trend = dict(sorted(personal_trend.items()))
    
    return render(
        request,
        "core/doctor_dashboard.html",
        {
            "pending_uploads": pending_uploads, 
            "processed_uploads": processed_uploads, 
            "all_uploads": all_uploads, 
            "accepted_patients": accepted_patients, 
            "q": q,
            "personal_disease_distribution": personal_disease_distribution,
            "platform_disease_distribution": platform_disease_distribution,
            "personal_trend": sorted_personal_trend
        },
    )


@role_required({UserRole.DOCTOR})
def doctor_search_patients(request):
    q = (request.GET.get("q") or "").strip()
    results = []
    if q:
        # 搜索所有普通用户
        users = (
            User.objects.filter(
                Q(username__icontains=q) | Q(profile__phone__icontains=q),
                profile__role=UserRole.USER,
            )
            .select_related("profile")
            .order_by("username")[:20]
        )
        # 标记每个用户是否已与当前医生绑定
        bound_patient_ids = set(
            DoctorBindingRequest.objects.filter(
                doctor=request.user,
                patient__in=users,
                status=BindingStatus.ACCEPTED,
            ).values_list("patient_id", flat=True)
        )
        results = [
            {"user": user, "is_bound": user.id in bound_patient_ids}
            for user in users
        ]
    
    # 如果是AJAX请求，返回JSON格式
    if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
        patients_data = [
            {
                "id": item["user"].id,
                "username": item["user"].username,
                "phone": item["user"].profile.phone if hasattr(item["user"], 'profile') else None,
                "is_bound": item["is_bound"],
            }
            for item in results
        ]
        return JsonResponse({"patients": patients_data})
    
    return render(request, "core/doctor_search_patients.html", {"q": q, "results": results})


@role_required({UserRole.DOCTOR})
@require_http_methods(["POST"])
def doctor_send_binding_request(request, patient_id: int):
    patient = get_object_or_404(User, id=patient_id, profile__role=UserRole.USER)

    # 检查是否已存在 accepted 的绑定关系
    accepted = DoctorBindingRequest.objects.filter(
        doctor=request.user,
        patient=patient,
        status=BindingStatus.ACCEPTED,
    ).first()
    if accepted:
        messages.info(request, "该患者已与你绑定，无需重复申请")
        return redirect("/doctor/search/?q=")

    # 检查是否已发送过 pending 申请
    pending = DoctorBindingRequest.objects.filter(
        doctor=request.user,
        patient=patient,
        status=BindingStatus.PENDING,
    ).first()
    if pending:
        messages.info(request, "你已发送过绑定申请，请等待用户处理")
        return redirect("/doctor/search/?q=")

    req = DoctorBindingRequest.objects.create(doctor=request.user, patient=patient)
    Notification.objects.create(
        recipient=patient,
        type=NotificationType.BINDING_REQUEST,
        binding=req,
        message=f"医生 {request.user.username} 向你发起绑定申请",
    )
    messages.success(request, "绑定申请已发送")
    return redirect("/doctor/search/?q=")


@role_required({UserRole.DOCTOR})
@require_http_methods(["POST"])
def doctor_unbind_patient(request, patient_id: int):
    """
    医生发起解绑申请：发送解绑通知给患者，等待患者确认
    """
    binding = DoctorBindingRequest.objects.filter(
        doctor=request.user,
        patient_id=patient_id,
        status=BindingStatus.ACCEPTED,
    ).first()
    if not binding:
        messages.error(request, "绑定关系不存在")
        return redirect("/doctor/")

    # 检查是否已发送过解绑申请
    existing_unbind = Notification.objects.filter(
        recipient=binding.patient,
        type=NotificationType.UNBINDING_REQUEST,
        binding=binding,
        is_read=False,
    ).first()
    if existing_unbind:
        messages.info(request, "你已发送过解绑申请，请等待患者处理")
        return redirect("/doctor/")

    Notification.objects.create(
        recipient=binding.patient,
        type=NotificationType.UNBINDING_REQUEST,
        binding=binding,
        message=f"医生 {request.user.username} 申请解除与你的绑定关系",
    )
    messages.success(request, "解绑申请已发送，等待患者确认")
    return redirect("/doctor/")


@role_required({UserRole.USER})
@require_http_methods(["POST"])
def patient_handle_unbinding(request, binding_id: int):
    """
    患者处理解绑申请：同意或拒绝
    """
    action = request.POST.get("action")
    binding = get_object_or_404(
        DoctorBindingRequest,
        id=binding_id,
        patient=request.user,
        status=BindingStatus.ACCEPTED,
    )

    # 处理前先找到对应的解绑通知并标记为已读/删除
    Notification.objects.filter(
        recipient=request.user,
        type=NotificationType.UNBINDING_REQUEST,
        binding=binding,
    ).update(is_read=True)

    if action == "accept":
        doctor = binding.doctor
        binding.delete()
        Notification.objects.create(
            recipient=doctor,
            type=NotificationType.UNBINDING_ACCEPTED,
            message=f"患者 {request.user.username} 已同意解除绑定关系",
        )
        messages.success(request, "已同意解除绑定关系")
    elif action == "reject":
        Notification.objects.create(
            recipient=binding.doctor,
            type=NotificationType.UNBINDING_REJECTED,
            message=f"患者 {request.user.username} 拒绝了解除绑定关系的申请",
        )
        messages.success(request, "已拒绝解绑申请")
    else:
        messages.error(request, "无效的操作")

    return redirect("/me/bindings/")


import threading
import queue

# 存储检测进度的字典，键为任务ID，值为进度百分比
detection_progress = {}

# 后台检测线程
def _run_ai_inference_background(image_path, model_types, task_id, upload_id, send_to_patient):
    """
    后台运行AI推理并更新进度
    """
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        from django.utils import timezone
        logger.info(f"开始后台推理，任务ID: {task_id}, 模型类型: {model_types}")
        total_models = len(model_types)
        progress = 0
        detection_progress[task_id] = progress
        
        ai_results = {}
        model_success = False
        
        # 确保ensemble模型先运行
        # 分离ensemble模型和其他模型
        ensemble_models = [model for model in model_types if model == "ensemble"]
        other_models = [model for model in model_types if model != "ensemble"]
        
        # 先运行ensemble模型
        ensemble_result = None
        for model_type in ensemble_models:
            try:
                # 更新进度
                progress = int(25)  # 假设ensemble模型占25%进度
                detection_progress[task_id] = progress
                logger.info(f"处理模型: {model_type}, 进度: {progress}%")
                
                # 运行推理
                result = _run_ai_inference(image_path, model_type=model_type)
                ai_results[model_type] = result
                logger.info(f"模型 {model_type} 推理完成")
                
                # 检查是否有模型成功运行
                if result.get("mode") == "model":
                    model_success = True
                    # 保存ensemble模型的结果
                    ensemble_result = result
            except Exception as e:
                logger.error(f"模型 {model_type} 推理失败: {e}")
                import traceback
                logger.error(traceback.format_exc())
                # 记录错误信息
                ai_results[model_type] = {
                    "mode": "error",
                    "reason": f"模型推理失败: {e}",
                    "labels": [],
                    "probs": [],
                    "model_type": model_type
                }
        
        # 运行其他模型
        for i, model_type in enumerate(other_models):
            try:
                # 更新进度
                progress = int(25 + (i + 1) / len(other_models) * 75)  # 剩余75%进度
                detection_progress[task_id] = progress
                logger.info(f"处理模型 {i+1}/{len(other_models)}: {model_type}, 进度: {progress}%")
                
                # 如果是分级模型，需要先检查ensemble结果
                if (model_type == "amd_grading" or model_type == "dr_grading") and ensemble_result:
                    # 检查是否需要运行分级模型
                    if model_type == "amd_grading":
                        # 检查ensemble结果中AMD的概率
                        amd_index = None
                        for j, disease in enumerate(ensemble_result["labels"]):
                            if "年龄相关性黄斑变性" in disease:
                                amd_index = j
                                break
                        # 总是运行AMD分级检测，不管概率多低
                        # if amd_index is None or ensemble_result["probs"][amd_index] < 0.5:
                        #     logger.info(f"AMD概率低于0.5，跳过AMD分级检测")
                        #     continue
                    elif model_type == "dr_grading":
                        # 检查ensemble结果中DR的概率
                        dr_index = None
                        for j, disease in enumerate(ensemble_result["labels"]):
                            if "糖尿病视网膜病变" in disease:
                                dr_index = j
                                break
                        # 总是运行DR分级检测，不管概率多低
                        # if dr_index is None or ensemble_result["probs"][dr_index] < 0.5:
                        #     logger.info(f"DR概率低于0.5，跳过DR分级检测")
                        #     continue
                
                # 运行推理
                result = _run_ai_inference(image_path, model_type=model_type)
                ai_results[model_type] = result
                logger.info(f"模型 {model_type} 推理完成")
                
                # 检查是否有模型成功运行
                if result.get("mode") == "model":
                    model_success = True
            except Exception as e:
                logger.error(f"模型 {model_type} 推理失败: {e}")
                import traceback
                logger.error(traceback.format_exc())
                # 记录错误信息
                ai_results[model_type] = {
                    "mode": "error",
                    "reason": f"模型推理失败: {e}",
                    "labels": [],
                    "probs": [],
                    "model_type": model_type
                }
        
        # 合并结果，只使用成功运行的模型结果
        all_diseases = {}
        grading_results = {}
        
        # 保留之前保存的ensemble模型结果
        
        for model, result in ai_results.items():
            if result.get("mode") == "model":
                # 根据模型类型处理不同的结果格式
                if model == "ensemble":
                    # 保存原始ensemble结果
                    ensemble_result = result
                    # 处理疾病初筛结果（多标签分类）
                    for i, (disease, prob) in enumerate(zip(result["labels"], result["probs"])):
                        if disease not in all_diseases or prob > all_diseases[disease]:
                            all_diseases[disease] = prob
                elif model == "dr_grading" or model == "amd_grading":
                    # 处理分级模型结果
                    if result["labels"]:
                        grading_results[model] = {
                            "label": result["labels"][0],
                            "prob": max(result["probs"]),
                            "labels": result["labels"],
                            "probs": result["probs"]
                        }
        
        # 构建最终结果
        if all_diseases or grading_results:
            # 处理疾病初筛结果
            sorted_diseases = []
            if all_diseases:
                sorted_diseases = sorted(all_diseases.items(), key=lambda x: x[1], reverse=True)
            
            # 构建标签和概率列表
            labels = [d[0] for d in sorted_diseases]
            probs = [float(d[1]) for d in sorted_diseases]  # 转换为Python原生类型
            
            # 添加分级结果到标签中
            if grading_results.get("dr_grading"):
                labels.append(f"DR分级: {grading_results['dr_grading']['label']}")
                probs.append(float(grading_results['dr_grading']['prob']))  # 转换为Python原生类型
            if grading_results.get("amd_grading"):
                labels.append(f"AMD分级: {grading_results['amd_grading']['label']}")
                probs.append(float(grading_results['amd_grading']['prob']))  # 转换为Python原生类型
            
            # 转换grading_results中的数值类型
            for model in grading_results:
                if isinstance(grading_results[model], dict):
                    if 'prob' in grading_results[model]:
                        grading_results[model]['prob'] = float(grading_results[model]['prob'])
            
            final_result = {
                "mode": "model",
                "labels": labels,
                "probs": probs,
                "models_used": model_types,
                "grading_results": grading_results
            }
            
            # 如果有ensemble模型的原始结果，使用它的labels和probs
            if ensemble_result:
                final_result["labels"] = ensemble_result["labels"]
                final_result["probs"] = [float(p) for p in ensemble_result["probs"]]  # 转换为Python原生类型
        else:
            # 所有模型都失败，返回错误信息
            final_result = {
                "mode": "error",
                "reason": "所有模型均加载失败",
                "labels": [],
                "probs": [],
                "models_used": model_types
            }
        
        # 更新上传记录
        try:
            upload = FundusUpload.objects.get(id=upload_id)
            upload.ai_result = final_result
            upload.status = UploadStatus.REVIEWED
            upload.reviewed_by = upload.assigned_doctor
            upload.reviewed_at = timezone.now()
            upload.save(
                update_fields=[
                    "ai_result",
                    "status",
                    "reviewed_by",
                    "reviewed_at",
                ]
            )
            logger.info(f"上传记录已更新，ID: {upload_id}")
            
            # 发送通知给患者
            if send_to_patient and upload.patient:
                Notification.objects.create(
                    recipient=upload.patient,
                    type=NotificationType.NEW_REPORT,
                    upload=upload,
                    message="你的最新检测报告已生成",
                )
                logger.info(f"已通知患者: {upload.patient.username}")
        except Exception as e:
            logger.error(f"更新上传记录失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        # 完成后保存结果
        detection_progress[task_id] = {
            "status": "completed",
            "results": ai_results
        }
        logger.info(f"后台推理完成，任务ID: {task_id}")
    except Exception as e:
        logger.error(f"后台推理线程失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        # 保存错误状态
        detection_progress[task_id] = {
            "status": "error",
            "error": str(e)
        }

@role_required({UserRole.DOCTOR, UserRole.ADMIN})
@require_http_methods(["GET", "POST"])
def doctor_review_upload(request, upload_id: int):
    import logging
    logger = logging.getLogger(__name__)
    
    if request.user.profile.role == UserRole.ADMIN:
        upload = get_object_or_404(FundusUpload, id=upload_id)
    else:
        upload = get_object_or_404(FundusUpload, id=upload_id, assigned_doctor=request.user)
    
    # 处理模型选择和AI推理
    ai_results = {}
    selected_models = request.POST.getlist("models") or []
    analyzed = False
    task_id = None
    
    # 如果已经有AI结果且状态为已处理，直接使用保存的结果
    if upload.ai_result and isinstance(upload.ai_result, dict) and upload.ai_result.get("labels") and upload.status == UploadStatus.REVIEWED:
        analyzed = True
        # 使用保存的AI结果，而不是重新运行模型
        # 从保存的结果中提取各个模型的结果
        models_used = upload.ai_result.get("models_used", ["ensemble"])
        
        # 直接使用保存的结果
        # 对于ensemble模型，使用保存的labels和probs
        ai_results["ensemble"] = {
            "mode": "model",
            "labels": upload.ai_result.get("labels", []),
            "probs": upload.ai_result.get("probs", []),
            "model_type": "ensemble"
        }
        
        # 对于分级模型，从grading_results中提取
        grading_results = upload.ai_result.get("grading_results", {})
        
        # 从保存的结果中提取分级模型的结果
        if "amd_grading" in models_used and grading_results.get("amd_grading"):
            amd_result = grading_results["amd_grading"]
            # 按概率排序
            labels = amd_result.get("labels", [])
            probs = amd_result.get("probs", [])
            # 组合标签和概率，按概率降序排序
            sorted_items = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
            sorted_labels = [item[0] for item in sorted_items]
            sorted_probs = [item[1] for item in sorted_items]
            ai_results["amd_grading"] = {
                "mode": "model",
                "labels": sorted_labels,
                "probs": sorted_probs,
                "model_type": "amd_grading"
            }
        elif "amd_grading" in models_used:
            # 如果保存的结果中没有AMD分级结果，运行AMD分级模型
            result = _run_ai_inference(upload.image.path, model_type="amd_grading")
            # 按概率排序
            if result.get("mode") == "model":
                labels = result.get("labels", [])
                probs = result.get("probs", [])
                # 组合标签和概率，按概率降序排序
                sorted_items = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
                sorted_labels = [item[0] for item in sorted_items]
                sorted_probs = [item[1] for item in sorted_items]
                result["labels"] = sorted_labels
                result["probs"] = sorted_probs
            ai_results["amd_grading"] = result
        
        if "dr_grading" in models_used and grading_results.get("dr_grading"):
            dr_result = grading_results["dr_grading"]
            # 按概率排序
            labels = dr_result.get("labels", [])
            probs = dr_result.get("probs", [])
            # 组合标签和概率，按概率降序排序
            sorted_items = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
            sorted_labels = [item[0] for item in sorted_items]
            sorted_probs = [item[1] for item in sorted_items]
            ai_results["dr_grading"] = {
                "mode": "model",
                "labels": sorted_labels,
                "probs": sorted_probs,
                "model_type": "dr_grading"
            }
        elif "dr_grading" in models_used:
            # 如果保存的结果中没有DR分级结果，运行DR分级模型
            result = _run_ai_inference(upload.image.path, model_type="dr_grading")
            # 按概率排序
            if result.get("mode") == "model":
                labels = result.get("labels", [])
                probs = result.get("probs", [])
                # 组合标签和概率，按概率降序排序
                sorted_items = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
                sorted_labels = [item[0] for item in sorted_items]
                sorted_probs = [item[1] for item in sorted_items]
                result["labels"] = sorted_labels
                result["probs"] = sorted_probs
            ai_results["dr_grading"] = result
        
        logger.info("使用保存的AI结果，跳过模型重新推理")
    
    if request.method == "POST":
        # 检查是否是重新检测请求
        if "reanalyze" in request.POST:
            # 保存当前的医生诊断和评价信息
            current_ai_result = upload.ai_result
            current_doctor_comment = upload.doctor_comment
            
            # 将状态设置为未处理
            upload.status = UploadStatus.PENDING
            upload.reviewed_by = None
            upload.reviewed_at = None
            upload.is_reported = False
            # 保留AI结果和医生评论，以便重新检测后恢复
            # 注意：这里不清除 ai_result 和 doctor_comment，保留之前的诊断信息
            upload.save(update_fields=["status", "reviewed_by", "reviewed_at", "is_reported"])
            messages.success(request, "已将报告标记为未处理，可以重新检测")
            return redirect(request.path)
        
        # 检查是否是分析请求
        if "analyze" in request.POST:
            # 检查是否选择了模型
            if not selected_models:
                if _wants_json(request):
                    return JsonResponse({"error": "请至少选择一个模型"}, status=400)
                else:
                    messages.error(request, "请至少选择一个模型")
                    return redirect(request.path)
            
            # 生成任务ID
            import uuid
            task_id = str(uuid.uuid4())
            
            # 启动后台线程运行推理
            thread = threading.Thread(
                target=_run_ai_inference_background,
                args=(upload.image.path, selected_models, task_id, upload.id, False)
            )
            thread.daemon = True
            thread.start()
            
            # 返回任务ID给前端
            if _wants_json(request):
                return JsonResponse({"task_id": task_id})
            else:
                # 对于非JSON请求，重定向回原页面
                return redirect(request.path)
        # 检查是否是提交评论请求
        elif "doctor_comment" in request.POST:
            comment = (request.POST.get("doctor_comment") or "").strip()
            task_id = request.POST.get("task_id")
            
            # 处理患者信息
            patient_id = request.POST.get("patient_id")
            
            # 如果有patient_id，使用现有的患者
            if patient_id:
                try:
                    upload.patient = User.objects.get(id=patient_id, profile__role=UserRole.USER)
                except User.DoesNotExist:
                    messages.error(request, "患者不存在")
                    return redirect(request.path)
            # 如果没有patient_id且上传记录也没有绑定患者，显示错误
            elif not upload.patient:
                messages.error(request, "请先搜索并选择患者后才能发送报告")
                return redirect(request.path)
            
            # 获取推理结果
            if task_id and task_id in detection_progress:
                progress_data = detection_progress[task_id]
                if isinstance(progress_data, dict) and progress_data.get("status") == "completed":
                    ai_results = progress_data.get("results", {})
            
            # 如果没有结果，优先使用已保存的AI结果，避免重新运行推理
            if not ai_results:
                if upload.ai_result and isinstance(upload.ai_result, dict) and upload.ai_result.get("labels"):
                    # 使用已保存的AI结果
                    saved_models_used = upload.ai_result.get("models_used", ["ensemble"])
                    ai_results["ensemble"] = {
                        "mode": "model",
                        "labels": upload.ai_result.get("labels", []),
                        "probs": upload.ai_result.get("probs", []),
                        "model_type": "ensemble"
                    }
                    grading_results_saved = upload.ai_result.get("grading_results", {})
                    if grading_results_saved.get("amd_grading"):
                        amd_result = grading_results_saved["amd_grading"]
                        labels = amd_result.get("labels", [])
                        probs = amd_result.get("probs", [])
                        sorted_items = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
                        ai_results["amd_grading"] = {
                            "mode": "model",
                            "labels": [item[0] for item in sorted_items],
                            "probs": [item[1] for item in sorted_items],
                            "model_type": "amd_grading"
                        }
                    if grading_results_saved.get("dr_grading"):
                        dr_result = grading_results_saved["dr_grading"]
                        labels = dr_result.get("labels", [])
                        probs = dr_result.get("probs", [])
                        sorted_items = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)
                        ai_results["dr_grading"] = {
                            "mode": "model",
                            "labels": [item[0] for item in sorted_items],
                            "probs": [item[1] for item in sorted_items],
                            "model_type": "dr_grading"
                        }
                else:
                    # 已保存结果无效，才重新运行推理
                    saved_models_used = upload.ai_result.get("models_used", []) if upload.ai_result else []
                    models_to_use = saved_models_used if saved_models_used else selected_models
                    for model_type in models_to_use:
                        ai_results[model_type] = _run_ai_inference(upload.image.path, model_type=model_type)
            
            # 合并结果，只使用成功运行的模型结果
            all_diseases = {}
            model_success = False
            grading_results = {}
            
            for model, result in ai_results.items():
                if result.get("mode") == "model":
                    model_success = True
                    if model == "ensemble":
                        # 处理疾病初筛结果（多标签分类）
                        for i, (disease, prob) in enumerate(zip(result["labels"], result["probs"])):
                            if disease not in all_diseases or prob > all_diseases[disease]:
                                all_diseases[disease] = prob
                    elif model == "dr_grading" or model == "amd_grading":
                        # 处理分级模型结果
                        if result["labels"]:
                            grading_results[model] = {
                                "label": result["labels"][0],
                                "prob": max(result["probs"]),
                                "labels": result["labels"],
                                "probs": result["probs"]
                            }
            
            # 按概率排序，保存所有9类疾病
            if all_diseases or grading_results:
                sorted_diseases = []
                if all_diseases:
                    sorted_diseases = sorted(all_diseases.items(), key=lambda x: x[1], reverse=True)
                
                # 使用之前保存的models_used值，如果没有则使用selected_models
                saved_models_used = upload.ai_result.get("models_used", []) if upload.ai_result else []
                final_models_used = saved_models_used if saved_models_used else selected_models
                
                # 确保保存所有9类疾病
                # 获取完整的疾病列表
                complete_diseases = {}
                # 首先添加检测到的疾病
                for disease, prob in sorted_diseases:
                    complete_diseases[disease] = prob
                # 然后添加可能缺失的疾病，概率设为0
                all_disease_names = ["健康样本", "糖尿病视网膜病变(DR)", "年龄相关性黄斑变性(AMD)", "青光眼", "近视", "视网膜静脉阻塞(RVO)", "LASIK斑", "高血压视网膜病变", "其他疾病"]
                for disease in all_disease_names:
                    if disease not in complete_diseases:
                        complete_diseases[disease] = 0.0
                # 重新排序
                sorted_complete_diseases = sorted(complete_diseases.items(), key=lambda x: x[1], reverse=True)
                
                final_result = {
                    "mode": "model",
                    "labels": [d[0] for d in sorted_complete_diseases],
                    "probs": [float(d[1]) for d in sorted_complete_diseases],
                    "models_used": final_models_used,
                    "grading_results": grading_results
                }
            else:
                # 所有模型都失败，返回错误信息
                # 使用之前保存的models_used值，如果没有则使用selected_models
                saved_models_used = upload.ai_result.get("models_used", []) if upload.ai_result else []
                final_models_used = saved_models_used if saved_models_used else selected_models
                
                final_result = {
                    "mode": "error",
                    "reason": "所有模型均加载失败",
                    "labels": [],
                    "probs": [],
                    "models_used": final_models_used,
                    "grading_results": {}
                }
            
            # 收集医生选择的诊断结果
            doctor_diagnosis = []
            
            # 处理复选框（疾病初筛）
            if 'diagnosis_ensemble' in request.POST:
                # 可能有多个值
                ensemble_values = request.POST.getlist('diagnosis_ensemble')
                doctor_diagnosis.extend(ensemble_values)
            
            # 处理单选框（AMD分级）
            if 'diagnosis_amd' in request.POST:
                amd_value = request.POST.get('diagnosis_amd')
                if amd_value:
                    doctor_diagnosis.append(amd_value)
            
            # 处理单选框（DR分级）
            if 'diagnosis_dr' in request.POST:
                dr_value = request.POST.get('diagnosis_dr')
                if dr_value:
                    doctor_diagnosis.append(dr_value)
            
            # 将医生选择的诊断结果添加到final_result中
            if doctor_diagnosis:
                final_result["doctor_diagnosis"] = doctor_diagnosis
            
            # 如果医生没有填写评价，自动生成评价
            if not comment:
                selected_diagnoses_text = ''
                if doctor_diagnosis and len(doctor_diagnosis) > 0:
                    selected_diagnoses_text = '、'.join(doctor_diagnosis)
                elif ai_results.get('ensemble', {}).get('labels'):
                    selected_diagnoses_text = '、'.join(ai_results['ensemble']['labels'])
                
                if selected_diagnoses_text:
                    comment = f"经AI辅助诊断及医生审核，初步诊断为：{selected_diagnoses_text}。建议患者定期复查，如有不适请及时就医。"
                else:
                    comment = ""
            
            # 生成报告编码：使用上传时间+当日生成时间的毫秒码+医生识别码
            # 上传时间码格式：年月日时分秒
            upload_time_code = upload.created_at.strftime("%Y%m%d%H%M%S")
            # 当日生成时间的毫秒码
            current_time = timezone.now()
            ms_code = str(int(current_time.timestamp() * 1000))[-4:]
            # 获取医生识别码
            doctor_id = request.user.profile.doctor_id or "0000"
            # 生成报告编码
            report_code = f"{upload_time_code}-{ms_code}-{doctor_id}"
            
            # 根据医生选择是否发送通知给患者
            send_to_patient = request.POST.get("send_to_patient") == "on"
            
            upload.ai_result = final_result
            upload.doctor_comment = comment
            upload.status = UploadStatus.REVIEWED
            upload.reviewed_by = request.user
            upload.reviewed_at = current_time
            upload.report_code = report_code
            upload.is_reported = send_to_patient
            upload.save(
                update_fields=[
                    "patient",
                    "ai_result",
                    "doctor_comment",
                    "status",
                    "reviewed_by",
                    "reviewed_at",
                    "report_code",
                    "is_reported",
                ]
            )

            Notification.objects.filter(
                recipient=request.user,
                type=NotificationType.NEW_UPLOAD,
                upload=upload,
            ).update(is_read=True)

            if send_to_patient and upload.patient:
                Notification.objects.create(
                    recipient=upload.patient,
                    type=NotificationType.NEW_REPORT,
                    upload=upload,
                    message="你的最新检测报告已生成",
                )
                messages.success(request, "已生成报告并通知患者")
            else:
                messages.success(request, "已生成报告")
            return redirect("/doctor/")

    # 为模板 JS 预处理：将列表/字典转为 JSON 字符串，避免 Django 模板单引号导致 JSON.parse 失败
    ai_results_for_js = {}
    for key, value in ai_results.items():
        if isinstance(value, dict):
            ai_results_for_js[key] = {
                k: json.dumps(v) if isinstance(v, (list, dict, tuple)) else v
                for k, v in value.items()
            }
        else:
            ai_results_for_js[key] = value

    response = render(
        request,
        "core/doctor_review_upload.html",
        {
            "upload": upload,
            "ai_results": ai_results_for_js,
            "selected_models": selected_models,
            "analyzed": analyzed,
            "task_id": task_id,
            "is_admin": request.user.profile.role == UserRole.ADMIN
        },
    )
    # 强制禁用缓存，确保浏览器始终加载最新模板
    response['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response['Pragma'] = 'no-cache'
    response['Expires'] = '0'
    return response

@role_required({UserRole.DOCTOR})
@require_http_methods(["GET"])
def get_detection_progress(request):
    """
    获取检测进度
    """
    import logging
    import numpy as np
    logger = logging.getLogger(__name__)
    
    task_id = request.GET.get("task_id")
    if not task_id:
        logger.error("任务ID不能为空")
        return JsonResponse({"error": "任务ID不能为空"}, status=400)
    
    progress = detection_progress.get(task_id, 0)
    
    # 递归转换 NumPy 类型为 Python 原生类型
    def convert_numpy_types(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    # 转换进度数据中的 NumPy 类型
    progress = convert_numpy_types(progress)
    logger.info(f"获取任务 {task_id} 的进度: {progress}")
    
    # 如果任务已完成或出错，清理内存避免泄漏
    if isinstance(progress, dict) and progress.get("status") in ("completed", "error"):
        detection_progress.pop(task_id, None)
        logger.info(f"任务 {task_id} 已结束，清理进度缓存")
    
    return JsonResponse({"progress": progress})


@role_required({UserRole.DOCTOR})
def doctor_detect_page(request):
    """
    医生专用检测页面
    """
    return render(request, "core/doctor_detect.html")


@role_required({UserRole.DOCTOR})
@require_http_methods(["POST"])
def doctor_upload_fundus(request):
    """
    处理医生上传的眼底图片并进行检测
    """
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        if request.method == "POST":
            logger.info("接收到医生上传请求")
            file = request.FILES.get("fundus_img")
            patient_id = request.POST.get("patient_id")
            model_types = request.POST.getlist("models")
            send_to_patient = request.POST.get("send_to_patient") == "on"
            
            logger.info(f"上传文件: {file.name if file else '无'}")
            logger.info(f"患者ID: {patient_id}")
            logger.info(f"模型类型: {model_types}")
            logger.info(f"是否发送给患者: {send_to_patient}")
            
            if not file:
                return JsonResponse({"status": "error", "msg": "请选择要上传的眼底图片"})
            
            if not file.name.lower().endswith((".jpg", ".jpeg", ".png")):
                return JsonResponse({"status": "error", "msg": "仅支持 jpg/jpeg/png 格式图片"})
            
            if not model_types:
                return JsonResponse({"status": "error", "msg": "请至少选择一个模型"})
            
            # 处理患者选择
            patient = None
            if patient_id:
                try:
                    patient = User.objects.get(id=patient_id, profile__role=UserRole.USER)
                    # 检查是否已绑定
                    binding = DoctorBindingRequest.objects.filter(
                        doctor=request.user,
                        patient=patient,
                        status=BindingStatus.ACCEPTED
                    ).first()
                    
                    if not binding:
                        return JsonResponse({"status": "error", "msg": "您与该患者尚未绑定"})
                except User.DoesNotExist:
                    return JsonResponse({"status": "error", "msg": "患者不存在"})
            
            # 保存图片
            upload = FundusUpload.objects.create(
                patient=patient,
                image=file,
                status=UploadStatus.PENDING,
                assigned_doctor=request.user,
            )
            
            logger.info(f"上传记录已创建，ID: {upload.id}")
            
            # 运行AI推理
            import threading
            import uuid
            task_id = str(uuid.uuid4())
            
            # 启动后台线程运行推理
            thread = threading.Thread(
                target=_run_ai_inference_background,
                args=(upload.image.path, model_types, task_id, upload.id, send_to_patient)
            )
            thread.daemon = True
            thread.start()
            
            logger.info(f"后台推理线程已启动，任务ID: {task_id}")
            return JsonResponse({"status": "success", "task_id": task_id, "upload_id": upload.id, "send_to_patient": send_to_patient})
        
        return JsonResponse({"status": "error", "msg": "请求方法错误"})
    except Exception as e:
        logger.error(f"上传处理失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return JsonResponse({"status": "error", "msg": f"服务器内部错误: {str(e)}"})


@role_required({UserRole.DOCTOR})
@require_http_methods(["GET"])
def doctor_detect_patient_search(request):
    """
    搜索已绑定的患者
    """
    q = (request.GET.get("q") or "").strip()
    results = []
    
    if q:
        # 搜索已绑定的患者
        bindings = DoctorBindingRequest.objects.filter(
            doctor=request.user,
            status=BindingStatus.ACCEPTED,
            patient__username__icontains=q
        ).select_related("patient").order_by("patient__username")[:10]
        
        for binding in bindings:
            patient = binding.patient
            results.append({
                "id": patient.id,
                "username": patient.username,
                "phone": getattr(patient.profile, "phone", "")
            })
    
    return JsonResponse({"results": results})


@role_required({UserRole.DOCTOR})
@require_http_methods(["POST"])
def doctor_update_upload_status(request, upload_id: int):
    """
    更新上传状态（未处理 <-> 已处理）
    """
    upload = get_object_or_404(FundusUpload, id=upload_id, assigned_doctor=request.user)
    
    if upload.status == UploadStatus.PENDING:
        upload.status = UploadStatus.REVIEWED
        upload.reviewed_by = request.user
        upload.reviewed_at = timezone.now()
    elif upload.status == UploadStatus.REVIEWED:
        upload.status = UploadStatus.PENDING
        upload.reviewed_by = None
        upload.reviewed_at = None
    
    upload.save(update_fields=["status", "reviewed_by", "reviewed_at"])
    
    messages.success(request, "状态已更新")
    return redirect("/doctor/")


@role_required({UserRole.DOCTOR})
@require_http_methods(["POST"])
def doctor_delete_upload(request, upload_id: int):
    """
    医生删除报告（隐藏）
    """
    upload = get_object_or_404(FundusUpload, id=upload_id, assigned_doctor=request.user)
    upload.is_deleted = True
    upload.save(update_fields=["is_deleted"])
    
    messages.success(request, "报告已删除")
    return redirect("/doctor/")





@role_required({UserRole.ADMIN})
def admin_dashboard(request):
    total_users = User.objects.filter(is_active=True).count()
    users = UserProfile.objects.filter(role=UserRole.USER, user__is_active=True).count()
    doctors = UserProfile.objects.filter(role=UserRole.DOCTOR, user__is_active=True).count()
    admins = UserProfile.objects.filter(role=UserRole.ADMIN, user__is_active=True).count()
    total_uploads = FundusUpload.objects.count()
    pending_uploads = FundusUpload.objects.filter(status=UploadStatus.PENDING).count()
    reviewed_uploads = FundusUpload.objects.filter(status=UploadStatus.REVIEWED).count()
    return render(
        request,
        "core/admin_dashboard.html",
        {
            "total_users": total_users,
            "users": users,
            "doctors": doctors,
            "admins": admins,
            "total_uploads": total_uploads,
            "pending_uploads": pending_uploads,
            "reviewed_uploads": reviewed_uploads,
        },
    )


@role_required({UserRole.ADMIN})
def admin_user_list(request):
    q = (request.GET.get("q") or "").strip()
    role = request.GET.get("role")
    status = request.GET.get("status")
    page_number = request.GET.get("page", 1)
    
    # 处理参数，避免"None"字符串导致的问题
    if role == "None":
        role = None
    if status == "None":
        status = None
    
    qs = User.objects.all().select_related("profile").order_by("id")
    
    if q:
        qs = qs.filter(Q(username__icontains=q) | Q(profile__phone__icontains=q))
    
    if role:
        qs = qs.filter(profile__role=role)
    
    if status:
        if status == "active":
            qs = qs.filter(is_active=True)
        elif status == "inactive":
            qs = qs.filter(is_active=False)
    
    # 添加分页
    paginator = Paginator(qs, 30)  # 每页30条
    page_obj = paginator.get_page(page_number)
    
    return render(request, "core/admin_user_list.html", {
        "q": q, 
        "role": role, 
        "status": status, 
        "users": page_obj.object_list,
        "page_obj": page_obj,
        "paginator": paginator
    })


@role_required({UserRole.ADMIN})
@require_http_methods(["POST"])
def admin_toggle_user(request, user_id: int):
    user = get_object_or_404(User, id=user_id)
    if user == request.user:
        messages.error(request, "不能禁用自己")
        return redirect("/adminpanel/users/")
    if user.profile.role == UserRole.ADMIN:
        messages.error(request, "管理员账号不能被禁用")
        return redirect("/adminpanel/users/")
    user.is_active = not user.is_active
    user.save(update_fields=["is_active"])
    messages.success(request, "已更新用户状态")
    return redirect("/adminpanel/users/")


@role_required({UserRole.ADMIN})
def admin_uploads(request):
    """
    管理员查看所有上传记录
    """
    q = (request.GET.get("q") or "").strip()
    start_date = request.GET.get("start_date")
    end_date = request.GET.get("end_date")
    status = request.GET.get("status")
    page_number = request.GET.get("page", 1)
    
    # 处理日期参数，避免"None"字符串导致的验证错误
    if start_date == "None":
        start_date = None
    if end_date == "None":
        end_date = None
    
    uploads_query = FundusUpload.objects.all().select_related("patient", "assigned_doctor", "reviewed_by").order_by("-created_at")
    
    if q:
        uploads_query = uploads_query.filter(
            Q(patient__username__icontains=q) | 
            Q(assigned_doctor__username__icontains=q) |
            Q(reviewed_by__username__icontains=q)
        )
    
    if start_date:
        uploads_query = uploads_query.filter(created_at__gte=start_date)
    
    if end_date:
        uploads_query = uploads_query.filter(created_at__lte=end_date)
    
    if status:
        uploads_query = uploads_query.filter(status=status)
    
    # 添加分页
    paginator = Paginator(uploads_query, 20)  # 每页20条
    page_obj = paginator.get_page(page_number)
    uploads = page_obj.object_list
    
    return render(
        request,
        "core/admin_uploads.html",
        {
            "uploads": uploads, 
            "q": q, 
            "start_date": start_date, 
            "end_date": end_date, 
            "status": status,
            "page_obj": page_obj,
            "paginator": paginator
        },
    )


@role_required({UserRole.ADMIN})
@require_http_methods(["POST"])
def admin_delete_upload(request, upload_id: int):
    """
    管理员真实删除上传记录
    """
    # 验证管理员身份
    username = request.POST.get("username")
    password = request.POST.get("password")
    
    from django.contrib.auth import authenticate
    user = authenticate(username=username, password=password)
    
    if not user:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": False, "msg": "管理员身份验证失败"})
        messages.error(request, "管理员身份验证失败")
        return redirect("/adminpanel/uploads/")
    
    try:
        if user.profile.role != UserRole.ADMIN:
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return JsonResponse({"ok": False, "msg": "管理员身份验证失败"})
            messages.error(request, "管理员身份验证失败")
            return redirect("/adminpanel/uploads/")
    except AttributeError:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": False, "msg": "管理员身份验证失败"})
        messages.error(request, "管理员身份验证失败")
        return redirect("/adminpanel/uploads/")
    
    try:
        upload = FundusUpload.objects.get(id=upload_id)
    except FundusUpload.DoesNotExist:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": False, "msg": "上传记录不存在"})
        messages.error(request, "上传记录不存在")
        return redirect("/adminpanel/uploads/")
    
    # 直接删除，由于模型设置了级联删除，相关的通知也会被删除
    upload.delete()
    
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return JsonResponse({"ok": True, "msg": "上传记录已删除"})
    
    messages.success(request, "上传记录已删除")
    return redirect("/adminpanel/uploads/")


@role_required({UserRole.ADMIN})
@require_http_methods(["POST"])
def admin_batch_delete_uploads(request):
    """
    管理员批量删除上传记录
    """
    # 验证管理员身份
    username = request.POST.get("username")
    password = request.POST.get("password")
    
    from django.contrib.auth import authenticate
    user = authenticate(username=username, password=password)
    
    if not user:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": False, "msg": "管理员身份验证失败"})
        messages.error(request, "管理员身份验证失败")
        return redirect("/adminpanel/uploads/")
    
    try:
        if user.profile.role != UserRole.ADMIN:
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return JsonResponse({"ok": False, "msg": "管理员身份验证失败"})
            messages.error(request, "管理员身份验证失败")
            return redirect("/adminpanel/uploads/")
    except AttributeError:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": False, "msg": "管理员身份验证失败"})
        messages.error(request, "管理员身份验证失败")
        return redirect("/adminpanel/uploads/")
    
    upload_ids = request.POST.getlist("upload_ids")
    if upload_ids:
        FundusUpload.objects.filter(id__in=upload_ids).delete()
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": True, "msg": f"已删除 {len(upload_ids)} 条上传记录"})
        messages.success(request, f"已删除 {len(upload_ids)} 条上传记录")
    else:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": False, "msg": "请选择要删除的上传记录"})
        messages.error(request, "请选择要删除的上传记录")
    return redirect("/adminpanel/uploads/")


@role_required({UserRole.ADMIN})
@require_http_methods(["POST"])
def admin_delete_user(request, user_id: int):
    """
    管理员注销（删除）用户账号，需要管理员密码确认
    """
    # 验证管理员身份
    username = request.POST.get("username")
    password = request.POST.get("password")
    
    from django.contrib.auth import authenticate
    admin_user = authenticate(username=username, password=password)
    
    if not admin_user:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": False, "msg": "管理员身份验证失败"})
        messages.error(request, "管理员身份验证失败")
        return redirect("/adminpanel/users/")
    
    try:
        if admin_user.profile.role != UserRole.ADMIN:
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return JsonResponse({"ok": False, "msg": "管理员身份验证失败"})
            messages.error(request, "管理员身份验证失败")
            return redirect("/adminpanel/users/")
    except AttributeError:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": False, "msg": "管理员身份验证失败"})
        messages.error(request, "管理员身份验证失败")
        return redirect("/adminpanel/users/")
    
    user = get_object_or_404(User, id=user_id)
    
    # 不能删除自己
    if user == request.user:
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return JsonResponse({"ok": False, "msg": "不能注销自己的账号"})
        messages.error(request, "不能注销自己的账号")
        return redirect("/adminpanel/users/")
    
    # 不能删除其他管理员
    try:
        if user.profile.role == UserRole.ADMIN:
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return JsonResponse({"ok": False, "msg": "管理员账号不能被注销"})
            messages.error(request, "管理员账号不能被注销")
            return redirect("/adminpanel/users/")
    except AttributeError:
        pass
    
    # 删除用户（级联删除相关数据）
    user.delete()
    
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return JsonResponse({"ok": True, "msg": "账号已注销"})
    
    messages.success(request, f"用户 {user.username} 的账号已注销")
    return redirect("/adminpanel/users/")


@require_http_methods(["GET"])
def notifications(request):
    if not request.user.is_authenticated:
        return redirect("/")
    items = Notification.objects.filter(recipient=request.user).select_related("upload", "binding")[:50]
    return render(request, "core/notifications.html", {"items": items})


@require_http_methods(["POST"])
def notifications_mark_read(request):
    if not request.user.is_authenticated:
        return JsonResponse({"ok": False, "msg": "未登录"}, status=401)
    Notification.objects.filter(recipient=request.user, is_read=False).update(is_read=True)
    if _wants_json(request):
        return JsonResponse({"ok": True})
    return redirect("/notifications/")


@require_http_methods(["POST"])
def notification_mark_read(request, notification_id):
    if not request.user.is_authenticated:
        return JsonResponse({"ok": False, "msg": "未登录"}, status=401)
    try:
        notification = Notification.objects.get(id=notification_id, recipient=request.user)
        notification.is_read = True
        notification.save(update_fields=["is_read"])
        if _wants_json(request):
            return JsonResponse({"ok": True})
        return redirect("/notifications/")
    except Notification.DoesNotExist:
        if _wants_json(request):
            return JsonResponse({"ok": False, "msg": "通知不存在"}, status=404)
        return redirect("/notifications/")
