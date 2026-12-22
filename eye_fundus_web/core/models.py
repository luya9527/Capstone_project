from __future__ import annotations

from django.contrib.auth.models import User
from django.db import models


class BindingStatus(models.TextChoices):
    PENDING = "pending", "待处理"
    ACCEPTED = "accepted", "已同意"
    REJECTED = "rejected", "已拒绝"


class UploadStatus(models.TextChoices):
    PENDING = "pending", "待医生处理"
    REVIEWED = "reviewed", "已出报告"


class NotificationType(models.TextChoices):
    BINDING_REQUEST = "binding_request", "绑定申请"
    BINDING_ACCEPTED = "binding_accepted", "绑定已同意"
    UNBINDING_REQUEST = "unbinding_request", "解绑申请"
    UNBINDING_ACCEPTED = "unbinding_accepted", "解绑已同意"
    UNBINDING_REJECTED = "unbinding_rejected", "解绑已拒绝"
    NEW_UPLOAD = "new_upload", "新上传待处理"
    NEW_REPORT = "new_report", "新报告"


class PatientArchive(models.Model):
    """
    用户档案：满足“首次上传即自动创建档案”的需求。
    """

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name="patient_archive")
    primary_doctor = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="primary_patients",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f"档案:{self.user.username}"


class DoctorBindingRequest(models.Model):
    doctor = models.ForeignKey(User, on_delete=models.CASCADE, related_name="binding_requests_sent")
    patient = models.ForeignKey(User, on_delete=models.CASCADE, related_name="binding_requests_received")
    status = models.CharField(max_length=16, choices=BindingStatus.choices, default=BindingStatus.PENDING)
    created_at = models.DateTimeField(auto_now_add=True)
    responded_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=["doctor", "patient", "status"]),
            models.Index(fields=["patient", "status"]),
        ]

    def __str__(self) -> str:
        return f"{self.doctor.username}->{self.patient.username}({self.get_status_display()})"


class FundusUpload(models.Model):
    patient = models.ForeignKey(User, on_delete=models.CASCADE, related_name="fundus_uploads", null=True, blank=True)
    image = models.ImageField(upload_to="fundus_uploads/%Y/%m/%d/")
    created_at = models.DateTimeField(auto_now_add=True)

    status = models.CharField(max_length=16, choices=UploadStatus.choices, default=UploadStatus.PENDING)
    is_deleted = models.BooleanField(default=False, help_text="患者是否删除了该报告")

    assigned_doctor = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="assigned_uploads",
    )

    ai_result = models.JSONField(default=dict, blank=True)  # label/prob 等
    doctor_comment = models.TextField(blank=True, default="")
    reviewed_by = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="reviewed_uploads",
    )
    reviewed_at = models.DateTimeField(null=True, blank=True)
    report_code = models.CharField("报告编码", max_length=30, blank=True, default="")
    is_reported = models.BooleanField(default=False, help_text="报告是否已发送给患者")

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["status", "created_at"]),
            models.Index(fields=["assigned_doctor", "status"]),
            models.Index(fields=["patient", "is_deleted", "created_at"]),
            models.Index(fields=["is_deleted", "created_at"]),
        ]

    def __str__(self) -> str:
        if self.patient:
            return f"上传#{self.id}({self.patient.username})"
        else:
            return f"上传#{self.id}(无患者)"


class Notification(models.Model):
    recipient = models.ForeignKey(User, on_delete=models.CASCADE, related_name="notifications")
    type = models.CharField(max_length=32, choices=NotificationType.choices)
    is_read = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    upload = models.ForeignKey(FundusUpload, on_delete=models.CASCADE, null=True, blank=True)
    binding = models.ForeignKey(DoctorBindingRequest, on_delete=models.CASCADE, null=True, blank=True)

    message = models.CharField(max_length=255, blank=True, default="")

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["recipient", "is_read", "type"]),
            models.Index(fields=["recipient", "is_read"]),
        ]

    def __str__(self) -> str:
        return f"通知:{self.recipient.username}:{self.type}"
