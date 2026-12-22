from django.urls import path

from . import views


urlpatterns = [
    # 检测与报告（普通用户）
    path("detect/", views.detect_page, name="detect_page"),
    path("detect/upload/", views.upload_fundus, name="upload_fundus"),
    path("me/reports/", views.my_reports, name="my_reports"),
    path("me/reports/<int:upload_id>/", views.report_detail, name="report_detail"),
    path("me/reports/<int:upload_id>/delete/", views.delete_report, name="delete_report"),
    path("me/bindings/", views.binding_inbox, name="binding_inbox"),
    path("me/unbinding/<int:binding_id>/", views.patient_handle_unbinding, name="patient_handle_unbinding"),
    path("me/profile/", views.profile_edit, name="profile_edit"),
    path("me/password/", views.password_change, name="password_change"),

    # 医生端
    path("doctor/", views.doctor_dashboard, name="doctor_dashboard"),
    path("doctor/search/", views.doctor_search_patients, name="doctor_search_patients"),
    path("doctor/send-binding/<int:patient_id>/", views.doctor_send_binding_request, name="doctor_send_binding_request"),
    path("doctor/unbind-patient/<int:patient_id>/", views.doctor_unbind_patient, name="doctor_unbind_patient"),
    path("doctor/review/<int:upload_id>/", views.doctor_review_upload, name="doctor_review_upload"),
    path("doctor/progress/", views.get_detection_progress, name="get_detection_progress"),
    path("doctor/detect/", views.doctor_detect_page, name="doctor_detect_page"),
    path("doctor/detect/upload/", views.doctor_upload_fundus, name="doctor_upload_fundus"),
    path("doctor/detect/patient-search/", views.doctor_detect_patient_search, name="doctor_detect_patient_search"),
    path("doctor/upload/<int:upload_id>/update-status/", views.doctor_update_upload_status, name="doctor_update_upload_status"),
    path("doctor/upload/<int:upload_id>/delete/", views.doctor_delete_upload, name="doctor_delete_upload"),

    # 管理员端
    path("adminpanel/", views.admin_dashboard, name="admin_dashboard"),
    path("adminpanel/users/", views.admin_user_list, name="admin_user_list"),
    path("adminpanel/toggle-user/<int:user_id>/", views.admin_toggle_user, name="admin_toggle_user"),
    path("adminpanel/delete-user/<int:user_id>/", views.admin_delete_user, name="admin_delete_user"),
    path("adminpanel/uploads/", views.admin_uploads, name="admin_uploads"),
    path("adminpanel/uploads/<int:upload_id>/delete/", views.admin_delete_upload, name="admin_delete_upload"),
    path("adminpanel/uploads/batch-delete/", views.admin_batch_delete_uploads, name="admin_batch_delete_uploads"),

    # 通知
    path("notifications/", views.notifications, name="notifications"),
    path("notifications/mark-read/", views.notifications_mark_read, name="notifications_mark_read"),
    path("notifications/<int:notification_id>/mark-read/", views.notification_mark_read, name="notification_mark_read"),
]

