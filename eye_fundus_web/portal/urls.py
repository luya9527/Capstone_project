from django.urls import path

from . import views


urlpatterns = [
    path("", views.home, name="home"),
    path("knowledge/", views.knowledge_index, name="knowledge_index"),
    path("knowledge/<slug:slug>/", views.knowledge_detail, name="knowledge_detail"),
    path("report-interpretation/", views.report_interpretation, name="report_interpretation"),
    path("ai-principle/", views.ai_principle, name="ai_principle"),
    path("support/", views.support_index, name="support_index"),
    path("support/guide/", views.support_guide, name="support_guide"),
    path("support/faq/", views.support_faq, name="support_faq"),
    path("support/help/", views.support_help, name="support_help"),
    path("about/", views.about_index, name="about_index"),
    path("about/intro/", views.about_intro, name="about_intro"),
    path("about/team/", views.about_team, name="about_team"),
    path("about/contact/", views.about_contact, name="about_contact"),
    path("privacy/", views.privacy_policy, name="privacy_policy"),
    path("terms/", views.terms_of_service, name="terms_of_service"),
]

