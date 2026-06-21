from django.urls import path
from . import views

urlpatterns = [
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('register/', views.register_view, name='register'),
    path('dashboard/', views.dashboard_view, name='dashboard'),
    path('dashboard/delete/<int:entry_id>/', views.delete_entry_view, name='delete_entry'),
    path('submission/<int:entry_id>/', views.submission_detail_view, name='submission_detail'),
    path('admin-panel/', views.admin_panel_view, name='admin_panel'),
    path('admin-panel/user/<int:user_id>/', views.user_detail_view, name='user_detail'),
    path('admin-panel/user/<int:user_id>/edit/', views.admin_edit_user_view, name='admin_edit_user'),
    path('admin-panel/user/<int:user_id>/delete/', views.admin_delete_user_view, name='admin_delete_user'),
    path('admin-panel/entry/<int:entry_id>/delete/', views.admin_delete_entry_view, name='admin_delete_entry'),
]
