from django.urls import path
from . import views 

app_name = 'monitor'
urlpatterns = [
    path('', views.home, name='home'),
    path('students/', views.StudentListView.as_view(), name='student_list'),
    path('seasions/', views.SeasionListView.as_view(), name='seasion_list'),
    path('focus-record/new/', views.focus_record_create, name='focus_record_create'),
    path("camera/", views.camera_page, name="camera"),
    path("camera/stream/", views.camera_stream, name="camera_stream"),
    path("camera/status/", views.camera_status, name="camera_status"),
    path("camera/upload_db/", views.upload_faces_db, name="upload_faces_db"),
    path("camera/register_face/", views.register_face, name="register_face"),
    path("api/students/", views.get_students, name="get_students"),
]
