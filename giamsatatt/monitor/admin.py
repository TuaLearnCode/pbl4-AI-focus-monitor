from django.contrib import admin
from .models.models import Student, Account, Seasion, FocusRecord

@admin.register(Student)
class StudentAdmin(admin.ModelAdmin):
    list_display = ('student_id','name','class_name','gender','birthday')
    search_fields = ('name','class_name')

@admin.register(Seasion)
class SeasionAdmin(admin.ModelAdmin):
    list_display = ('seasion_id','class_name','start_time','end_time')
    list_filter = ('class_name',)

@admin.register(FocusRecord)
class FocusRecordAdmin(admin.ModelAdmin):
    list_display = ('record_id','seasion','student','appear','focus_point','rate','ts_created')
    list_filter = ('rate','appear','seasion__class_name')
    search_fields = ('student__name',)

admin.site.register(Account)

