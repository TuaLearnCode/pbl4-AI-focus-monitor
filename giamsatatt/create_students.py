#!/usr/bin/env python
"""
Script tạo dữ liệu sinh viên mẫu vào database.
Chạy: python create_students.py
"""
import os
import django
from datetime import datetime, timedelta

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'giamsatatt.settings')
django.setup()

from monitor.models.models import Student

# Dữ liệu sinh viên mẫu
students_data = [
    {
        'name': 'Nguyễn Văn A',
        'class_name': 'Lớp 10A1',
        'gender': 'Nam',
        'birthday': datetime(2009, 3, 15).date(),
    },
    {
        'name': 'Trần Thị B',
        'class_name': 'Lớp 10A1',
        'gender': 'Nữ',
        'birthday': datetime(2009, 5, 22).date(),
    },
    {
        'name': 'Phạm Văn C',
        'class_name': 'Lớp 10A1',
        'gender': 'Nam',
        'birthday': datetime(2009, 7, 10).date(),
    },
    {
        'name': 'Hoàng Thị D',
        'class_name': 'Lớp 10A1',
        'gender': 'Nữ',
        'birthday': datetime(2009, 9, 8).date(),
    },
    {
        'name': 'Võ Văn E',
        'class_name': 'Lớp 10A2',
        'gender': 'Nam',
        'birthday': datetime(2009, 1, 25).date(),
    },
    {
        'name': 'Lê Thị F',
        'class_name': 'Lớp 10A2',
        'gender': 'Nữ',
        'birthday': datetime(2009, 4, 12).date(),
    },
    {
        'name': 'Đỗ Văn G',
        'class_name': 'Lớp 10A2',
        'gender': 'Nam',
        'birthday': datetime(2009, 6, 3).date(),
    },
    {
        'name': 'Bùi Thị H',
        'class_name': 'Lớp 10A2',
        'gender': 'Nữ',
        'birthday': datetime(2009, 8, 19).date(),
    },
    {
        'name': 'Dương Văn I',
        'class_name': 'Lớp 10A3',
        'gender': 'Nam',
        'birthday': datetime(2009, 2, 14).date(),
    },
    {
        'name': 'Vũ Thị J',
        'class_name': 'Lớp 10A3',
        'gender': 'Nữ',
        'birthday': datetime(2009, 10, 5).date(),
    },
]

def create_students():
    """Tạo dữ liệu sinh viên."""
    print("Đang tạo dữ liệu sinh viên...")
    
    created_count = 0
    for data in students_data:
        try:
            student, created = Student.objects.get_or_create(
                name=data['name'],
                class_name=data['class_name'],
                defaults={
                    'gender': data['gender'],
                    'birthday': data['birthday'],
                }
            )
            if created:
                print(f"✓ Tạo: {student.name} (ID: {student.student_id})")
                created_count += 1
            else:
                print(f"⊘ Đã tồn tại: {student.name}")
        except Exception as e:
            print(f"✗ Lỗi khi tạo {data['name']}: {e}")
    
    print(f"\nHoàn thành! Tạo mới {created_count} sinh viên.")
    print("\nDanh sách sinh viên hiện có:")
    for student in Student.objects.all().order_by('class_name', 'name'):
        print(f"  ID: {student.student_id:3d} | {student.name:20s} | {student.class_name}")

if __name__ == '__main__':
    create_students()
