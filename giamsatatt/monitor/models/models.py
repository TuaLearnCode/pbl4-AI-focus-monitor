from django.db import models

class Student(models.Model):
    GENDER_CHOICES = [('Nam','Nam'), ('Nữ','Nữ'), ('Khác','Khác')]
    student_id   = models.AutoField(primary_key=True)
    name         = models.CharField(max_length=100)
    class_name   = models.CharField(max_length=100)
    gender       = models.CharField(max_length=10, choices=GENDER_CHOICES)
    birthday     = models.DateField()
    avartar_url  = models.CharField(max_length=255, null=True, blank=True)
    created_at   = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'student'
        indexes = [models.Index(fields=['class_name'])]
    def __str__(self): return f'{self.name} ({self.class_name})'

class FaceEmbedding(models.Model):
    """Liên kết 1:1 giữa Student và khuôn mặt đã đăng ký (embedding)."""
    face_id = models.AutoField(primary_key=True)
    student = models.OneToOneField(Student, on_delete=models.CASCADE, related_name='face_embedding')
    embedding_name = models.CharField(max_length=255)  # tên trong faces_db.npz, ví dụ: "student_1"
    face_image = models.ImageField(upload_to='faces/%Y/%m/%d/', null=True, blank=True)
    registered_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'face_embedding'
    
    def __str__(self):
        return f"{self.student.name} - {self.embedding_name}"

class Account(models.Model):
    id        = models.AutoField(primary_key=True)
    username  = models.CharField(max_length=100, unique=True)
    password  = models.CharField(max_length=255)  # nhớ lưu hash
    created_at= models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'account'
    def __str__(self): return self.username

class Seasion(models.Model):
    seasion_id = models.AutoField(primary_key=True)
    class_name = models.CharField(max_length=100)
    start_time = models.DateTimeField()
    end_time   = models.DateTimeField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'seasion'
        indexes = [models.Index(fields=['class_name'])]
    def __str__(self): return f'{self.class_name} | {self.start_time:%Y-%m-%d %H:%M}'

class FocusRecord(models.Model):
    RATE_CHOICES = [('Cao độ','Cao độ'), ('Tốt','Tốt'),
                    ('Trung bình','Trung bình'), ('Thấp','Thấp')]
    record_id   = models.BigAutoField(primary_key=True)
    seasion     = models.ForeignKey(Seasion, on_delete=models.CASCADE, db_column='seasion_id')
    student     = models.ForeignKey(Student, on_delete=models.CASCADE, db_column='student_id')
    appear      = models.BooleanField(default=True)
    focus_point = models.IntegerField(default=0)
    rate        = models.CharField(max_length=20, choices=RATE_CHOICES)
    note        = models.TextField(blank=True, null=True)
    ts_created  = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'focus_record'
        indexes = [
            models.Index(fields=['seasion','student']),
            models.Index(fields=['rate']),
        ]
