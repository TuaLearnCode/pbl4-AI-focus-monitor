import os
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'giamsatatt.settings')
django.setup()

from django.contrib.auth.models import User

# Set password for admin user
user = User.objects.get(username='admin')
user.set_password('admin123')
user.save()
print("✓ Superuser 'admin' password set to 'admin123'")
print("✓ Access Django admin at: http://127.0.0.1:8000/admin/")
print("✓ Username: admin")
print("✓ Password: admin123")
