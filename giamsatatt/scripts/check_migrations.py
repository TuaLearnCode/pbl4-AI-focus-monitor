from pathlib import Path
import os, sys

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'giamsatatt.settings')
import django

django.setup()
from django.db import connection

app_name = 'monitor'
with connection.cursor() as cursor:
    cursor.execute("SELECT app, name, applied FROM django_migrations WHERE app=%s", [app_name])
    rows = cursor.fetchall()

if not rows:
    print(f"No applied migrations found for app '{app_name}'")
else:
    print(f"Applied migrations for app '{app_name}':")
    for app, name, applied in rows:
        print(f" - {name} (applied: {applied})")
