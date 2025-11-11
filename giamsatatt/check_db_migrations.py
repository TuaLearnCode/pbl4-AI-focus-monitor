#!/usr/bin/env python
import os
import sys
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'giamsatatt.settings')
django.setup()

from django.db import connection

print("Checking django_migrations table for 'monitor' app...")
with connection.cursor() as cursor:
    cursor.execute("SELECT app, name, applied FROM django_migrations WHERE app=%s ORDER BY name", ['monitor'])
    rows = cursor.fetchall()
    
    if not rows:
        print("❌ No migrations found for app 'monitor' in django_migrations table!")
        print("\nThis means migrations were NOT applied to the database.")
    else:
        print(f"✓ Found {len(rows)} migration(s) for app 'monitor':")
        for app, name, applied in rows:
            print(f"  - {name} (applied at: {applied})")

print("\nChecking all migrations:")
with connection.cursor() as cursor:
    cursor.execute("SELECT app, COUNT(*) as count FROM django_migrations GROUP BY app ORDER BY app")
    for app, count in cursor.fetchall():
        print(f"  {app}: {count} migration(s)")
