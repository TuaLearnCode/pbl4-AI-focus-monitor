from django import forms
from ..models.models import FocusRecord

class FocusRecordForm(forms.ModelForm):
    class Meta:
        model = FocusRecord
        fields = ['seasion','student','appear','focus_point','rate','note']
