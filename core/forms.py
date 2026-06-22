from django import forms
from django.contrib.auth.models import User
from django.contrib.auth.forms import AuthenticationForm


class RegisterForm(forms.Form):
    username = forms.CharField(max_length=150)
    email = forms.EmailField()
    password = forms.CharField(widget=forms.PasswordInput)
    confirm_password = forms.CharField(widget=forms.PasswordInput)

    def clean_username(self):
        username = self.cleaned_data['username']
        if User.objects.filter(username=username).exists():
            raise forms.ValidationError('Username already taken.')
        return username

    def clean(self):
        cleaned = super().clean()
        if cleaned.get('password') != cleaned.get('confirm_password'):
            raise forms.ValidationError('Passwords do not match.')
        return cleaned


class TextSubmitForm(forms.Form):
    MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB

    # Accepted uploads: PDFs and common image formats Gemini can OCR. Maps the
    # file extension to the MIME type sent to Gemini.
    ALLOWED_TYPES = {
        '.pdf': 'application/pdf',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.webp': 'image/webp',
        '.heic': 'image/heic',
        '.heif': 'image/heif',
    }

    original_text = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={'rows': 6, 'placeholder': 'Paste your text here…'}),
        label='Text to summarize',
    )
    upload_file = forms.FileField(
        required=False,
        label='Or upload a PDF or photo',
    )

    def clean_upload_file(self):
        upload = self.cleaned_data.get('upload_file')
        if not upload:
            return upload
        name = (upload.name or '').lower()
        ext = next((e for e in self.ALLOWED_TYPES if name.endswith(e)), None)
        content_type = getattr(upload, 'content_type', '') or ''
        if ext is None and content_type not in self.ALLOWED_TYPES.values():
            raise forms.ValidationError('Please upload a PDF or an image (PNG, JPG, WEBP, HEIC).')
        if upload.size > self.MAX_FILE_BYTES:
            raise forms.ValidationError('File is too large (max 15 MB).')
        return upload

    def file_mime_type(self):
        """Resolve the MIME type to send to Gemini for the cleaned upload."""
        upload = self.cleaned_data.get('upload_file')
        if not upload:
            return None
        name = (upload.name or '').lower()
        ext = next((e for e in self.ALLOWED_TYPES if name.endswith(e)), None)
        if ext:
            return self.ALLOWED_TYPES[ext]
        content_type = getattr(upload, 'content_type', '') or ''
        return content_type if content_type in self.ALLOWED_TYPES.values() else 'application/pdf'

    def clean(self):
        cleaned = super().clean()
        has_text = bool((cleaned.get('original_text') or '').strip())
        has_file = bool(cleaned.get('upload_file'))
        if not has_text and not has_file:
            raise forms.ValidationError('Paste some text or upload a PDF/photo to analyze.')
        return cleaned
