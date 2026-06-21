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
    MAX_PDF_BYTES = 15 * 1024 * 1024  # 15 MB

    original_text = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={'rows': 6, 'placeholder': 'Paste your text here…'}),
        label='Text to summarize',
    )
    pdf_file = forms.FileField(
        required=False,
        label='Or upload a scanned PDF',
    )

    def clean_pdf_file(self):
        pdf = self.cleaned_data.get('pdf_file')
        if not pdf:
            return pdf
        name = (pdf.name or '').lower()
        content_type = getattr(pdf, 'content_type', '') or ''
        if not name.endswith('.pdf') and content_type != 'application/pdf':
            raise forms.ValidationError('Please upload a PDF file.')
        if pdf.size > self.MAX_PDF_BYTES:
            raise forms.ValidationError('PDF is too large (max 15 MB).')
        return pdf

    def clean(self):
        cleaned = super().clean()
        has_text = bool((cleaned.get('original_text') or '').strip())
        has_pdf = bool(cleaned.get('pdf_file'))
        if not has_text and not has_pdf:
            raise forms.ValidationError('Paste some text or upload a PDF to analyze.')
        return cleaned
