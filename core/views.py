from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib import messages

from .forms import RegisterForm, TextSubmitForm
from .models import TextEntry
from .decorators import user_required, admin_required


def _parse_summary(raw: str) -> dict:
    """Parse the stored summary string back into {summary, translation, simplified}."""
    result = {"summary": None, "translation": None, "simplified": None}
    if not raw:
        return result
    mapping = {
        "[Summary]": "summary",
        "[Bengali Translation]": "translation",
        "[Simplified Bengali]": "simplified",
    }
    current_key = None
    current_lines = []
    for line in raw.splitlines():
        if line.strip() in mapping:
            if current_key:
                result[current_key] = "\n".join(current_lines).strip()
            current_key = mapping[line.strip()]
            current_lines = []
        else:
            current_lines.append(line)
    if current_key:
        result[current_key] = "\n".join(current_lines).strip()
    # Fallback: entries saved before the new format have no labels
    if not result["translation"] and not result["summary"]:
        result["translation"] = raw.strip()
    return result


def login_view(request):
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            role = getattr(getattr(user, 'profile', None), 'role', 'user')
            if role == 'admin':
                return redirect('admin_panel')
            return redirect('dashboard')
        messages.error(request, 'Invalid username or password.')
    return render(request, 'login.html')


def register_view(request):
    form = RegisterForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        user = User.objects.create_user(
            username=form.cleaned_data['username'],
            email=form.cleaned_data['email'],
            password=form.cleaned_data['password'],
        )
        # Profile auto-created via post_save signal with role='user'
        login(request, user)
        return redirect('dashboard')
    return render(request, 'register.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('login')


@user_required
def dashboard_view(request):
    form = TextSubmitForm(request.POST or None, request.FILES or None)

    if request.method == 'POST' and form.is_valid():
        original_text = (form.cleaned_data.get('original_text') or '').strip()
        upload_file = form.cleaned_data.get('upload_file')

        ok = True

        # Summarize -> translate -> simplify (Gemini API by default).
        # An uploaded file (PDF or photo) is passed straight to Gemini, which reads
        # it (incl. scanned pages) and returns the transcribed source text alongside
        # the results.
        from .summarizer import summarize, PipelineError
        try:
            if upload_file:
                result = summarize(
                    file_bytes=upload_file.read(),
                    mime_type=form.file_mime_type(),
                )
                original_text = result.get('source_text') or original_text
            else:
                result = summarize(original_text)
            # result = {"source_text": <str>, "summary": <EN|None>,
            #           "translation": <BN>, "simplified": <BN|None>}
        except PipelineError as exc:
            form.add_error('upload_file' if upload_file else None, str(exc))
            ok = False

        if ok:
            parts = []
            if result.get("summary"):
                parts.append("[Summary]\n" + result["summary"])
            parts.append("[Bengali Translation]\n" + result["translation"])
            if result.get("simplified"):
                parts.append("[Simplified Bengali]\n" + result["simplified"])
            summary_text = "\n\n".join(parts)

            TextEntry.objects.create(
                user=request.user,
                original_text=original_text,
                summary=summary_text,
            )
            return redirect('dashboard')

    entries = TextEntry.objects.filter(user=request.user).order_by('-created_at')
    structured_entries = [
        {'entry': e, 'result': _parse_summary(e.summary)}
        for e in entries
    ]
    return render(request, 'dashboard.html', {
        'form': form,
        'structured_entries': structured_entries,
    })


@user_required
def delete_entry_view(request, entry_id):
    entry = get_object_or_404(TextEntry, pk=entry_id, user=request.user)
    if request.method == 'POST':
        entry.delete()
    return redirect('dashboard')


def submission_detail_view(request, entry_id):
    if not request.user.is_authenticated:
        return redirect('login')
    role = getattr(getattr(request.user, 'profile', None), 'role', 'user')
    if role == 'admin':
        entry = get_object_or_404(TextEntry, pk=entry_id)
        back_url = f'/admin-panel/user/{entry.user_id}/'
    else:
        entry = get_object_or_404(TextEntry, pk=entry_id, user=request.user)
        back_url = '/dashboard/'
    result = _parse_summary(entry.summary)
    return render(request, 'submission_detail.html', {
        'entry': entry,
        'result': result,
        'back_url': back_url,
    })


@admin_required
def admin_panel_view(request):
    users = User.objects.prefetch_related('entries').exclude(
        profile__role='admin'
    ).order_by('username')
    user_data = [{'user': u, 'count': u.entries.count()} for u in users]
    return render(request, 'admin_panel.html', {'user_data': user_data})


@admin_required
def admin_edit_user_view(request, user_id):
    target_user = get_object_or_404(User, pk=user_id)
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        email = request.POST.get('email', '').strip()
        if username and username != target_user.username:
            if User.objects.filter(username=username).exclude(pk=user_id).exists():
                messages.error(request, f'Username "{username}" is already taken.')
                return redirect('admin_panel')
            target_user.username = username
        target_user.email = email
        target_user.save()
        messages.success(request, 'User updated successfully.')
    return redirect('admin_panel')


@admin_required
def admin_delete_user_view(request, user_id):
    target_user = get_object_or_404(User, pk=user_id)
    if request.method == 'POST':
        target_user.delete()
        messages.success(request, 'User deleted.')
    return redirect('admin_panel')


@admin_required
def user_detail_view(request, user_id):
    target_user = get_object_or_404(User, pk=user_id)
    entries = TextEntry.objects.filter(user=target_user).order_by('-created_at')
    structured_entries = [
        {'entry': e, 'result': _parse_summary(e.summary)}
        for e in entries
    ]
    return render(request, 'user_detail.html', {
        'target_user': target_user,
        'structured_entries': structured_entries,
    })


@admin_required
def admin_delete_entry_view(request, entry_id):
    entry = get_object_or_404(TextEntry, pk=entry_id)
    user_id = entry.user_id
    if request.method == 'POST':
        entry.delete()
        messages.success(request, 'Submission deleted.')
    return redirect('user_detail', user_id=user_id)
