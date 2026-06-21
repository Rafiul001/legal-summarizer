from functools import wraps
from django.shortcuts import redirect


def role_required(role):
    def decorator(view_func):
        @wraps(view_func)
        def _wrapped(request, *args, **kwargs):
            if not request.user.is_authenticated:
                return redirect('login')
            try:
                user_role = request.user.profile.role
            except Exception:
                return redirect('login')
            if user_role != role:
                return redirect('login')
            return view_func(request, *args, **kwargs)
        return _wrapped
    return decorator


user_required = role_required('user')
admin_required = role_required('admin')
