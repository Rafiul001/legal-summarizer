from django.core.management.base import BaseCommand, CommandError
from django.contrib.auth.models import User
from core.models import Profile


class Command(BaseCommand):
    help = 'Create a web-app admin user (role=admin, is_staff=False)'

    def add_arguments(self, parser):
        parser.add_argument('--username', required=True, help='Admin username')
        parser.add_argument('--email', required=True, help='Admin email')
        parser.add_argument('--password', required=True, help='Admin password')

    def handle(self, *args, **options):
        username = options['username']
        email = options['email']
        password = options['password']

        if User.objects.filter(username=username).exists():
            raise CommandError(f"User '{username}' already exists.")

        user = User.objects.create_user(
            username=username,
            email=email,
            password=password,
            is_staff=False,
        )

        # Signal creates Profile with role='user'; update it to 'admin'
        profile = user.profile
        profile.role = 'admin'
        profile.save()

        self.stdout.write(self.style.SUCCESS(f"Admin user '{username}' created successfully."))
