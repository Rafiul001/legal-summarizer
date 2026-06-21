# Legal Summarizer

A Django web app that summarizes English legal text and translates it into Bengali.
Users can paste text or upload a (scanned) PDF; the pipeline runs through the
**Gemini API**.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Rafiul001/legal-summarizer.git
cd legal-summarizer
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows (PowerShell / CMD)
```

### 3. Install dependencies

```bash
pip install Django==6.0.5 httpx==0.28.1
```

### 4. Create the `.env` file

Create a `.env` file in the project root with your Gemini API key
(get one from [Google AI Studio](https://aistudio.google.com/app/apikey)):

```bash
# .env
GEMINI_API_KEY=your-gemini-api-key-here
```

### 5. Apply database migrations

```bash
python manage.py migrate
```

### 6. Create an admin account

```bash
python manage.py shell
```

```python
from django.contrib.auth.models import User
from core.models import Profile

user = User.objects.create_user(username='admin', password='yourpassword')
profile = Profile.objects.get(user=user)
profile.role = 'admin'
profile.save()
exit()
```

### 7. Start the development server

```bash
python manage.py runserver
```

Open **[http://127.0.0.1:8000/login/](http://127.0.0.1:8000/login/)** and log in.

## Running after the first setup

```bash
source venv/bin/activate
python manage.py runserver
```
