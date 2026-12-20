import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

from django.core.exceptions import ImproperlyConfigured


def env_list(name):
    return [v.strip() for v in os.environ.get(name, '').split(',') if v.strip()]


# Local development: start.bat / start.sh set DEBUG=True. Production (Render,
# Railway) leaves DEBUG unset, so it is False, and must set SECRET_KEY and
# ALLOWED_HOSTS. docs/running-and-deployment.md lists every variable.
DEBUG = os.environ.get('DEBUG', 'False') == 'True'

# No default key is committed. With DEBUG on and no key, a random one is made
# per process: the API keeps no sessions or signed cookies, so nothing breaks.
SECRET_KEY = os.environ.get('SECRET_KEY', '')
if not SECRET_KEY:
    if not DEBUG:
        raise ImproperlyConfigured('SECRET_KEY must be set when DEBUG is False.')
    from django.core.management.utils import get_random_secret_key
    SECRET_KEY = get_random_secret_key()

# Comma-separated host names this API answers to, e.g. the Render domain.
# With DEBUG on and none set, Django allows localhost, 127.0.0.1 and [::1].
#
# A host written with its scheme ("https://x.onrender.com") never matches,
# because Django compares against the Host header, which carries none. That
# mistake shows only as a bare "Bad Request (400)" on every URL, so the scheme,
# any path and a trailing slash are stripped here rather than left to bite.
def _hostname(value):
    value = value.split('//')[-1]          # drop a scheme if one was pasted
    return value.split('/')[0].strip()     # and any path or trailing slash


ALLOWED_HOSTS = [h for h in (_hostname(v) for v in env_list('ALLOWED_HOSTS')) if h]

# Render names the service's own host in the environment, so a deployment
# there needs no ALLOWED_HOSTS at all and cannot be broken by a typo in one.
# https://render.com/docs/environment-variables
_render_host = _hostname(os.environ.get('RENDER_EXTERNAL_HOSTNAME', ''))
if _render_host and _render_host not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append(_render_host)

if not ALLOWED_HOSTS and not DEBUG:
    raise ImproperlyConfigured(
        'ALLOWED_HOSTS must be set when DEBUG is False: the host names this '
        'API answers to, comma-separated, without a scheme.')

# Token for /api/reload/, sent as the X-Admin-Token header. (/api/train/ was
# removed on 2026-12-20; retraining is command-line only.)
# Unset = the endpoint is switched off (503), not open.
ADMIN_TOKEN = os.environ.get('ADMIN_TOKEN', '')

INSTALLED_APPS = [
    'django.contrib.contenttypes',
    'django.contrib.staticfiles',
    'corsheaders',
    'rest_framework',
    'api',
]

MIDDLEWARE = [
    'corsheaders.middleware.CorsMiddleware',
    'django.middleware.common.CommonMiddleware',
]

ROOT_URLCONF = 'backend.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {'context_processors': ['django.template.context_processors.request']},
    },
]

WSGI_APPLICATION = 'backend.wsgi.application'

# No database: the API is stateless and stores no user data.
DATABASES = {}

# Per-process cache, used only for the rate-limit counters.
CACHES = {'default': {'BACKEND': 'django.core.cache.backends.locmem.LocMemCache'}}

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True
STATIC_URL = 'static/'
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# The React site in web/ fetches this API from the browser, so its address
# must be listed here. (The Flask frontend calls the API from its own server
# and needs no entry.)
#
# An origin is scheme + host + optional port and nothing else. django-cors-
# headers compares the browser's Origin header literally, so a trailing slash
# matches nothing, and the only symptom is a CORS error in the browser console
# while curl reports a perfectly healthy 200. The slash is dropped here; a
# missing scheme is left alone, because unlike ALLOWED_HOSTS an origin without
# one is wrong in a way this cannot guess (http or https?).
CORS_ALLOWED_ORIGINS = [o.rstrip('/') for o in env_list('CORS_ALLOWED_ORIGINS')]

_schemeless = [o for o in CORS_ALLOWED_ORIGINS if '//' not in o]
if _schemeless and not DEBUG:
    raise ImproperlyConfigured(
        f'CORS_ALLOWED_ORIGINS needs a scheme on each entry: {_schemeless}. '
        'Write https://site.vercel.app, not site.vercel.app.')

# Uploads. A FASTA over MAX_FASTA_BYTES is refused with 413 before it is read.
MAX_FASTA_BYTES = 20 * 1024 * 1024
DATA_UPLOAD_MAX_MEMORY_SIZE = MAX_FASTA_BYTES + 1024 * 1024   # pasted FASTA arrives as JSON
FILE_UPLOAD_MAX_MEMORY_SIZE = 5 * 1024 * 1024                 # larger files spool to disk

# Requests per client IP (per worker process) on the prediction endpoints.
# RATELIMIT_ENABLE=False switches them off, e.g. for a load test.
RATELIMIT_ENABLE = os.environ.get('RATELIMIT_ENABLE', 'True') == 'True'
RATE_LIMITS = {'forecast': '60/m', 'predict': '10/m', 'timeline': '10/m', 'batch': '5/m',
               'export': '30/m', 'ask': '10/m'}

# Project assistant (/api/ask/, api/assistant.py): retrieval over the project's
# own documents, with Grok (xAI) writing the answer from what was retrieved.
# The key is read from the environment at call time and is never logged or
# returned by the API. With no key the endpoint still answers, with the
# matching passages themselves, so a demo needs no account.
#   XAI_API_KEY   the key from console.x.ai; unset disables generation only
#   XAI_MODEL     model id, default grok-4.3
#   XAI_BASE_URL  API root, default https://api.x.ai/v1

# Batch CSV upload on /forecast (POST /api/forecast/batch/).
BATCH_MAX_ROWS = 10_000
BATCH_MAX_BYTES = 2 * 1024 * 1024
BATCH_COLUMNS = ['antibiotic', 'genus', 'species', 'taxon_id', 'mic_value', 'mic_sign']

REST_FRAMEWORK = {
    'DEFAULT_RENDERER_CLASSES': ['rest_framework.renderers.JSONRenderer'],
    'DEFAULT_PARSER_CLASSES': ['rest_framework.parsers.JSONParser', 'rest_framework.parsers.MultiPartParser'],
}

# ML Model paths
TRAINED_MODELS_DIR = BASE_DIR / 'trained_models'
# /api/train/ writes here, never over the served model. A candidate reaches
# TRAINED_MODELS_DIR only through experiments/promote.py, which also writes
# its threshold, calibration and metrics.json.
CANDIDATE_MODELS_DIR = TRAINED_MODELS_DIR / 'candidates'
DATA_DIR = BASE_DIR.parent  # FYP1 root

AMR_OUTPUT_DIR   = DATA_DIR / 'amr_output'
MAPPED_OUTPUT_DIR = DATA_DIR / 'mapped_output'
FASTA_OUTPUT_DIR  = DATA_DIR / 'fasta_output'
SAMPLE_MAPPED_DIR = DATA_DIR / 'sample_mapped_output'
SAMPLE_FASTA_DIR  = DATA_DIR / 'sample_fasta_output'
