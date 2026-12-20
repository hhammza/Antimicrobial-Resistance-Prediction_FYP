# Running and deployment

*Part of the [project documentation](README.md). Moved from the top-level README on 2026-11-14; section numbers (§) are kept, so older references still match.*

## 9. Running, training, deploying

### Local (macOS/Linux)

```bash
./start.sh            # backend + React app (web/) on http://127.0.0.1:5173
./start.sh --flask    # backend + the older Flask app (frontend/) on http://127.0.0.1:5001
./start.sh --update   # also reinstall or upgrade the dependencies (needs internet)
```

Creates `.venv` if missing, installs both requirement sets, checks for **libomp** (LightGBM's OpenMP dependency, without it `import lightgbm` fails on macOS and the forecaster silently degrades to heuristics), starts Django on 8000 and waits for `/api/health/` to answer. It then starts the React app with Vite on **5173**, which passes `/api` through to the backend; the first run installs its packages with `npm ci`. The React app needs Node.js 18 or newer; without Node, or with `--flask`, the launcher starts Flask on **5001** instead (`app.py`'s default; not 5000, which macOS AirPlay Receiver owns). If port 8000 already has this project's backend (an earlier `./start.sh` still running), the launcher uses it and leaves it running on exit; if another program holds 8000, the backend moves to the next free port and the frontend is pointed there. It opens the browser and tears down what it started on Ctrl-C. Only the React app has the Resistance Explorer.

Windows: `start.bat`, with the same options (`--flask`, `--update`), in two `cmd` windows: ports 8000 and 5173, or 5001 with `--flask`. It creates `.venv` if missing and runs everything with the venv's Python, so no activation is needed.

Both launchers start the backend with `DEBUG=True`, local development mode, so no `SECRET_KEY` or `ALLOWED_HOSTS` is needed (Django makes a random key per process). Starting the backend by hand needs the same: `DEBUG=True python manage.py runserver`, or `set DEBUG=True` first on Windows. There is no `migrate` step: the API uses no database.

Reload Models needs a password you choose when you start (training is not in
the sites: it is command-line only, see below):

```bash
ADMIN_TOKEN=some-password ./start.sh          # macOS / Linux
```

```bat
set ADMIN_TOKEN=some-password
start.bat
```

(Windows: both lines in the same Command Prompt window; in PowerShell the first is `$env:ADMIN_TOKEN="some-password"`)

then send it as the `X-Admin-Token` header to `POST /api/reload/`. Without `ADMIN_TOKEN` every page works and that endpoint is switched off (503).

### Training

```bash
cd backend && python train_models.py --model all     # or lgbm / kmer
python train_models.py --model lgbm --max-files 500  # seeded random subset of files
python train_models.py --model lgbm --model-dir /tmp/out   # write somewhere else
```
Windows: `scripts\train_all.bat`. The trainer finds the data in `Data/` itself. With all files, the LightGBM trains in about 4 minutes on 1.56 M rows (cleaning v5); the K-mer model takes about an hour, because it computes GC content row by row. Training writes to `backend/trained_models/candidates/<model>/` and never touches the deployed models; a model is served only after `experiments/promote.py`, which also writes its `metrics.json`.

### Continuous integration (GitHub Actions)

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every push and pull request:

| Job | When | What |
|---|---|---|
| `tests` | every push and PR | Python 3.12, scikit-learn 1.6.1 (as the image and the library pin): backend, frontend and RL-converter tests (`unittest`), and the `amrpredict` library (`pytest`). No PyTorch: no test uses stable-baselines3 |
| `web` | every push and PR | Node 22: `npm ci`, type check, unit tests (Vitest), production build, and `npm audit` of the site's own dependencies |
| `docker` | pushes to `main`, or by hand | Builds `backend/Dockerfile` (AMRFinderPlus with its pinned database; the conda layer is cached between runs), starts it with production settings, and runs [`scripts/ci_docker_smoke.py`](../scripts/ci_docker_smoke.py): `/api/health/` must say `searches_genes: true`, and one complete genome from the gene model's **test** list, downloaded from BV-BRC, must come back from `/api/predict/` with `genes_found` and `species_detected` within the page's 120 s. Then it installs the `amrpredict` wheel in the same image and runs [`scripts/ci_library_genes.py`](../scripts/ci_library_genes.py): the library's gene model, with the real AMRFinderPlus, must give the API's answer on that genome (first passed 2026-11-15) |

The same commands locally: `python -m unittest discover -s backend/tests` (and `-s frontend/tests`, `-s experiments/evolution -p "test_*.py"`), and `PYTHONPATH=src python -m pytest -q` in `amrpredict-lib/`.

**End to end, in a real browser:** `python scripts/e2e_check.py --start` opens every page, submits every form and checks every download (23 steps; needs `python -m pip install playwright`). The same steps by hand, and how to run it against the deployed site: [docs/E2E_CHECKLIST.md](E2E_CHECKLIST.md).

### Docker (backend)

```bash
docker build -f backend/Dockerfile -t amr-backend .      # from the project root
docker run -p 8000:8000 -e SECRET_KEY=... -e ALLOWED_HOSTS=localhost -e ADMIN_TOKEN=... amr-backend
```

The image holds `backend/` only (about 21 MB of code and models, plus AMRFinderPlus from bioconda for the gene model); the root `.dockerignore` keeps `Data/`, `experiments/` and the other folders out. It runs gunicorn on `$PORT` (8000 by default). Retraining is not possible inside it and is not exposed on the web at all (removed 2026-12-20): run `python backend/train_models.py` on a machine that has `Data/`.

AMRFinderPlus's database is pinned to **2026-08-07.1**, the version the gene model was trained with, instead of the newest one `amrfinder -u` would fetch: `backend/docker/fetch_amrfinder_db.py` downloads exactly that version from NCBI (43 files, about 130 MB) and the build stops if a file is missing or the version differs; `AMRFINDER_DATABASE` points at it. To move to a newer database, change `AMRFINDER_DB_VERSION` in the Dockerfile together with a gene model retrained on it. With AMRFinderPlus in the image, `/predict` serves the gene model; check `/api/health/` → `models.kmer_resistance.searches_genes` is `true`.

### Deployment (Render for the API, Vercel for the React site)

The free-tier route, configured in [render.yaml](../render.yaml) and
[web/vercel.json](../web/vercel.json). Two services, no database: the API keeps
no state (`DATABASES = {}`) and the models travel inside the backend.

| | Backend (Render) | Frontend (Vercel) |
|---|---|---|
| What builds | the Python runtime, **not** `backend/Dockerfile` | Vite |
| Root directory | `backend` | `web` |
| Build | `pip install -r requirements.txt` | `npm run build` (auto) |
| Start | `gunicorn backend.wsgi:application --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120` | static, no server |
| Health check | `/api/health/` | n/a |
| Env vars | the table below | `VITE_API_URL` = the Render host + `/api` |

### Every environment variable, and whether you need it

Read from `backend/backend/settings.py` and `backend/api/assistant.py`. Nothing
else is consulted: there is no `python-dotenv` in `backend/requirements.txt`
and no code that parses a file, so **every value must be a real environment
variable**.

**Required. The service will not start without them**, because `settings.py`
raises `ImproperlyConfigured` when `DEBUG` is off and either is missing. (On
Render, `ALLOWED_HOSTS` is satisfied by the platform's own
`RENDER_EXTERNAL_HOSTNAME`, so only `SECRET_KEY` is truly required there.)

> **If every URL answers a bare `Bad Request (400)`**, that is Django's
> `DisallowedHost`, not a crash: the service is healthy and the Host header is
> not in `ALLOWED_HOSTS`. The usual cause is pasting the value with its scheme
> (`https://host`), which can never match, because Django compares against the
> Host header and that carries no scheme. `settings.py` now strips a scheme, a
> path and a trailing slash from each entry, so the mistake no longer bites;
> `backend/tests/test_allowed_hosts.py` keeps it that way.

| Variable | Value |
|---|---|
| `SECRET_KEY` | let Render generate it (`generateValue: true` in `render.yaml`) |
| `ALLOWED_HOSTS` | the service's own host, e.g. `amr-api.onrender.com`. Comma-separated for several. **On Render you can leave it out**: `settings.py` reads Render's own `RENDER_EXTERNAL_HOSTNAME` and adds it |

**Required for the website to work.** The API is healthy without it, but every
page fails in the browser.

| Variable | Value |
|---|---|
| `CORS_ALLOWED_ORIGINS` | the Vercel address, e.g. `https://amr-intelligence-platform.vercel.app`. **With** the scheme; a trailing slash is dropped for you, a missing scheme is refused at startup |

> **If the API answers `curl` with 200 but every page shows a connection
> error**, this is the setting. django-cors-headers compares the browser's
> `Origin` header literally, so the API stays perfectly healthy while the
> browser refuses to hand the response to the page. Check for
> `Access-Control-Allow-Origin` in the reply:
> `curl -i -H "Origin: https://<your-site>.vercel.app" https://<api>/api/health/`

Set it after Vercel gives you the URL; see the deployment order below.

**The project assistant** ([assistant.md](assistant.md)). All three may be left
out: `/api/ask/` then answers with the matching documentation instead, so the
site works before an account exists.

| Variable | Value |
|---|---|
| `XAI_API_KEY` | `gsk_...` (Groq) or `xai-...` (xAI Grok) |
| `XAI_BASE_URL` | Groq: `https://api.groq.com/openai/v1`. Leave unset for xAI |
| `XAI_MODEL` | Groq: e.g. `openai/gpt-oss-120b`. Leave unset for xAI. Confirm with `python scripts/check_assistant_key.py`, because providers retire ids |

**Optional.**

| Variable | Default | What it does |
|---|---|---|
| `ADMIN_TOKEN` | unset | Guards `/api/reload/`. Unset switches that endpoint **off** (503); it is never left open, so skipping this is safe |
| `FORECAST_MODEL` | unset (LightGBM) | `xgboost` serves notebook 08's tuned XGBoost on `/forecast` instead, from `backend/trained_models/forecast_xgb/`: +0.0027 laboratory AUC, +35 MB resident, 1.25 points more missed resistant isolates. Falls back to LightGBM with a message if the bundle or the package is missing, so it never breaks a deployment. [Which model answers /forecast](forecast-model.md) |
| `PYTHON_VERSION` | `3.12` | Already in `render.yaml` |
| `WEB_CONCURRENCY` | `1` | Gunicorn workers. Do not raise it on a free instance; see below |
| `RATELIMIT_ENABLE` | `True` | Leave it |

**Do not set.**

| Variable | Why not |
|---|---|
| `DEBUG` | Leave it unset so it stays `False`. `True` on a public URL serves tracebacks with the server's file paths |
| `PORT` | Render sets it, and the start command already binds `$PORT` |
| `AMRFINDER_PATH`, `AMRFINDER_THREADS`, `AMRFINDER_TIMEOUT`, `AMRFINDER_DATABASE` | AMRFinderPlus is not installed on the Python runtime, so the gene model is unavailable whatever these say |

**Render's two `.env` features are not the same thing.** In the Environment
tab, *Add from .env* pastes text and creates real environment variables from
it: that works and is the quickest way to enter the list above. A **secret
file** named `.env` does not: it writes a file into the service's disk, and
nothing in this backend ever reads a file for configuration, so the values
would be silently ignored.

**One worker, deliberately.** The API is 186 MB resident with every model
loaded, or 220 MB with `FORECAST_MODEL=xgboost`, and a free Render instance has
512 MB, so two workers would not fit either way. `backend/Procfile` reads
`--workers ${WEB_CONCURRENCY:-1}`, so a paid instance can raise it without an
edit.

**Not the Dockerfile.** That image installs conda and AMRFinderPlus and its
pinned database, which the free plan cannot build. Without AMRFinderPlus the
gene model reports itself unavailable and `/predict` is served by the k-mer
model, exactly as on a developer laptop. There is nothing to retrain with
either: `Data/` is not in the repository, and retraining is command-line only.

Deploy the backend first: the frontend needs its URL for `VITE_API_URL`, and
the backend needs the frontend's URL in `CORS_ALLOWED_ORIGINS` afterwards.
`web/vercel.json` rewrites every path to `index.html`; without it a reload on
`/assistant` or any other client-side route returns 404.

A free Render service sleeps after 15 minutes idle, so the first request after
a quiet spell takes about a minute. Open the site before a demonstration, and
do not push during one: a push redeploys.

### Deployment (Railway, two services)

| | Backend | Frontend |
|---|---|---|
| Start | `gunicorn backend.wsgi:application --workers 2 --timeout 120` | `gunicorn app:app --workers 2 --timeout 120` |
| Health check | `/api/health/` | `/` |
| Required env vars | `SECRET_KEY`, `ALLOWED_HOSTS` (its Railway domain, plus `healthcheck.railway.app` for the health check), `ADMIN_TOKEN` | `BACKEND_URL` |
| Optional env vars | `CORS_ALLOWED_ORIGINS` (not needed for the Flask site, whose browser never calls the API; **needed** for the React site in `web/`, set to its address), `RATELIMIT_ENABLE=False`, `XAI_API_KEY` / `XAI_MODEL` / `XAI_BASE_URL` (the project assistant, [assistant.md](assistant.md); with no key `/api/ask/` still answers with the matching documentation) | `PORT` (Railway sets it), `LIB_VERSION`, `SECRET_KEY` (unused: no sessions) |

The assistant's passages travel inside the image (`backend/api/assistant_corpus.json`), because `.dockerignore` keeps `docs/` out; rebuild them with `python scripts/build_assistant_corpus.py` and commit the result whenever the documents change.

Leave `DEBUG` unset in production. Without `SECRET_KEY` or `ALLOWED_HOSTS` the backend refuses to start and says which is missing. Generate a key with `python -c "import secrets; print(secrets.token_urlsafe(50))"`.

`frontend/app.py` infers its mode from `PORT`: if Railway sets it, `debug=False`; locally with no `PORT`, debug is on and the server listens on 127.0.0.1 only, since the debugger can run code.

**The React frontend instead of Flask** (`web/`): a service with root directory `web/` (`web/railway.toml`). Nixpacks builds it; `npm start` runs `web/server.mjs`, a plain Node static server. Set `VITE_API_URL` (the backend's `/api` address, read at build time) on it, and `CORS_ALLOWED_ORIGINS` (its address) on the backend. Check it with `python scripts/e2e_check.py --site react --base <web> --api <backend>/api`.
