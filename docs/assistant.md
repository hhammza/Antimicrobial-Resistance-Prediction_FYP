# The project assistant (RAG)

A question about this project, answered from this project's own documents.

The page is `/assistant` on the React site; the endpoint is `POST /api/ask/`.
It is **not** one of the trained models: it never predicts resistance, never
loads a model file, and never reads the data. It reads the repository's
documentation and results, and has Grok (xAI) write an answer from the passages
it found. Every answer is shown with those passages, so an examiner can check
each claim against a file in this repository.

Contents: [1. Why it exists](#1-why-it-exists) ·
[2. How an answer is produced](#2-how-an-answer-is-produced) ·
[3. The passages](#3-the-passages) ·
[4. Retrieval: BM25](#4-retrieval-bm25) ·
[5. Generation: Grok](#5-generation-grok) ·
[6. The API](#6-the-api) ·
[7. The page and the panel](#7-the-page-and-the-floating-panel) ·
[8. Configuration](#8-configuration) ·
[9. Running it](#9-running-it) ·
[10. Rebuilding the passages](#10-rebuilding-the-passages) ·
[11. Costs and limits](#11-costs-and-limits) ·
[12. Tests](#12-tests) ·
[13. What it deliberately does not do](#13-what-it-deliberately-does-not-do) ·
[14. How the answer is formatted](#14-how-the-answer-is-formatted) ·
[15. Looking at it in a browser](#15-looking-at-it-in-a-browser)

---

## 1. Why it exists

The project is large: nine models compared, three frontends' worth of pages, a
Python library, a cleaning pipeline and about forty documents. A reader who
asks "which model is served, and why that one?" should not have to know that
the answer lives in `docs/models.md`.

Retrieval-augmented generation (RAG) answers that kind of question without
training anything and without letting a language model invent facts: the model
is given the project's own text and is allowed to use nothing else.

## 2. How an answer is produced

```
question
   │
   ├─ 1. tokenise            api/assistant.py: tokenize()
   ├─ 2. score every passage  api/assistant.py: _score()          BM25, no network
   ├─ 3. keep the best few    api/assistant.py: retrieve()        TOP_K, PER_SOURCE, MIN_SCORE
   │                                                              MIN_COVERAGE rejects off-topic
   ├─ 4. build the prompt     api/assistant.py: _context_block()
   ├─ 5. ask Grok             api/assistant.py: _call_grok()      the only network call
   └─ 6. answer + passages    api/views.py: AssistantView
```

Step 3 decides everything. If it returns nothing, no request is made to Grok at
all: the endpoint answers "nothing in the project documents matches that
question". A question the documents do not cover therefore costs nothing and
cannot be answered from the model's own memory.

## 3. The passages

Built by [`scripts/build_assistant_corpus.py`](../scripts/build_assistant_corpus.py)
into `backend/api/assistant_corpus.json`.

**Why that path.** The deployed backend image is `backend/` only
(`.dockerignore` excludes `docs/`, `notebooks/`, `experiments/` and `scripts/`).
A corpus read from `docs/` at runtime would work locally and 404 in production,
so the passages are built on a developer machine and committed inside
`backend/`.

**What goes in** (the `MARKDOWN`, `TABLES` and `JSON_FACTS` lists at the top of
the script):

| Source | What it contributes |
|---|---|
| `README.md`, `CHANGES.md` | what the project is, and what changed when |
| `docs/*.md` | architecture, models, data, results, deployment, evaluation guide and Q&A |
| `docs/report/*.md` | the report chapters: data, methodology, results, deviations |
| `notebooks/README.md` | what each notebook does and what it measured |
| `amrpredict-lib/README.md`, `amrpredict-lib/docs/*.md` | the Python library and its API |
| `web/README.md` | the React frontend |
| `experiments/results/forecast_comparison/*/comparison.csv` | every model's measured scores, as a table |
| `backend/trained_models/*_metrics.json` | the served models' own metrics |
| `experiments/results/forecast_comparison/*/summary.json` | each comparison run's settings |

A result file that does not exist yet is skipped with a note, so the corpus can
be rebuilt while a training run is still going.

**How a document becomes passages:**

1. Markdown noise is removed: HTML comments, images, link URLs (the link text
   stays) and code fences (the code stays).
2. The document is split at every heading from `#` to `####`. Each passage
   carries its heading path as a title, e.g.
   `models.md > The served forecaster > Why LightGBM`. A reader looking at a
   citation sees the section, not just the file.
3. A section longer than `MAX_CHARS` (1400) is split again, cutting at a blank
   line or a space, with `OVERLAP` (180 characters) carried into the next
   passage so a sentence split across the boundary still reads.
4. A passage shorter than `MIN_CHARS` (80) is dropped: that is a heading with
   nothing under it.
5. A CSV of results becomes a markdown table, and a metrics JSON becomes
   `a.b.c: value` lines with floats rounded to four places.

**Two things are done to a results table that are not done to prose**, and both
are about ranking rather than reading.

*A lead sentence is generated* (`table_lead()`): "the best model in this table
is XGBoost, lab AUC 0.9108", and the same for LightGBM. A table of numbers and
column names shares almost no words with a question like *"which model is
best"* or *"how much better is it"*, so without a sentence in ordinary words
the table loses to prose that merely mentions the models. Every word of the
sentence is read from the table itself, so rerunning a notebook and rebuilding
the corpus updates it; nothing is written by hand and nothing can go stale.

*A wide table is split by columns* (`column_groups()`), each part keeping the
model-name column so it reads on its own. BM25 divides a passage's score by its
length relative to the average, and notebook 08's comparison is 25 columns, 385
tokens against an average passage of 101 — a penalty of about three. Whole, it
ranked below prose for its own question; split into six parts of about 120
tokens, it ranks first.

The current corpus is about 650 passages from 41 documents, roughly 640 KB of
JSON.

## 4. Retrieval: BM25

`api/assistant.py` builds its own BM25 index. No vector database, no embedding
API and no new dependency.

**Why not embeddings.** An embedding index would need an embedding API (another
key, another bill, another thing to be rate limited during a demo) or a local
embedding model (hundreds of megabytes of PyTorch in a 512 MB free-tier
container). For forty documents of the project's own vocabulary — antibiotic
names, model names, file names, metric names — exact term matching is the right
tool: a question about "VME" or "AUC 0.9107" or `amr_lgbm_final_model.txt`
should match the passage containing that exact token, which is precisely what
BM25 is good at and what embeddings blur.

**Why not plain TF-IDF cosine**, which this started as: with a short question,
cosine similarity over a long passage is dominated by words that appear
everywhere ("model", "data", "project"), and it rewards long passages for being
long. BM25 saturates term frequency (`K1 = 1.5`) and normalises by passage
length (`B = 0.75`). In practice the switch moved the measured-scores files
from rank 20-plus to the first page for "what is the AUC of the forecasting
model?".

**The scoring, term by term.** For a question term *t* in passage *d*:

```
idf(t) = max(log(1 + (N - df(t) + 0.5) / (df(t) + 0.5)), 0)

                  f(t,d) · (K1 + 1)
score(t,d) = idf(t) · ───────────────────────────────────
                  f(t,d) + K1 · (1 - B + B · |d| / avgdl)
```

- `N` is the number of passages, `df(t)` how many contain *t*.
- `f(t,d)` is the term's frequency in the passage, `|d|` its length in terms,
  `avgdl` the mean length.
- The idf is floored at zero, so a word in nearly every passage can never push
  a score down.
- A passage's **title counts twice**, as a heading does for a reader skimming.

**Tokens.** Lower case, `[a-z0-9_.%-]+`, nothing one character long, and a
40-word stop list. Dots and percent signs are kept, so `0.9107`, `lightgbm`,
`amr_lgbm_final_model.txt` and `95%` each survive as one term.

**Plurals are folded onto singulars** (`singular()`), because the documents and
the question do not have to agree on number. The documents write
"hyperparameters"; a reasonable question writes "hyperparameter". Without the
fold that word appears in no passage, the off-topic test below weighs it at
maximum idf, and a fair question about the project is turned away — which is
exactly what happened before the fold was added, on
*"what did hyperparameter tuning change?"*.

The rule is deliberately crude: `-ies` becomes `-y`, and a trailing `s` is
dropped. It is applied to the index and to the question by the same function,
so the two sides always agree even where the fold is not real English
("leaves" becomes "leave"). A word is left alone when it is short, when it
contains a digit — so no metric is ever altered — when it ends in `ss`, `us` or
`is` ("class", "versus", "analysis"), or when it is in `NEVER_FOLD`, the small
list of singulars that merely look plural ("bias", "status", "series"). No
stemmer and no word list is downloaded for this; a real stemmer (Porter,
Snowball) would be a dependency and would also fold "tuning" to "tune", which
buys nothing here.

**Three filters decide what the model sees:**

| Constant | Value | What it does |
|---|---|---|
| `TOP_K` | 6 | passages sent to Grok |
| `PER_SOURCE` | 2 | passages one document may contribute, so a long document cannot fill every slot and crowd out the file that holds the answer |
| `MIN_SCORE` | 0.25 | a passage below a quarter of the best passage's score is dropped |
| `MIN_COVERAGE` | 0.4 | **the off-topic test**, below |

**The off-topic test.** Scores are reported relative to the best passage, so
the best passage always scores 1.0 — which on its own can never reject a
question. Coverage is the second measure: the idf-weighted share of the
question's words that a passage actually contains, where **a word the corpus
has never seen counts at the highest possible weight**. So "kubernetes helm
chart" does not match the passage containing "comparison chart": two of its
three words are unknown to the project, coverage stays near zero, and the
endpoint answers "nothing in the project documents matches that question"
without spending a request. This is the mechanism that keeps the assistant
inside the project.

**Cost.** Indexing 600 passages takes about 0.16 s, once per process, on the
first question. Scoring a question is a dictionary lookup per term per passage:
milliseconds. Nothing is loaded at start-up, so a server with no assistant
traffic pays nothing.

## 5. Generation: Grok

`_call_grok()` posts to `{XAI_BASE_URL}/chat/completions` (OpenAI-compatible)
with `temperature 0.2`, `max_tokens 800` and a 45 second timeout.

The system prompt (`SYSTEM_PROMPT`, quoted in full in the source) requires:

- every statement supported by a passage, cited as `[1]`, `[2]`;
- **no invented numbers** — if a metric, file name or date is not in the
  passages, say the documents do not state it;
- if the passages do not answer the question, say so in one sentence and name
  the part of the project that would hold the answer;
- short, plain answers, in the project's own wording, for a reader who may be
  an examiner.

Failures are turned into messages fit to show on a page, and **the API key is
never part of any of them**:

| What happened | HTTP out | Message |
|---|---|---|
| No key set | 200 | the passages themselves, labelled as such |
| Nothing retrieved | 200 | "nothing in the project documents matches" |
| 401 from xAI | 502 | the key was refused; check `XAI_API_KEY` |
| 402 or 429 from xAI | 503 | out of quota or rate limited — **passages still returned** |
| Timeout | 504 | did not answer within 45 s |
| Network error | 502 | could not reach the API |
| Unreadable body | 502 | could not read the answer |

In every failing case the endpoint still returns `sources`, so the page shows
what the question matched even when no answer could be written.

## 6. The API

### `GET /api/ask/`

What the assistant can answer from. No key needed, nothing is spent.

```json
{"ready": true, "passages": 611, "documents": 38, "built_at": "2026-12-20",
 "model": "grok-4.3", "answers_written_by_grok": false}
```

`answers_written_by_grok` is `true` only when a key is set on the server. The
key itself is never returned.

### `POST /api/ask/`

```bash
curl -X POST http://localhost:8000/api/ask/ \
  -H "Content-Type: application/json" \
  --data '{"question": "which model is served in the backend?"}'
```

```json
{
  "answer": "The served forecasting model is LightGBM ... [1][2]",
  "sources": [
    {"n": 1, "source": "docs/models.md", "title": "models.md > The served forecaster",
     "score": 1.0, "excerpt": "..."}
  ],
  "written_by": "Grok (xAI), from the passages above",
  "model": "grok-4.3",
  "question": "which model is served in the backend?"
}
```

Errors: `400` for a body that is not a JSON object or an empty question, `429`
when this IP passes `RATE_LIMITS['ask']` (10 a minute), `503` when the corpus
file is missing, and the Grok statuses in the table above. A question longer
than 1000 characters is truncated, not refused; control characters and repeated
whitespace are stripped (`clean_question`).

## 7. The page, and the floating panel

Two ways into the same conversation. Both call `POST /api/ask/` through
[`web/src/lib/assistant.ts`](../web/src/lib/assistant.ts), which holds the
state, and both draw a turn with
[`web/src/components/AssistantTurns.tsx`](../web/src/components/AssistantTurns.tsx),
so they cannot answer differently or drift apart.

### 7.1 The floating panel (added 2026-12-20)

[`web/src/components/AssistantWidget.tsx`](../web/src/components/AssistantWidget.tsx),
mounted in `Layout` so it is on **every** page.

- **Closed, it is one button** in the bottom-right corner: a chat icon with the
  label "Ask about this project". On a phone the label is dropped and the
  button becomes a circle, because the text does not fit beside the icon; the
  `aria-label` still names it for a screen reader.
- **Open, it is a panel** with a cross in its header. On a desktop it is a
  25 rem card above the corner; on a phone (`max-width: 575.98px`) it covers
  the screen, because a 380 px card on a 360 px screen leaves no room for an
  answer, let alone its sources. It respects `env(safe-area-inset-*)`, so the
  notch and the home indicator do not sit on top of it.
- **Closing:** the cross, or Escape from anywhere in the panel.
- **Whether it was open is remembered in `sessionStorage`**, not
  `localStorage`: moving between pages keeps it open, but a fresh visit starts
  closed, so nobody meets a chat panel they did not ask for.
- Its header carries the same two warnings as the page: a `DOCUMENTATION`
  badge and the line "Not a model: it reads this project's documents". Before
  the first question it also links to `/forecast` and `/predict` as the
  trained models. A test asserts both are present.
- An expand icon opens the full page; the widget **hides itself on
  `/assistant`**, so the two are never on screen at once.
- The panel's body scrolls with `overscroll-behavior: contain`, so scrolling
  to the end of an answer does not start scrolling the page behind it.
- Styles: [`web/src/styles/assistant.css`](../web/src/styles/assistant.css),
  with dark-mode shadows in `dark.css` as the project requires. It is hidden
  in `@media print` and its hover lift is dropped under
  `prefers-reduced-motion`.

### 7.2 The full page

[`web/src/pages/Assistant.tsx`](../web/src/pages/Assistant.tsx), routed at
`/assistant`, linked in the navbar as **Assistant**. It is the panel's
conversation with room to read the passages.

- A banner states, before anything is asked, that this is **not one of the
  project's models** and links to `/forecast` and `/predict` for the trained
  ones. The title carries a `DOCUMENTATION` badge. This follows the project's
  rule that the frontend must never let a reader confuse a trained model, a
  simulation and, now, a documentation tool.
- A status line says how many passages and documents are searched, when they
  were indexed, and whether answers are written by Grok or are the passages
  themselves.
- Five suggested questions, shown until the first question is asked.
- Each turn is a card: the question, then the answer, then a collapsible
  **sources** list with each passage's heading path, file path, match
  percentage and a 400-character excerpt.
- On failure the error is shown in the card with the retrieved passages under
  it, so the page is still useful when the quota is gone.

The Flask site (`frontend/`) does not have this page. It is the older frontend
and the assistant was built for the React one.

## 8. Configuration

Read from the environment at call time (`backend/backend/settings.py` documents
them; nothing is stored in the repository):

| Variable | Default | Meaning |
|---|---|---|
| `XAI_API_KEY` | *(unset)* | the provider's key. **Unset disables generation only** — retrieval still answers |
| `XAI_MODEL` | `grok-4.3` | model id |
| `XAI_BASE_URL` | `https://api.x.ai/v1` | API root; any OpenAI-compatible endpoint works |

### Grok (xAI) or Groq — either one

The call is a plain OpenAI-compatible `POST /chat/completions`, so the provider
is three environment variables, not a code change. The key's prefix says which
you have:

| Key prefix | Provider | `XAI_BASE_URL` | `XAI_MODEL` |
|---|---|---|---|
| `xai-...` | xAI Grok (console.x.ai) | *(default)* | *(default)* `grok-4.3` |
| `gsk_...` | Groq (console.groq.com) | `https://api.groq.com/openai/v1` | e.g. `openai/gpt-oss-120b` |

The variable names keep the `XAI_` prefix whichever provider is used, because
renaming them would break every deployment that already sets them.

[`scripts/check_assistant_key.py`](../scripts/check_assistant_key.py) checks a
key end to end without printing it: it reports the key's length and prefix
shape only, lists the models the key may actually use, and sends one short
completion.

```bash
python scripts/check_assistant_key.py            # as configured
python scripts/check_assistant_key.py --ipv4     # if the handshake times out
```

`--ipv4` exists because `api.groq.com` resolves to IPv6 first and some home
connections route it nowhere, which surfaces as a TLS handshake that times out
after 30 s while `curl` (which picks IPv4) connects instantly.

**Never hard-code a model id from a tutorial.** Groq retires models on a
schedule (<https://console.groq.com/docs/deprecations>): it shut down
`llama-3.3-70b-versatile` and `llama-3.1-8b-instant` on 2026-08-16, and
`qwen/qwen3-32b` and `meta-llama/llama-4-scout-17b-16e-instruct` a month
earlier. A retired id gives **HTTP 404 on every question while the key itself
is perfectly good**, which is what happened here on 2026-12-20. The endpoint
now says so in as many words and names the checker, instead of reporting a bare
404 that sends the reader looking for a broken URL. Run the checker and take an
id from the list it prints.

`RATE_LIMITS['ask'] = '10/m'` in settings caps requests per IP.

**The key is never committed.** It is not in any file of this repository, it is
not written to a log, and `GET /api/ask/` reports only whether one is set.

## 9. Running it

```bash
# 1. build the passages (only after documents change)
python scripts/build_assistant_corpus.py

# 2. the key, for this shell only
export XAI_API_KEY=xai-...            # PowerShell: $env:XAI_API_KEY="xai-..."

# 3. the backend, then the site
cd backend && python manage.py runserver
cd web && npm run dev                 # open http://localhost:5173/assistant
```

Without step 2 the page works and answers with the documentation itself.

On a host (Render, Railway, a container), set `XAI_API_KEY` as an environment
variable in the dashboard, never in a file.

## 10. Rebuilding the passages

Run `python scripts/build_assistant_corpus.py` and commit
`backend/api/assistant_corpus.json` whenever:

- a document in `docs/`, `README.md` or `CHANGES.md` changes;
- a notebook run writes new results (`comparison.csv`, `summary.json`);
- a model is promoted and its `metrics.json` changes.

The script prints how many passages came from how many documents, and lists
anything it could not find. It never calls an API.

## 11. Costs and limits

- **Retrieval is free and offline.** No key, no network, no model.
- **Generation is billed by xAI per token.** One answer sends up to six
  passages (about 1400 characters each) plus the prompt, so roughly 2-3 k input
  tokens and up to 800 output tokens.
- Grok's free credit arrangements have changed repeatedly; check
  console.x.ai for what your account actually has before relying on it being
  free. The endpoint degrades to retrieval-only if the quota runs out, so a
  demo cannot break because of it.
- A question the documents do not cover never reaches Grok, so off-topic
  traffic costs nothing.

## 12. Tests

[`backend/tests/test_assistant.py`](../backend/tests/test_assistant.py), 17
tests, no network:

| Group | What is checked |
|---|---|
| `Status` | `GET /api/ask/` reports a built corpus; the response never contains the key |
| `Retrieval` | a project question retrieves project documents, ordered by score; an unrelated question retrieves nothing; no document fills every slot; questions are cleaned |
| `WithoutAKey` | the answer is the documentation itself; an unrelated question says so |
| `WithAKey` | `_call_grok` replaced by a stub: the answer comes back with its sources, the sources shown are exactly what the model was given, an unrelated question never calls Grok, a Grok failure still returns the passages, and the prompt forbids inventing numbers |
| `BadInput` | empty question, non-JSON body, JSON that is not an object, and `GET` with a query string |
| `NoModelIsTouched` | the module never references the model registry, `ml_models`, `TRAINED_MODELS_DIR`, lightgbm or joblib |

```bash
python -m unittest discover -s backend/tests -p "test_assistant.py"
```

## 13. What it deliberately does not do

- **It does not predict anything.** No trained model is loaded; the test above
  enforces it.
- **It does not read the data.** `Data/` and `experiments/cache/` are not in
  the corpus.
- **It does not answer from the language model's own knowledge.** With no
  matching passage it says so instead.
- **It does not remember a conversation.** Each question is retrieved and
  answered on its own; the page keeps the history for the reader, not for the
  model. A follow-up like "and the second one?" will not resolve — ask the
  full question.
- **It does not learn from questions.** Nothing is written back; the corpus
  only changes when the builder is run.

---

## 14. How the answer is formatted

The model writes Markdown. Until 2026-12-20 the page showed it as literal text:
`**LightGBM**` with its stars, `- ` before every bullet, a table as a row of
pipes. [`web/src/components/AnswerText.tsx`](../web/src/components/AnswerText.tsx)
renders it.

**Only the subset the system prompt asks for**, which keeps the output
predictable: headings (shown as `h5`/`h6`, so an answer never outranks the card
it sits in), bullet and numbered lists, fenced code, tables, `**bold**`,
`*italic*`, `` `code` `` and the `[1]` citations. A table needs its `|---|`
separator row to be read as one, so a pipe in a sentence (`--model lgbm | kmer`)
stays prose. An item that wraps onto an indented line is joined to the item
above it. Anything else — images, raw HTML, footnotes — is shown as the plain
text it is.

**A `[1]` becomes a superscript naming the passage it points at**, as a
tooltip: "The served forecaster — docs/models.md". A number with no passage
behind it is the model's slip, so it is shown greyed and is not a reference.

**It is built as React elements and never touches `dangerouslySetInnerHTML`.**
The answer is text from a language model, which is untrusted input: a model
that writes `<script>` or `<img onerror=...>` produces visible characters and
nothing else. A test asserts exactly that.

The floating panel passes `compact`, which tightens the spacing and drops the
font a little, because it is a phone wide at most.

When no API key is set, the fallback answer is Markdown too: each passage gets a
`**[n] title** — \`source\`` heading and is then passed through, because a
passage is already Markdown written in one of this project's documents.
Rendering it is what makes it readable. A passage cut at 600 characters can end
inside a code fence, so `_balanced()` closes it; without that the rest of the
answer would disappear into the block.

## 15. Looking at it in a browser

[`web/scripts/screenshot_pages.mjs`](../web/scripts/screenshot_pages.mjs) opens
every page at 360, 768 and 1280 px, screenshots it, and reports any element
whose right edge is past the viewport. Horizontal overflow is the bug worth
catching: one unwrapped table or one fixed width makes the whole page scroll
sideways on a phone, and then every page looks broken.

[`web/scripts/shoot_assistant.mjs`](../web/scripts/shoot_assistant.mjs) opens
the floating panel, asks a question and photographs the answer, which is the
check the overflow sweep cannot make: whether a formatted answer looks right.

```bash
# with the backend on :8000 and the dev server on :5173
cd web
npm run shots              # all pages, three widths
npm run shots:assistant    # the floating panel and one answer
```

Both use a Chrome or Edge already installed (`--channel chrome|msedge`) rather
than Playwright's own browser download; pass `--download` to use the bundled
one after `npx playwright install`. Images go to `web/screenshots/`, which
`.gitignore` excludes: they are for looking at, not for committing.

**What the sweep found on 2026-12-20:** `/assistant` overflowed by 51 px at
360 px. `components.css` gives every `.btn-sm` `white-space: nowrap` and
`flex-shrink: 0`, which is right for a toolbar button but means a suggested
question — a whole sentence — could neither wrap nor shrink, so it pushed the
page sideways. The `.assistant-suggestion` class overrides both. All 36
page/width combinations are now clean, with no console errors.
