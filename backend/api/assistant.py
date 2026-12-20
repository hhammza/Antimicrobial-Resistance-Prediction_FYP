"""Project assistant: retrieval over this project's own documents (RAG).

The question is answered in two steps, and only the second one leaves the
machine:

1. Retrieval, here, with no network and no API key: every document of the
   project was split into passages by `scripts/build_assistant_corpus.py` and
   stored in `assistant_corpus.json` next to this file. A BM25 index over
   those passages (built here, with no extra dependency) ranks them against
   the question and the best few are kept.

2. Generation, in `ask()`: the kept passages are sent to Grok (xAI) with the
   question and a prompt that forbids anything not supported by them. The
   answer comes back with the passages it used, so every claim can be checked
   against a file in this repository.

No model of this project is involved: this endpoint answers questions *about*
the project from its documents. It never predicts resistance, and it never
reads the trained models. See docs/assistant.md.

Without XAI_API_KEY the retrieval still runs and the endpoint answers with the
passages themselves, so the page works in a demo with no key and no credit.
"""
import json
import math
import os
import re
import threading
import requests

CORPUS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assistant_corpus.json')

# Retrieval settings. TOP_K passages go to the model; a passage scoring below
# MIN_SCORE of the best passage for that question is dropped, so an unrelated
# question retrieves little or nothing and the model is told to say it does not
# know instead of being handed noise.
TOP_K = 6
PER_SOURCE = 2          # passages one document may contribute
MIN_SCORE = 0.25        # of the best passage's score, below which a passage is dropped
MIN_COVERAGE = 0.4      # of the question's words the best passage must contain
MAX_QUESTION_CHARS = 1000

SYSTEM_PROMPT = """You are the documentation assistant of the AMR Intelligence Platform, \
a final year project that forecasts antibiotic resistance.

Answer only from the numbered passages in CONTEXT. They are extracts of the \
project's own documents and results.

Rules:
- Every statement you make must be supported by a passage. Cite the passages \
you used as [1], [2] at the end of the sentence they support.
- Never invent a number. If a metric, a file name or a date is not in the \
passages, say that the documents here do not state it.
- If the passages do not answer the question, say so in one sentence and name \
the part of the project that would hold the answer. Do not guess.
- Be direct and brief: a short paragraph, or a short list when the question \
asks for several things. Plain language, no marketing.
- The reader may be an examiner: prefer the project's own wording for its \
models, data and results.

Formatting. The page renders a small subset of Markdown, so use only these:
- **bold** for a name or a verdict, `backticks` for a file, flag or identifier.
- A bullet list (- ) or a numbered list (1. ) when the answer has several parts.
- A table, with its |---| separator row, when you are comparing things across \
the same fields: a model comparison belongs in a table, not in prose.
- A fenced code block for a command or a snippet.
- At most one or two headings (## ), and only in a long answer. No title: the \
page already shows the question above your answer.
Do not use images, links, raw HTML or footnotes: they are shown as plain text."""

_lock = threading.Lock()
_index = None            # the BM25 index, once built


def _load_corpus():
    """The passages written by scripts/build_assistant_corpus.py."""
    with open(CORPUS_PATH, encoding='utf-8') as fh:
        return json.load(fh)


STOP = frozenset("""a an and are as at be been but by can could do does for from had has have how
i if in into is it its may might must no not of on or our shall should so such than that the their
them then there these they this those to was were what when where which who why will with would you
your""".split())

TOKEN = re.compile(r"[a-z0-9_.%-]+")

# Singular words that end in "s" and would otherwise be folded to a stump.
NEVER_FOLD = frozenset("""bias gas lens news series species status basis axis
corpus census campus virus genus bacillus https aws cvs dns tls ssl css rss
previous various serious continuous""".split())
K1, B = 1.5, 0.75          # the usual BM25 constants


def singular(term):
    """A plural folded onto its singular, so a question about "hyperparameters"
    finds a document that writes "hyperparameter", and the other way round.

    Deliberately crude, and that is enough here: the index and the question are
    folded by the same rule, so the two sides always agree even where the fold
    is not real English ("leaves" -> "leave"). A word is left alone when it is
    short, when it ends in "ss", "us" or "is" ("class", "versus", "analysis"),
    when it is one of the singulars below that merely look plural, or when it
    holds a digit, so no metric is ever changed.
    """
    if term in NEVER_FOLD or any(c.isdigit() for c in term):
        return term
    if len(term) > 4 and term.endswith('ies'):
        return term[:-3] + 'y'
    if len(term) > 3 and term.endswith('s') and term[-2:] not in ('ss', 'us', 'is'):
        return term[:-1]
    return term


def tokenize(text):
    """Words BM25 scores on: lower case, no stop words, nothing one character
    long, plurals folded onto singulars. Keeps dots and percent signs, so
    "0.9107", "lightgbm" and "95%" survive as single terms."""
    return [singular(t.strip('.')) for t in TOKEN.findall(text.lower())
            if len(t) > 1 and t not in STOP]


def _build_index():
    """A BM25 index over the passages, built once per process on the first
    question. BM25 beats plain TF-IDF cosine for short questions: it stops a
    word that appears everywhere ("model") from dominating, and it does not
    reward a long passage for merely being long.

    A few hundred passages index in well under a second, so no warm-up runs at
    start-up and a server with no assistant traffic pays nothing."""
    corpus = _load_corpus()
    chunks = corpus['chunks']
    docs, df = [], {}
    for c in chunks:
        # The title counts twice, as a heading does for a reader skimming.
        terms = tokenize(c['title']) * 2 + tokenize(c['text'])
        tf = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1
        docs.append((tf, len(terms)))
        for t in tf:
            df[t] = df.get(t, 0) + 1
    n = len(docs)
    avgdl = sum(length for _, length in docs) / n if n else 0.0
    # Robertson/Sparck Jones idf, floored at zero so a term in nearly every
    # passage can never push a score down.
    idf = {t: max(math.log(1 + (n - d + 0.5) / (d + 0.5)), 0.0) for t, d in df.items()}
    # The weight a word that appears in no passage would carry. A question
    # full of such words ("kubernetes helm chart") can then be recognised as
    # off topic, instead of matching on its one familiar word.
    unseen = math.log(1 + (n + 0.5) / 0.5) if n else 0.0
    return {'docs': docs, 'idf': idf, 'avgdl': avgdl, 'chunks': chunks, 'unseen_idf': unseen,
            'built_at': corpus.get('built_at', 'unknown')}


def _score(ix, terms):
    """For every passage: its BM25 score, and the share of the question it
    covers.

    Coverage is the weight of the question's words that the passage contains,
    over the weight of all of them, rare words counting for more. A word the
    corpus has never seen counts at the highest weight, so a question about
    something this project does not cover scores near zero everywhere and is
    answered with "not in these documents" rather than with its one word that
    happens to appear."""
    avgdl, idf = ix['avgdl'] or 1.0, ix['idf']
    weight = {t: idf.get(t, ix['unseen_idf']) for t in set(terms)}
    total = sum(weight.values()) or 1.0
    scores, coverage = [], []
    for tf, length in ix['docs']:
        s, covered = 0.0, 0.0
        for t, w in weight.items():
            f = tf.get(t)
            if not f:
                continue
            s += w * f * (K1 + 1) / (f + K1 * (1 - B + B * length / avgdl))
            covered += w
        scores.append(s)
        coverage.append(covered / total)
    return scores, coverage


def index():
    """The index, built on first use and kept for the life of the process.
    The lock makes two requests arriving together build it once, not twice."""
    global _index
    if _index is None:
        with _lock:
            if _index is None:
                _index = _build_index()
    return _index


def corpus_status():
    """What the page shows before anything is asked: is the assistant usable,
    and with what. Never returns the API key, only whether one is set."""
    try:
        ix = index()
        sources = {c['source'] for c in ix['chunks']}
        return {'ready': True, 'passages': len(ix['chunks']), 'documents': len(sources),
                'built_at': ix['built_at'], 'model': model_name(),
                'answers_written_by_grok': bool(api_key())}
    except FileNotFoundError:
        return {'ready': False, 'error': 'assistant_corpus.json is missing; build it with '
                                         'python scripts/build_assistant_corpus.py'}


def api_key():
    return (os.environ.get('XAI_API_KEY') or '').strip()


def model_name():
    return os.environ.get('XAI_MODEL', 'grok-4.3').strip() or 'grok-4.3'


def base_url():
    return os.environ.get('XAI_BASE_URL', 'https://api.x.ai/v1').rstrip('/')


def provider():
    """The name to show the reader. The variables keep the XAI_ prefix for
    compatibility, but the endpoint may be any OpenAI-compatible one, and an
    error that says 'Grok' when the server is calling Groq wastes the reader's
    time (docs/assistant.md 8)."""
    host = base_url().split('//')[-1].split('/')[0].lower()
    if 'groq.com' in host:
        return 'Groq'
    if 'x.ai' in host:
        return 'Grok (xAI)'
    return host or 'The API'


def _api_message(response):
    """What the provider said went wrong, if it said anything readable.

    Only the message: a provider's error body never carries the key, but this
    keeps it to the one field that explains the failure."""
    try:
        error = response.json().get('error')
    except ValueError:
        return ''
    if isinstance(error, dict):
        error = error.get('message')
    return f'The API said: {error}' if isinstance(error, str) and error else ''


def clean_question(raw):
    """The question as asked, with control characters and runs of whitespace
    removed. Returns '' when there is nothing to answer."""
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', ' ', str(raw or ''))
    return re.sub(r'\s+', ' ', text).strip()[:MAX_QUESTION_CHARS]


def retrieve(question, top_k=TOP_K):
    """The passages that match the question best, highest score first.

    Each score is the passage's BM25 score divided by the best score for the
    question, so it reads as a share of the best match and MIN_SCORE means the
    same for a one-word question and a long one. An empty list means the
    documents do not cover the question.
    """
    ix = index()
    terms = tokenize(question)
    if not terms:
        return []
    scores, coverage = _score(ix, terms)
    best = max(scores) if scores else 0.0
    # Nothing matched at all, or the closest passage answers too little of the
    # question to be worth sending to the model as evidence.
    if best <= 0 or max(coverage) < MIN_COVERAGE:
        return []
    chunks = ix['chunks']
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    # At most PER_SOURCE passages from one document, so a long document cannot
    # fill every slot and crowd out the file that actually holds the answer.
    kept, per_source = [], {}
    for i in order:
        relative = scores[i] / best
        if relative < MIN_SCORE:
            break
        source = chunks[i]['source']
        if per_source.get(source, 0) >= PER_SOURCE:
            continue
        per_source[source] = per_source.get(source, 0) + 1
        kept.append({'source': source, 'title': chunks[i]['title'],
                     'text': chunks[i]['text'], 'score': round(relative, 4)})
        if len(kept) == top_k:
            break
    return kept


def _context_block(passages):
    return '\n\n'.join(
        f"[{n}] {p['title']}  (source: {p['source']})\n{p['text']}"
        for n, p in enumerate(passages, 1))


def _passages_as_answer(passages):
    """The answer when no API key is set: the passages themselves, so the page
    still answers from the project's documents without calling anyone."""
    if not passages:
        return ('The project documents do not contain anything close to that question. '
                'Try naming a model, a dataset or a page of the site.')
    lines = ['No API key is set on this server, so this answer is the matching '
             'documentation itself, not a written reply.']
    for n, p in enumerate(passages, 1):
        # Markdown, because the page renders it (web/src/components/AnswerText.tsx).
        # The passage is passed through rather than quoted in a code block: it
        # is Markdown already, written in one of this project's documents, so
        # rendering it is what makes it readable. Only its heading is added.
        lines.append(f"\n**[{n}] {p['title']}** — `{p['source']}`\n\n"
                     f"{_balanced(p['text'][:600])}")
    return '\n'.join(lines)


def _balanced(text):
    """A passage cut at 600 characters can end inside a fenced code block,
    which would swallow everything the page renders after it."""
    return text + '\n```' if text.count('```') % 2 else text


def _call_grok(question, passages, timeout=45):
    """Grok's answer for this question and these passages.

    Raises AssistantError with a message fit to show on the page. The API key
    is never part of that message."""
    payload = {
        'model': model_name(),
        'temperature': 0.2,
        'max_tokens': 800,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': f"CONTEXT\n{_context_block(passages)}\n\n"
                                        f"QUESTION\n{question}"},
        ],
    }
    try:
        r = requests.post(f'{base_url()}/chat/completions', json=payload, timeout=timeout,
                          headers={'Authorization': f'Bearer {api_key()}',
                                   'Content-Type': 'application/json'})
    except requests.Timeout:
        raise AssistantError(f'{provider()} did not answer within {timeout} seconds. '
                             'Try again.', 504)
    except requests.RequestException:
        raise AssistantError(f'Could not reach the {provider()} API. Check the server\'s '
                             'internet connection.', 502)
    if r.status_code == 401:
        raise AssistantError(f'{provider()} refused the API key (401). Check XAI_API_KEY '
                             'on the server.', 502)
    if r.status_code == 404:
        # Every OpenAI-compatible provider answers 404 when the model id is not
        # one it serves, which is what happens when a model is retired: the key
        # is fine, the name is not. Say so, because "HTTP 404" sends the reader
        # looking for a broken URL.
        raise AssistantError(
            f'{provider()} does not serve the model `{model_name()}` (404). '
            'It has probably been retired. Set XAI_MODEL to one the key can use: '
            'python scripts/check_assistant_key.py lists them. '
            f'{_api_message(r)}'.strip(), 502)
    if r.status_code in (402, 429):
        raise AssistantError(f'The {provider()} account is out of quota or rate limited '
                             f'(HTTP {r.status_code}). The passages below are still the '
                             'documentation this question matched.', 503)
    if r.status_code >= 400:
        raise AssistantError(f'{provider()} returned HTTP {r.status_code}. '
                             f'{_api_message(r)}'.strip(), 502)
    try:
        text = r.json()['choices'][0]['message']['content'].strip()
    except (ValueError, KeyError, IndexError):
        raise AssistantError(f'{provider()} returned an answer this server could not read.',
                             502)
    if not text:
        raise AssistantError(f'{provider()} returned an empty answer. Try rephrasing the '
                             'question.', 502)
    return text


class AssistantError(Exception):
    """A failure with a message for the page and an HTTP status for the API."""

    def __init__(self, message, status=502):
        super().__init__(message)
        self.message = message
        self.status = status


def ask(question, top_k=TOP_K):
    """Answer a question about this project.

    Returns {'answer', 'sources', 'written_by', 'model'}; `sources` is what was
    retrieved, so the page can show what the answer rests on. Raises
    AssistantError when Grok is configured but cannot be used."""
    passages = retrieve(question, top_k=top_k)
    sources = [{'n': n, 'source': p['source'], 'title': p['title'], 'score': p['score'],
                'excerpt': p['text'][:400]} for n, p in enumerate(passages, 1)]
    if not api_key():
        return {'answer': _passages_as_answer(passages), 'sources': sources,
                'written_by': 'retrieval only (no XAI_API_KEY set)', 'model': None}
    if not passages:
        # Nothing to ground an answer in: say so without spending a request.
        return {'answer': 'Nothing in the project documents matches that question. Ask about a '
                          'model, the data, the evaluation, the API or a page of the site.',
                'sources': [], 'written_by': 'retrieval only (no matching passage)',
                'model': None}
    return {'answer': _call_grok(question, passages), 'sources': sources,
            'written_by': f'{provider()}, from the passages above', 'model': model_name()}
