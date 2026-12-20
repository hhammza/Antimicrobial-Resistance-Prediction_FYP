"""Build the passages the project assistant answers from.

    python scripts/build_assistant_corpus.py

Reads this project's own documents and results, splits them into passages and
writes them to backend/api/assistant_corpus.json, which the backend loads at
runtime (backend/api/assistant.py).

Why a file inside backend/: the deployed image is the backend only
(.dockerignore keeps docs/, notebooks/ and experiments/ out), so the passages
have to travel with it. Run this script again whenever the documents change,
and commit the result.

Nothing here calls an API or a model: it is text splitting only.
"""
import csv
import json
import os
import re
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'backend', 'api', 'assistant_corpus.json')

# Every markdown document that describes the project. A folder means every
# .md file inside it, top level first.
MARKDOWN = [
    'README.md',
    'CHANGES.md',
    'docs',
    'docs/report',
    'notebooks/README.md',
    'amrpredict-lib/README.md',
    'amrpredict-lib/docs',
    'web/README.md',
]

# Results worth answering from directly, so "which model is best" is answered
# with the measured numbers and not with prose about them.
TABLES = [
    ('experiments/results/forecast_comparison/complete/comparison.csv',
     'Model comparison on the complete data (notebook 07)'),
    ('experiments/results/forecast_comparison/complete/transfer_learning.csv',
     'Transfer learning on laboratory rows (notebook 07)'),
    ('experiments/results/forecast_comparison/complete_tuned/comparison.csv',
     'Model comparison after tuning (notebook 08)'),
]

JSON_FACTS = [
    ('backend/trained_models/lgbm_metrics.json', 'Served forecasting model: measured scores'),
    ('backend/trained_models/kmer_metrics.json', 'Served k-mer model: measured scores'),
    ('experiments/results/forecast_comparison/complete/summary.json',
     'Model comparison run: settings and headline numbers'),
    ('experiments/results/forecast_comparison/complete_tuned/summary.json',
     'Tuning run: settings and headline numbers'),
]

MAX_CHARS = 1400          # a passage the model can read quickly
OVERLAP = 180             # carried into the next passage so a split sentence survives
MIN_CHARS = 80            # shorter than this is a heading with nothing under it


def markdown_files(entry):
    path = os.path.join(ROOT, entry)
    if os.path.isfile(path):
        return [entry]
    if os.path.isdir(path):
        return sorted(f'{entry}/{n}' for n in os.listdir(path) if n.endswith('.md'))
    return []


def strip_noise(text):
    """Markdown the assistant does not need: images, HTML comments, badges and
    code fences kept as plain text."""
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    text = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', text)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\1', text)   # keep the words, drop the URL
    text = re.sub(r'```[a-zA-Z0-9]*\n', '', text)
    return text.replace('```', '').replace('\r', '')


def split_by_heading(rel_path, text):
    """(title, body) per markdown section, the title being the heading path,
    e.g. "models.md > The served forecaster > Why LightGBM"."""
    name = os.path.basename(rel_path)
    sections, trail, buf, current = [], {}, [], name
    for line in text.split('\n'):
        m = re.match(r'^(#{1,4})\s+(.*)', line)
        if m:
            if buf:
                sections.append((current, '\n'.join(buf).strip()))
                buf = []
            level, heading = len(m.group(1)), m.group(2).strip()
            trail[level] = heading
            for deeper in [k for k in trail if k > level]:
                trail.pop(deeper)
            current = ' > '.join([name] + [trail[k] for k in sorted(trail)])
        else:
            buf.append(line)
    if buf:
        sections.append((current, '\n'.join(buf).strip()))
    return [(t, b) for t, b in sections if len(b) >= MIN_CHARS]


def split_long(title, body):
    """A long section as several passages, each carrying the same title."""
    if len(body) <= MAX_CHARS:
        return [(title, body)]
    out, start = [], 0
    while start < len(body):
        end = start + MAX_CHARS
        if end < len(body):                      # cut at a blank line or a space
            window = body.rfind('\n\n', start + MAX_CHARS // 2, end)
            if window == -1:
                window = body.rfind(' ', start + MAX_CHARS // 2, end)
            if window != -1:
                end = window
        piece = body[start:end].strip()
        if len(piece) >= MIN_CHARS:
            out.append((f'{title} (part {len(out) + 1})' if start else title, piece))
        start = max(end - OVERLAP, end)
    return out


def table_lead(head, body):
    """One plain sentence saying what a comparison table says, so a question
    asked in ordinary words -- "which model is best", "how much better than the
    served model" -- matches the measured table and not only prose about it.
    A table of numbers shares almost no words with such a question.

    Every word of it is read from the table, so it cannot go stale: rerun the
    notebook, rebuild the corpus, and the sentence follows the new numbers.
    Returns nothing for a table with no "lab AUC" column.
    """
    if 'lab AUC' not in head:
        return ''
    col = head.index('lab AUC')
    ranked = sorted(((float(r[col]), r[0]) for r in body if len(r) > col and r[col]),
                    reverse=True)
    if not ranked:
        return ''
    best_auc, best = ranked[0]
    out = [f'Ranked best to worst by lab AUC, the AUC on the laboratory-measured '
           f'test rows. The best model in this table is {best}, lab AUC {best_auc:.4f}.']
    # Named without any claim about deployment: in notebook 08's table this row
    # is the *retuned* LightGBM, while the model the website serves is notebook
    # 07's untuned one, a row of the same table's "lab AUC before tuning".
    lgbm = [(a, n) for a, n in ranked if n.strip().lower() == 'lightgbm']
    if lgbm and lgbm[0][1] != best:
        auc = lgbm[0][0]
        out.append(f'LightGBM, the project\'s own algorithm, has lab AUC {auc:.4f} '
                   f'in this table, {best_auc - auc:.4f} behind {best}.')
    return ' '.join(out) + '\n\n'


def render(head, body):
    """Rows as a markdown table."""
    return '\n'.join([' | '.join(head), ' | '.join('---' for _ in head)]
                     + [' | '.join(r) for r in body])


def column_groups(head, body):
    """A table whose columns do not fit in one passage, split into groups of
    columns that do. Every group keeps column 0, the model name, so each one
    can be read on its own.

    This matters for ranking, not for reading. BM25 divides a passage's score
    by its length against the average, and the comparison table is four times
    the average passage: whole, it loses to prose that merely mentions the
    models. Split, each part competes fairly.
    """
    if len(render(head, body)) <= MAX_CHARS:
        return [(head, body)]
    widths = [max(len(r[i]) for r in [head] + body) + 3 for i in range(len(head))]
    groups, start = [], 1
    while start < len(head):
        stop, used = start, widths[0]
        while stop < len(head) and (stop == start or used + widths[stop] < MAX_CHARS / (len(body) + 2)):
            used += widths[stop]
            stop += 1
        keep = [0] + list(range(start, stop))
        groups.append(([head[i] for i in keep], [[r[i] for i in keep] for r in body]))
        start = stop
    return groups


def table_passage(rel_path, title):
    """A CSV of results as a small markdown table the model can read, split by
    columns when it is too wide for one passage."""
    path = os.path.join(ROOT, rel_path)
    if not os.path.isfile(path):
        return []
    with open(path, encoding='utf-8', newline='') as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return []
    head, body = rows[0], rows[1:]
    lead = table_lead(head, body)
    groups = column_groups(head, body)
    out = []
    for i, (h, b) in enumerate(groups, 1):
        part = f' (columns {i} of {len(groups)})' if len(groups) > 1 else ''
        out.append((title + part,
                    f'{title}{part}, from {rel_path}.\n\n{lead}{render(h, b)}'))
    return out


def flatten(obj, prefix=''):
    """Nested JSON as "a.b.c: value" lines, numbers rounded for reading."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += flatten(v, f'{prefix}.{k}' if prefix else str(k))
    elif isinstance(obj, list):
        if all(not isinstance(v, (dict, list)) for v in obj):
            out.append(f'{prefix}: {", ".join(str(v) for v in obj[:40])}')
        else:
            for i, v in enumerate(obj[:40]):
                out += flatten(v, f'{prefix}[{i}]')
    else:
        value = round(obj, 4) if isinstance(obj, float) else obj
        out.append(f'{prefix}: {value}')
    return out


def json_passage(rel_path, title):
    path = os.path.join(ROOT, rel_path)
    if not os.path.isfile(path):
        return []
    with open(path, encoding='utf-8') as fh:
        try:
            data = json.load(fh)
        except ValueError:
            return []
    lines = flatten(data)
    return split_long(title, f'{title}, from {rel_path}:\n' + '\n'.join(lines))


def build():
    chunks, skipped = [], []
    for entry in MARKDOWN:
        for rel in markdown_files(entry):
            path = os.path.join(ROOT, rel)
            if not os.path.isfile(path):
                skipped.append(rel)
                continue
            with open(path, encoding='utf-8') as fh:
                text = strip_noise(fh.read())
            for title, body in split_by_heading(rel, text):
                for t, b in split_long(title, body):
                    chunks.append({'source': rel, 'title': t, 'text': b})
    # Results are optional: a run that has not finished yet is simply skipped,
    # so the corpus can be rebuilt at any time.
    for rel, title in TABLES + JSON_FACTS:
        if not os.path.isfile(os.path.join(ROOT, rel)):
            skipped.append(rel)
            continue
        maker = table_passage if rel.endswith('.csv') else json_passage
        for t, b in maker(rel, title):
            chunks.append({'source': rel, 'title': t, 'text': b})
    for i, c in enumerate(chunks):
        c['id'] = i
    return chunks, skipped


def main():
    chunks, skipped = build()
    if not chunks:
        print('nothing to index: no document was found', file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump({'built_at': date.today().isoformat(),
                   'documents': sorted({c['source'] for c in chunks}),
                   'chunks': chunks}, fh, ensure_ascii=False, indent=1)
    size = os.path.getsize(OUT) / 1024
    print(f'{len(chunks)} passages from {len({c["source"] for c in chunks})} documents '
          f'-> backend/api/assistant_corpus.json ({size:.0f} KB)')
    if skipped:
        print('not found (skipped):', ', '.join(sorted(set(skipped))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
