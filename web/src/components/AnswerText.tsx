/* The assistant's answer, formatted.

   The model writes Markdown, and until now the page showed it as literal text:
   "**LightGBM**" with the stars, "- " before every bullet, a table as a row of
   pipes. This renders the small part of Markdown the system prompt asks for:
   headings, bullet and numbered lists, fenced code, tables, bold, italic,
   inline code, and the [1] citations that point at the passages underneath.

   Everything is built as React elements. Nothing here ever reaches
   dangerouslySetInnerHTML, so a model that writes <script> or an onerror
   attribute produces visible text and nothing else: the answer is untrusted
   input and is treated as such. Markdown the prompt does not ask for (images,
   raw HTML, footnotes) is shown as the plain text it is, never interpreted. */
import type { ReactNode } from 'react';
import type { Source } from '../lib/assistant';

/* ---- inline: **bold**, *italic*, `code`, [1] ------------------------ */

/* Citations come in two shapes. gpt-oss writes them with full-width CJK
   brackets (【4】), other models with ASCII ([4]); both mean the same passage, and
   a bracket that is not matched here is shown as the literal character it is. */
const INLINE = /(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`]+`|\[\d+\]|【\d+】)/g;
const CITE = /^[[【](\d+)[\]】]$/;

function Citation({ n, sources }: { n: number; sources: Source[] }) {
  const source = sources.find(s => s.n === n);
  /* A number with no passage behind it is the model's slip, not a link. */
  if (!source) return <span className="answer-cite answer-cite-dead">[{n}]</span>;
  return (
    <sup className="answer-cite" title={`${source.title} — ${source.source}`}>
      [{n}]
    </sup>
  );
}

function inline(text: string, sources: Source[], key: string): ReactNode[] {
  return text.split(INLINE).filter(Boolean).map((part, i) => {
    const k = `${key}-${i}`;
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={k}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return <code key={k}>{part.slice(1, -1)}</code>;
    }
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
      return <em key={k}>{part.slice(1, -1)}</em>;
    }
    const cite = CITE.exec(part);
    if (cite) return <Citation key={k} n={Number(cite[1])} sources={sources} />;
    return <span key={k}>{part}</span>;
  });
}

/* ---- blocks --------------------------------------------------------- */

type Block =
  | { kind: 'p'; lines: string[]; hard: boolean[] }
  | { kind: 'h'; level: number; text: string }
  | { kind: 'ul'; items: string[] }
  | { kind: 'ol'; items: string[] }
  | { kind: 'code'; lines: string[]; lang: string }
  | { kind: 'table'; head: string[]; rows: string[][] };

const BULLET = /^\s*[-*+]\s+(.*)$/;
const NUMBER = /^\s*\d+[.)]\s+(.*)$/;
const HEADING = /^(#{1,6})\s+(.*)$/;
const FENCE = /^\s*```(\w*)\s*$/;
const ROW = /^\s*\|(.+)\|\s*$/;
/* |---|:--:|---| and friends: the line that makes the row above a header. */
const RULE = /^\s*\|[\s:|-]+\|\s*$/;

function cells(line: string): string[] {
  return line.replace(/^\s*\|/, '').replace(/\|\s*$/, '').split('|').map(c => c.trim());
}

export function parseBlocks(text: string): Block[] {
  const lines = text.replace(/\r\n/g, '\n').split('\n');
  const blocks: Block[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (!line.trim()) { i += 1; continue; }

    const fence = FENCE.exec(line);
    if (fence) {
      const body: string[] = [];
      i += 1;
      while (i < lines.length && !FENCE.test(lines[i])) { body.push(lines[i]); i += 1; }
      i += 1;                                   /* the closing fence, if any */
      blocks.push({ kind: 'code', lines: body, lang: fence[1] });
      continue;
    }

    const heading = HEADING.exec(line);
    if (heading) {
      blocks.push({ kind: 'h', level: heading[1].length, text: heading[2] });
      i += 1;
      continue;
    }

    /* A table needs its |---| rule, so a lone pipe in a sentence is prose. */
    if (ROW.test(line) && i + 1 < lines.length && RULE.test(lines[i + 1])) {
      const head = cells(line);
      const rows: string[][] = [];
      i += 2;
      while (i < lines.length && ROW.test(lines[i])) { rows.push(cells(lines[i])); i += 1; }
      blocks.push({ kind: 'table', head, rows });
      continue;
    }

    if (BULLET.test(line) || NUMBER.test(line)) {
      const ordered = !BULLET.test(line);
      const items: string[] = [];
      while (i < lines.length) {
        const m = ordered ? NUMBER.exec(lines[i]) : BULLET.exec(lines[i]);
        if (!m) break;
        items.push(m[1]);
        i += 1;
        /* A wrapped item continues on an indented line with no marker. */
        while (i < lines.length && /^\s{2,}\S/.test(lines[i])
               && !BULLET.test(lines[i]) && !NUMBER.test(lines[i])) {
          items[items.length - 1] += ' ' + lines[i].trim();
          i += 1;
        }
      }
      blocks.push({ kind: ordered ? 'ol' : 'ul', items });
      continue;
    }

    const para: string[] = [];
    const hard: boolean[] = [];
    while (i < lines.length && lines[i].trim() && !HEADING.test(lines[i])
           && !BULLET.test(lines[i]) && !NUMBER.test(lines[i]) && !FENCE.test(lines[i])
           && !(ROW.test(lines[i]) && i + 1 < lines.length && RULE.test(lines[i + 1]))) {
      para.push(lines[i].trim());
      hard.push(/ {2,}$/.test(lines[i]));      /* Markdown's hard line break */
      i += 1;
    }
    blocks.push({ kind: 'p', lines: para, hard });
  }

  return blocks;
}

/* ---- the component -------------------------------------------------- */

export default function AnswerText({ text, sources = [], compact = false }:
                                   { text: string; sources?: Source[]; compact?: boolean }) {
  const blocks = parseBlocks(text);

  return (
    <div className={'answer-body' + (compact ? ' answer-body-compact' : '')}>
      {blocks.map((b, i) => {
        const key = `b${i}`;
        if (b.kind === 'h') {
          /* The answer sits inside a card, so its headings stay small: an
             answer never outranks the card's own title. */
          const Tag = (b.level <= 2 ? 'h5' : 'h6') as 'h5' | 'h6';
          return <Tag key={key} className="answer-heading">{inline(b.text, sources, key)}</Tag>;
        }
        if (b.kind === 'ul') {
          return (
            <ul key={key} className="answer-list">
              {b.items.map((it, j) => <li key={j}>{inline(it, sources, `${key}-${j}`)}</li>)}
            </ul>
          );
        }
        if (b.kind === 'ol') {
          return (
            <ol key={key} className="answer-list">
              {b.items.map((it, j) => <li key={j}>{inline(it, sources, `${key}-${j}`)}</li>)}
            </ol>
          );
        }
        if (b.kind === 'code') {
          return (
            <pre key={key} className="answer-code"><code>{b.lines.join('\n')}</code></pre>
          );
        }
        if (b.kind === 'table') {
          return (
            <div key={key} className="table-responsive">
              <table className="table table-sm answer-table">
                <thead>
                  <tr>{b.head.map((h, j) => <th key={j}>{inline(h, sources, `${key}-h${j}`)}</th>)}</tr>
                </thead>
                <tbody>
                  {b.rows.map((r, j) => (
                    <tr key={j}>
                      {r.map((c, k) => <td key={k}>{inline(c, sources, `${key}-${j}-${k}`)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        /* Markdown's hard break: a line ending in two spaces stays a line.
           The served model writes its "**Label:** value" rows that way. */
        return (
          <p key={key} className="answer-p">
            {b.lines.map((line, j) => (
              <span key={j}>
                {inline(line.replace(/\s+$/, ''), sources, `${key}-${j}`)}
                {j < b.lines.length - 1 && (b.hard[j] ? <br /> : ' ')}
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}
