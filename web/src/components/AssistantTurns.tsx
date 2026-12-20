/* The parts of the assistant's conversation that look the same in the floating
   widget and on the full page: a turn (question, answer, the passages it came
   from) and the collapsible source list. lib/assistant.ts holds the state. */
import { useState } from 'react';
import AnswerText from './AnswerText';
import type { Source, Turn } from '../lib/assistant';

export function SourceList({ sources, compact = false }:
                           { sources: Source[]; compact?: boolean }) {
  const [open, setOpen] = useState(false);
  if (!sources.length) return null;
  return (
    <div className={compact ? 'mt-2' : 'mt-3'}>
      <button className="btn btn-sm btn-outline-secondary" onClick={() => setOpen(!open)}
              aria-expanded={open}>
        <i className={'bi me-1 ' + (open ? 'bi-chevron-down' : 'bi-chevron-right')}></i>
        {sources.length} source{sources.length > 1 ? 's' : ''}
        {compact ? '' : " from the project's documents"}
      </button>
      {open && (
        <ol className="list-group list-group-numbered mt-2">
          {sources.map(s => (
            <li key={s.n} className="list-group-item">
              <div className="d-flex justify-content-between align-items-start gap-2">
                <div className="min-w-0">
                  <div className="fw-semibold">{s.title}</div>
                  <code className="small text-break">{s.source}</code>
                </div>
                <span className="badge bg-secondary flex-shrink-0"
                      title="how well this passage matched">
                  {Math.round(s.score * 100)}%
                </span>
              </div>
              <p className="small text-body-secondary mt-2 mb-0"
                 style={{ whiteSpace: 'pre-wrap' }}>
                {s.excerpt}
              </p>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

export function TurnCard({ turn, compact = false }: { turn: Turn; compact?: boolean }) {
  return (
    <div className={'card ' + (compact ? 'mb-2' : 'mb-3')}>
      <div className="card-header d-flex align-items-start gap-2">
        <i className="bi bi-person-circle mt-1 flex-shrink-0"></i>
        <span className="fw-semibold text-break">{turn.question}</span>
      </div>
      <div className="card-body">
        {turn.answer && (
          <>
            <AnswerText text={turn.answer.answer} sources={turn.answer.sources}
                        compact={compact} />
            <SourceList sources={turn.answer.sources} compact={compact} />
            <p className="small text-body-secondary mt-3 mb-0">
              <i className="bi bi-robot me-1"></i>{turn.answer.written_by}
            </p>
          </>
        )}
        {turn.error && (
          <>
            <div className="alert alert-danger mb-0" role="alert">{turn.error}</div>
            {turn.sources && <SourceList sources={turn.sources} compact={compact} />}
          </>
        )}
        {!turn.answer && !turn.error && (
          <div className="d-flex align-items-center gap-2 text-body-secondary">
            <span className="spinner-border spinner-border-sm" role="status"
                  aria-hidden="true"></span>
            Searching the documents and writing an answer...
          </div>
        )}
      </div>
    </div>
  );
}
