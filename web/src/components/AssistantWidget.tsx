/* The project assistant as a floating panel, available on every page.

   Closed, it is a single button in the bottom-right corner. Open, it is a
   panel with a cross in its header; on a phone the panel fills the screen,
   because a 380 px card on a 360 px screen is unusable. Escape closes it, and
   whether it was open is remembered between pages (sessionStorage, so a fresh
   visit starts closed and nobody meets a chat panel they did not ask for).

   It is NOT one of the project's models and says so in its own header: it
   answers questions about the project from the project's documents and cannot
   predict resistance. The full page at /assistant is the same conversation
   with room for the passages; the widget hides itself there. */
import { useEffect, useRef, useState } from 'react';
import { Link, useLocation } from 'react-router';
import { TurnCard } from './AssistantTurns';
import { SUGGESTIONS_COMPACT, statusLine, useAssistant } from '../lib/assistant';

const OPEN_KEY = 'amr.assistant.open';

export default function AssistantWidget() {
  const { pathname } = useLocation();
  const [open, setOpen] = useState(() => {
    try {
      return sessionStorage.getItem(OPEN_KEY) === '1';
    } catch {
      return false;                         /* private mode, or storage disabled */
    }
  });
  const [question, setQuestion] = useState('');
  const { status, turns, busy, send } = useAssistant();
  const bottom = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const panel = useRef<HTMLDivElement>(null);

  useEffect(() => {
    try {
      sessionStorage.setItem(OPEN_KEY, open ? '1' : '0');
    } catch { /* nothing to remember it with; the panel still works */ }
  }, [open]);

  /* Escape closes, from anywhere inside the panel. */
  useEffect(() => {
    if (!open) return;
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') setOpen(false);
    }
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open]);

  useEffect(() => {
    if (open) input.current?.focus();
  }, [open]);

  useEffect(() => {
    if (open) bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [turns, busy, open]);

  /* The full page is the same conversation with more room: one at a time. */
  if (pathname === '/assistant') return null;

  if (!open) {
    return (
      <button className="assistant-launcher" onClick={() => setOpen(true)}
              aria-label="Open the project assistant"
              title="Ask about this project">
        <i className="bi bi-chat-dots" aria-hidden="true"></i>
        <span className="assistant-launcher-text">Ask about this project</span>
      </button>
    );
  }

  return (
    <div className="assistant-panel" ref={panel} role="dialog" aria-modal="false"
         aria-label="Project assistant">
      <div className="assistant-panel-header">
        <div className="min-w-0">
          <div className="d-flex align-items-center gap-2">
            <i className="bi bi-chat-dots" aria-hidden="true"></i>
            <span className="fw-semibold text-truncate">Project Assistant</span>
            <span className="badge bg-secondary badge-xs flex-shrink-0">DOCUMENTATION</span>
          </div>
          <div className="assistant-panel-sub">
            Not a model: it reads this project's documents
          </div>
        </div>
        <div className="d-flex align-items-center gap-1 flex-shrink-0">
          <Link to="/assistant" className="btn btn-sm btn-link assistant-panel-expand"
                title="Open the full page" aria-label="Open the assistant's full page">
            <i className="bi bi-arrows-angle-expand" aria-hidden="true"></i>
          </Link>
          <button className="btn-close" onClick={() => setOpen(false)}
                  aria-label="Close the project assistant"></button>
        </div>
      </div>

      <div className="assistant-panel-body">
        {status && !status.ready && (
          <div className="alert alert-warning small" role="alert">
            The assistant has no documents to answer from.{' '}
            {status.error || 'Build them with python scripts/build_assistant_corpus.py.'}
          </div>
        )}

        {turns.length === 0 && (
          <>
            <p className="small text-body-secondary">
              Ask about the models, the data, the evaluation or the API. Answers come
              only from this repository's documents, with the passages shown under
              each one. For a prediction use{' '}
              <Link to="/forecast">AMR Forecasting</Link> or{' '}
              <Link to="/predict">Resistance Prediction</Link>.
            </p>
            <div className="d-grid gap-2">
              {SUGGESTIONS_COMPACT.map(s => (
                <button key={s} className="btn btn-sm btn-outline-primary text-start assistant-suggestion"
                        onClick={() => send(s)} disabled={busy}>
                  {s}
                </button>
              ))}
            </div>
          </>
        )}

        {turns.map((turn, i) => <TurnCard key={i} turn={turn} compact />)}
        <div ref={bottom}></div>
      </div>

      <form className="assistant-panel-footer"
            onSubmit={e => { e.preventDefault(); send(question); setQuestion(''); }}>
        <div className="input-group input-group-sm">
          <input className="form-control" value={question} maxLength={1000} ref={input}
                 placeholder="Ask about this project..."
                 aria-label="Your question about this project"
                 onChange={e => setQuestion(e.target.value)} disabled={busy} />
          <button className="btn btn-primary" type="submit"
                  disabled={busy || !question.trim()} aria-label="Send the question">
            <i className="bi bi-send" aria-hidden="true"></i>
          </button>
        </div>
        {status?.ready && (
          <div className="assistant-panel-status" title={statusLine(status)}>
            {status.passages} passages · {status.answers_written_by_grok
              ? status.model : 'no API key: passages only'}
          </div>
        )}
      </form>
    </div>
  );
}
