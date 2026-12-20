/* Project assistant: ask a question about this project and read the answer
   next to the documents it came from (backend/api/assistant.py, /api/ask/).

   It is deliberately not presented as one of the models: it answers questions
   ABOUT the project from the project's own documents, and never predicts
   resistance. The banner and the badge say so on the page itself, so nobody
   reading an answer mistakes it for a model's output. */
import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import BioIcon from '../components/BioIcon';
import HeaderScene from '../components/HeaderScene';
import { apiGet, apiPost, errorText, ApiError } from '../lib/api';
import { useTitle } from '../lib/pageEffects';

interface Source {
  n: number;
  source: string;
  title: string;
  score: number;
  excerpt: string;
}

interface Answer {
  answer: string;
  sources: Source[];
  written_by: string;
  model: string | null;
  question: string;
}

interface Status {
  ready: boolean;
  passages?: number;
  documents?: number;
  built_at?: string;
  model?: string;
  answers_written_by_grok?: boolean;
  error?: string;
}

interface Turn {
  question: string;
  answer?: Answer;
  error?: string;
  sources?: Source[];
}

/* Grok writes a few hundred words over a slow free-tier connection; the
   backend's own timeout for the call is 45 s, so the page waits a little
   longer before giving up on it. */
const ASK_TIMEOUT_S = 60;

const SUGGESTIONS = [
  'Which model is served in the backend, and why that one?',
  'How was the BV-BRC data cleaned?',
  'What does the timeline page show?',
  'How were the models evaluated?',
  'What is in the Python library?',
];

function SourceList({ sources }: { sources: Source[] }) {
  const [open, setOpen] = useState(false);
  if (!sources.length) return null;
  return (
    <div className="mt-3">
      <button className="btn btn-sm btn-outline-secondary" onClick={() => setOpen(!open)}
              aria-expanded={open}>
        <i className={'bi me-1 ' + (open ? 'bi-chevron-down' : 'bi-chevron-right')}></i>
        {sources.length} source{sources.length > 1 ? 's' : ''} from the project's documents
      </button>
      {open && (
        <ol className="list-group list-group-numbered mt-2">
          {sources.map(s => (
            <li key={s.n} className="list-group-item">
              <div className="d-flex justify-content-between align-items-start gap-2">
                <div>
                  <div className="fw-semibold">{s.title}</div>
                  <code className="small">{s.source}</code>
                </div>
                <span className="badge bg-secondary" title="how well this passage matched">
                  {Math.round(s.score * 100)}%
                </span>
              </div>
              <p className="small text-body-secondary mt-2 mb-0" style={{ whiteSpace: 'pre-wrap' }}>
                {s.excerpt}
              </p>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

export default function Assistant() {
  useTitle('Project Assistant');
  const [status, setStatus] = useState<Status | null>(null);
  const [question, setQuestion] = useState('');
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    apiGet<Status>('ask/').then(setStatus).catch(() => setStatus({ ready: false }));
  }, []);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [turns, busy]);

  async function send(text: string) {
    const asked = text.trim();
    if (!asked || busy) return;
    setQuestion('');
    setBusy(true);
    setTurns(t => [...t, { question: asked }]);
    try {
      const answer = await apiPost<Answer>('ask/', { question: asked },
                                           { timeoutS: ASK_TIMEOUT_S });
      setTurns(t => t.map((turn, i) => (i === t.length - 1 ? { ...turn, answer } : turn)));
    } catch (e) {
      /* The backend sends the retrieved passages even when Grok fails, so the
         page can still show what the question matched. */
      const body = e instanceof ApiError ? (e.body as { sources?: Source[] } | undefined) : undefined;
      const sources = body?.sources;
      const message = errorText(e);
      setTurns(t => t.map((turn, i) => (i === t.length - 1
        ? { ...turn, error: message, sources } : turn)));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
    <div className="page-header">
      <HeaderScene kind="terminal" />
      <div className="container-xl">
        <nav aria-label="breadcrumb"><ol className="breadcrumb breadcrumb-custom">
          <li className="breadcrumb-item"><Link to="/">Dashboard</Link></li>
          <li className="breadcrumb-item active">Project Assistant</li>
        </ol></nav>
        <div className="d-flex align-items-center gap-3">
          <div className="page-header-icon"><BioIcon icon="bi-chat-dots" live /></div>
          <div>
            <h1 className="page-title">
              Project Assistant <span className="badge bg-secondary ms-1 badge-xs">DOCUMENTATION</span>
            </h1>
            <p className="page-subtitle">
              Ask about this project and read the answer beside the documents it came from
            </p>
          </div>
        </div>
      </div>
    </div>

    <div className="container-xl py-4">

      <div className="alert alert-secondary d-flex gap-2" role="note">
        <i className="bi bi-info-circle mt-1"></i>
        <div>
          <strong>This is not one of the project's models.</strong> It searches the
          project's own documents and results, then has Grok write an answer from only
          what it found, with the passages shown underneath. It cannot predict
          resistance: for that use{' '}
          <Link to="/forecast">AMR Forecasting</Link> or <Link to="/predict">Resistance
          Prediction</Link>, which are the trained models.
        </div>
      </div>

      {status && !status.ready && (
        <div className="alert alert-warning" role="alert">
          The assistant has no documents to answer from.{' '}
          {status.error || 'Build them with python scripts/build_assistant_corpus.py.'}
        </div>
      )}

      {status?.ready && (
        <p className="small text-body-secondary">
          Searching {status.passages} passages from {status.documents} documents
          {status.built_at ? `, indexed ${status.built_at}` : ''}.{' '}
          {status.answers_written_by_grok
            ? <>Answers are written by <code>{status.model}</code> from those passages.</>
            : <>No API key is set on the server, so answers are the matching passages themselves.</>}
        </p>
      )}

      {turns.length === 0 && (
        <div className="mb-3">
          <div className="small text-body-secondary mb-2">Try one of these:</div>
          <div className="d-flex flex-wrap gap-2">
            {SUGGESTIONS.map(s => (
              <button key={s} className="btn btn-sm btn-outline-primary" onClick={() => send(s)}
                      disabled={busy}>
                {s}
              </button>
            ))}
          </div>
        </div>
      )}

      {turns.map((turn, i) => (
        <div key={i} className="card mb-3">
          <div className="card-header d-flex align-items-center gap-2">
            <i className="bi bi-person-circle"></i>
            <span className="fw-semibold">{turn.question}</span>
          </div>
          <div className="card-body">
            {turn.answer && (
              <>
                <p className="mb-0" style={{ whiteSpace: 'pre-wrap' }}>{turn.answer.answer}</p>
                <SourceList sources={turn.answer.sources} />
                <p className="small text-body-secondary mt-3 mb-0">
                  <i className="bi bi-robot me-1"></i>{turn.answer.written_by}
                </p>
              </>
            )}
            {turn.error && (
              <>
                <div className="alert alert-danger mb-0" role="alert">{turn.error}</div>
                {turn.sources && <SourceList sources={turn.sources} />}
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
      ))}

      <form className="mt-3" onSubmit={e => { e.preventDefault(); send(question); }}>
        <div className="input-group">
          <input className="form-control" value={question} maxLength={1000}
                 placeholder="Ask about the models, the data, the evaluation, the API..."
                 aria-label="Your question about this project"
                 onChange={e => setQuestion(e.target.value)} disabled={busy} />
          <button className="btn btn-primary" type="submit" disabled={busy || !question.trim()}>
            <i className="bi bi-send me-1"></i>Ask
          </button>
        </div>
        <div className="form-text">
          Answers come only from this repository's documents, so the assistant will say when
          something is not written down rather than guess.
        </div>
      </form>

      <div ref={bottom}></div>
    </div>
    </>
  );
}
