/* Project assistant, full page: the same conversation as the floating widget
   (components/AssistantWidget.tsx), with room to read the passages an answer
   came from. Both use lib/assistant.ts, so they can never answer differently.

   It is deliberately not presented as one of the models: it answers questions
   ABOUT the project from the project's own documents, and never predicts
   resistance. The banner and the badge say so on the page itself, so nobody
   reading an answer mistakes it for a model's output. */
import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import BioIcon from '../components/BioIcon';
import HeaderScene from '../components/HeaderScene';
import { TurnCard } from '../components/AssistantTurns';
import { SUGGESTIONS, useAssistant } from '../lib/assistant';
import { useTitle } from '../lib/pageEffects';

export default function Assistant() {
  useTitle('Project Assistant');
  const [question, setQuestion] = useState('');
  const { status, turns, busy, send } = useAssistant();
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [turns, busy]);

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

      <p className="small text-body-secondary">
        <i className="bi bi-chat-dots me-1"></i>
        The same assistant is on every page, as a button in the bottom-right corner.
      </p>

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
              <button key={s} className="btn btn-sm btn-outline-primary text-start assistant-suggestion"
                      onClick={() => send(s)} disabled={busy}>
                {s}
              </button>
            ))}
          </div>
        </div>
      )}

      {turns.map((turn, i) => <TurnCard key={i} turn={turn} />)}

      <form className="mt-3" onSubmit={e => { e.preventDefault(); send(question); setQuestion(''); }}>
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
