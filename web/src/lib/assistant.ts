/* The project assistant's conversation, shared by the floating widget
   (components/AssistantWidget.tsx) and the full page (pages/Assistant.tsx) so
   the two can never answer differently.

   Everything here talks to POST /api/ask/ (backend/api/assistant.py). It is
   deliberately not one of the models: it answers questions ABOUT the project
   from the project's own documents and cannot predict resistance. */
import { useCallback, useEffect, useState } from 'react';
import { apiGet, apiPost, errorText, ApiError } from './api';

export interface Source {
  n: number;
  source: string;
  title: string;
  score: number;
  excerpt: string;
}

export interface Answer {
  answer: string;
  sources: Source[];
  written_by: string;
  model: string | null;
  question: string;
}

export interface Status {
  ready: boolean;
  passages?: number;
  documents?: number;
  built_at?: string;
  model?: string;
  answers_written_by_grok?: boolean;
  error?: string;
}

export interface Turn {
  question: string;
  answer?: Answer;
  error?: string;
  sources?: Source[];
}

/* Grok writes a few hundred words over a slow free-tier connection; the
   backend's own timeout for the call is 45 s, so the page waits a little
   longer before giving up on it. */
export const ASK_TIMEOUT_S = 60;

export const SUGGESTIONS = [
  'Which model is served in the backend, and why that one?',
  'How was the BV-BRC data cleaned?',
  'What does the timeline page show?',
  'How were the models evaluated?',
  'What is in the Python library?',
];

/* Shorter prompts for the floating panel, which is a phone wide at most. */
export const SUGGESTIONS_COMPACT = [
  'Which model is served?',
  'How was the data cleaned?',
  'How were the models evaluated?',
];

/* One assistant conversation: the index's status, the turns so far, and send(). */
export function useAssistant() {
  const [status, setStatus] = useState<Status | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    apiGet<Status>('ask/').then(setStatus).catch(() => setStatus({ ready: false }));
  }, []);

  const send = useCallback(async (text: string) => {
    const asked = text.trim();
    if (!asked || busy) return;
    setBusy(true);
    setTurns(t => [...t, { question: asked }]);
    try {
      const answer = await apiPost<Answer>('ask/', { question: asked },
                                           { timeoutS: ASK_TIMEOUT_S });
      setTurns(t => t.map((turn, i) => (i === t.length - 1 ? { ...turn, answer } : turn)));
    } catch (e) {
      /* The backend sends the retrieved passages even when Grok fails, so the
         page can still show what the question matched. */
      const body = e instanceof ApiError
        ? (e.body as { sources?: Source[] } | undefined) : undefined;
      const message = errorText(e);
      setTurns(t => t.map((turn, i) => (i === t.length - 1
        ? { ...turn, error: message, sources: body?.sources } : turn)));
    } finally {
      setBusy(false);
    }
  }, [busy]);

  const reset = useCallback(() => setTurns([]), []);

  return { status, turns, busy, send, reset };
}

/* The one-line description of where answers come from, under the header. */
export function statusLine(status: Status): string {
  const where = status.answers_written_by_grok
    ? `Answers are written by ${status.model} from those passages.`
    : 'No API key is set on the server, so answers are the matching passages themselves.';
  const when = status.built_at ? `, indexed ${status.built_at}` : '';
  return `Searching ${status.passages} passages from ${status.documents} documents${when}. ${where}`;
}
