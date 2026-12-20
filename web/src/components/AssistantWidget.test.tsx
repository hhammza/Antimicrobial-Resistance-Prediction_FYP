/* The floating assistant: it starts closed, opens, closes on the cross and on
   Escape, keeps its answers, stays off the full page, and never claims to be a
   model. */
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react';
import AssistantWidget from './AssistantWidget';
import { HEALTH, mockBackend, renderPage } from '../test-utils';

const STATUS = {
  ready: true,
  passages: 659,
  documents: 41,
  built_at: '2026-12-20',
  model: 'llama-3.3-70b-versatile',
  answers_written_by_grok: true,
};

const ANSWER = {
  answer: 'The backend serves a LightGBM forecaster.',
  sources: [{
    n: 1,
    source: 'docs/models.md',
    title: 'The served forecaster',
    score: 0.82,
    excerpt: 'D3_forecaster_deploy_v7, threshold 0.15.',
  }],
  written_by: 'llama-3.3-70b-versatile from 1 passage',
  model: 'llama-3.3-70b-versatile',
  question: 'Which model is served?',
};

function mount(path = '/') {
  mockBackend({ 'health/': { body: HEALTH }, 'ask/': { body: STATUS } });
  renderPage(<AssistantWidget />, path);
}

const launcher = () => screen.getByRole('button', { name: /open the project assistant/i });

/* The status GET and the question POST share one path, so answer by method. */
function answerPosts(body: unknown, status = 200) {
  vi.stubGlobal('fetch', vi.fn(async (_url: string, init?: RequestInit) =>
    (init?.method === 'POST'
      ? new Response(JSON.stringify(body), { status })
      : new Response(JSON.stringify(STATUS), { status: 200 }))));
}

async function ask(text: string) {
  fireEvent.change(screen.getByLabelText(/your question about this project/i),
                   { target: { value: text } });
  fireEvent.click(screen.getByRole('button', { name: /send the question/i }));
}

afterEach(() => {
  vi.unstubAllGlobals();
  sessionStorage.clear();
});

describe('the floating assistant', () => {
  it('starts closed, as a single button', () => {
    mount();
    expect(launcher()).toBeInTheDocument();
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('opens on the button and closes on the cross', async () => {
    mount();
    fireEvent.click(launcher());
    expect(await screen.findByRole('dialog', { name: /project assistant/i }))
      .toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /close the project assistant/i }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
  });

  it('closes on Escape', async () => {
    mount();
    fireEvent.click(launcher());
    await screen.findByRole('dialog');

    fireEvent.keyDown(document, { key: 'Escape' });
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
  });

  it('says in its header that it is not a model', async () => {
    mount();
    fireEvent.click(launcher());
    const panel = await screen.findByRole('dialog');
    expect(panel.textContent).toMatch(/Not a model/i);
    expect(panel.textContent).toMatch(/DOCUMENTATION/);
  });

  it('answers a question and shows the passage it came from', async () => {
    mount();
    fireEvent.click(launcher());
    await screen.findByRole('dialog');

    answerPosts(ANSWER);
    await ask('Which model is served?');

    expect(await screen.findByText(/serves a LightGBM forecaster/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /1 source/ }));
    expect(await screen.findByText('docs/models.md')).toBeInTheDocument();
  });

  it('shows the passages even when the answer fails', async () => {
    mount();
    fireEvent.click(launcher());
    await screen.findByRole('dialog');

    answerPosts({ error: 'The Grok account is out of quota.', sources: ANSWER.sources }, 503);
    await ask('anything');

    expect(await screen.findByRole('alert')).toHaveTextContent(/out of quota/i);
    expect(screen.getByRole('button', { name: /1 source/ })).toBeInTheDocument();
  });

  it("hides itself on the assistant's own page", () => {
    mount('/assistant');
    expect(screen.queryByRole('button', { name: /open the project assistant/i }))
      .not.toBeInTheDocument();
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('remembers that it was open, within the session', async () => {
    mount();
    fireEvent.click(launcher());
    await screen.findByRole('dialog');

    /* A second page of the same visit: the panel is open from the start. */
    cleanup();
    vi.unstubAllGlobals();
    mount('/models');
    expect(await screen.findByRole('dialog', { name: /project assistant/i }))
      .toBeInTheDocument();
  });

  it('starts closed again in a new visit', () => {
    sessionStorage.clear();
    mount();
    expect(launcher()).toBeInTheDocument();
  });
});
