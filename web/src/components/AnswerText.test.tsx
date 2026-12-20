/* The assistant's answer is Markdown written by a model: it has to come out
   formatted, and it has to come out inert. */
import { render, screen } from '@testing-library/react';
import AnswerText, { parseBlocks } from './AnswerText';
import type { Source } from '../lib/assistant';

const SOURCES: Source[] = [
  { n: 1, source: 'docs/models.md', title: 'The served forecaster', score: 0.8, excerpt: '' },
  { n: 2, source: 'docs/results.md', title: 'Test results', score: 0.7, excerpt: '' },
];

describe('the formatted answer', () => {
  it('renders bold, italic and inline code as elements, not as stars', () => {
    const { container } = render(
      <AnswerText text="The served model is **LightGBM**, in `amr_lgbm_final_model.txt`, *not* XGBoost." />);
    expect(container.querySelector('strong')).toHaveTextContent('LightGBM');
    expect(container.querySelector('code')).toHaveTextContent('amr_lgbm_final_model.txt');
    expect(container.querySelector('em')).toHaveTextContent('not');
    expect(container.textContent).not.toMatch(/\*\*|`/);
  });

  it('renders a bullet list as a list', () => {
    const { container } = render(
      <AnswerText text={'The project has:\n- nine models\n- one simulation\n- one library'} />);
    const items = container.querySelectorAll('ul.answer-list li');
    expect(items).toHaveLength(3);
    expect(items[0]).toHaveTextContent('nine models');
  });

  it('renders a numbered list as an ordered list', () => {
    const { container } = render(
      <AnswerText text={'Steps:\n1. clean\n2. split\n3. train'} />);
    expect(container.querySelectorAll('ol.answer-list li')).toHaveLength(3);
  });

  it('joins an item that wraps onto an indented line', () => {
    const { container } = render(
      <AnswerText text={'- the first item\n  continues here\n- the second item'} />);
    const items = container.querySelectorAll('li');
    expect(items).toHaveLength(2);
    expect(items[0]).toHaveTextContent('the first item continues here');
  });

  it('renders a table with its header row', () => {
    const { container } = render(<AnswerText text={[
      '| Model | Lab AUC |',
      '|---|---|',
      '| XGBoost | 0.9108 |',
      '| LightGBM | 0.9081 |',
    ].join('\n')} />);
    expect(container.querySelectorAll('thead th')).toHaveLength(2);
    expect(container.querySelectorAll('tbody tr')).toHaveLength(2);
    expect(screen.getByText('0.9108')).toBeInTheDocument();
    /* A wide table must scroll inside the card, not widen it. */
    expect(container.querySelector('.table-responsive')).toBeInTheDocument();
  });

  it('leaves a lone pipe in a sentence as prose', () => {
    const { container } = render(
      <AnswerText text="Run it with --model lgbm | kmer | all." />);
    expect(container.querySelector('table')).toBeNull();
    expect(container.querySelector('p')).toHaveTextContent('--model lgbm | kmer | all.');
  });

  it('renders a fenced code block, keeping its line breaks', () => {
    const { container } = render(
      <AnswerText text={'Retrain it:\n```bash\npython backend/train_models.py \\\n  --model lgbm\n```'} />);
    const pre = container.querySelector('pre.answer-code');
    expect(pre).toBeInTheDocument();
    expect(pre?.textContent).toContain('python backend/train_models.py');
    expect(pre?.textContent).toContain('\n');
  });

  it('turns [1] into a citation naming the passage', () => {
    const { container } = render(
      <AnswerText text="The threshold is 0.15 [1]." sources={SOURCES} />);
    const cite = container.querySelector('.answer-cite');
    expect(cite).toHaveTextContent('[1]');
    expect(cite).toHaveAttribute('title', 'The served forecaster — docs/models.md');
  });

  it('does not pretend a citation with no passage behind it is a reference', () => {
    const { container } = render(
      <AnswerText text="Something [9]." sources={SOURCES} />);
    expect(container.querySelector('.answer-cite-dead')).toHaveTextContent('[9]');
    expect(container.querySelector('sup')).toBeNull();
  });

  it('renders headings small, so an answer never outranks the card title', () => {
    const { container } = render(<AnswerText text={'## Models\ntext\n### Data\nmore'} />);
    expect(container.querySelector('h5')).toHaveTextContent('Models');
    expect(container.querySelector('h6')).toHaveTextContent('Data');
    expect(container.querySelector('h1,h2,h3,h4')).toBeNull();
  });

  it('shows HTML in the answer as text and never as markup', () => {
    const evil = 'Before <script>alert(1)</script> and <img src=x onerror="alert(2)"> after.';
    const { container } = render(<AnswerText text={evil} />);
    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('img')).toBeNull();
    expect(container.textContent).toContain('<script>alert(1)</script>');
    /* The angle brackets are escaped, so onerror is text in a paragraph and
       never an attribute on an element. */
    expect(container.innerHTML).toContain('&lt;img src=x onerror=');
    expect(container.querySelector('[onerror]')).toBeNull();
    expect(container.textContent).toContain('onerror="alert(2)"');
  });

  it('reads the full-width citations gpt-oss writes', () => {
    /* The live Groq answer on 2026-12-20 cited its passages as 【4】【1】,
       not [4][1]. Both mean the same passage. */
    const { container } = render(
      <AnswerText text={'The threshold is 0.15\u30101\u3011\u30102\u3011.'} sources={SOURCES} />);
    const cites = container.querySelectorAll('sup.answer-cite');
    expect(cites).toHaveLength(2);
    expect(cites[0]).toHaveAttribute('title', 'The served forecaster — docs/models.md');
    expect(cites[1]).toHaveAttribute('title', 'Test results — docs/results.md');
  });

  it("keeps Markdown's hard line break, two spaces at the end of a line", () => {
    const { container } = render(
      <AnswerText text={'**Served model:** LightGBM  \n**Threshold:** 0.15'} />);
    expect(container.querySelectorAll('p')).toHaveLength(1);
    expect(container.querySelector('br')).toBeInTheDocument();
    expect(container.querySelectorAll('strong')).toHaveLength(2);
  });

  it('joins an ordinary wrapped line with a space, not a break', () => {
    const { container } = render(
      <AnswerText text={'a sentence that\nwraps in the source'} />);
    expect(container.querySelector('br')).toBeNull();
    expect(container.querySelector('p')?.textContent)
      .toBe('a sentence that wraps in the source');
  });

  it('renders an empty answer without throwing', () => {
    const { container } = render(<AnswerText text="" />);
    expect(container.querySelector('.answer-body')).toBeInTheDocument();
  });
});

describe('parseBlocks', () => {
  it('keeps a paragraph, a list and a table apart', () => {
    const blocks = parseBlocks([
      'A paragraph.',
      '',
      '- one',
      '- two',
      '',
      '| a | b |',
      '|---|---|',
      '| 1 | 2 |',
    ].join('\n'));
    expect(blocks.map(b => b.kind)).toEqual(['p', 'ul', 'table']);
  });

  it('survives a fence that is never closed', () => {
    const blocks = parseBlocks('text\n```\nunclosed code');
    expect(blocks.map(b => b.kind)).toEqual(['p', 'code']);
  });
});
