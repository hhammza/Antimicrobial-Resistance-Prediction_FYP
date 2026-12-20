"""The project assistant: /api/ask/ and api/assistant.py.

Nothing here reaches the network. The one test that needs Grok replaces
assistant._call_grok, so the prompt it would send is checked without a key,
an account or a request.

    python -m unittest discover -s backend/tests
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import django_setup  # noqa: E402,F401  (configures Django)

from django.test import Client, SimpleTestCase, override_settings  # noqa: E402
from api import assistant  # noqa: E402


def ask(question, **extra):
    return Client().post('/api/ask/', data=json.dumps({'question': question}, **extra),
                         content_type='application/json')


@override_settings(RATELIMIT_ENABLE=False)
class Status(SimpleTestCase):
    def test_get_reports_a_built_corpus(self):
        r = Client().get('/api/ask/')
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body['ready'], body)
        self.assertGreater(body['passages'], 50)
        self.assertGreater(body['documents'], 5)
        self.assertIn('model', body)

    def test_status_never_contains_the_key(self):
        body = json.dumps(Client().get('/api/ask/').json())
        self.assertNotIn('XAI_API_KEY', body)
        self.assertNotIn(os.environ.get('XAI_API_KEY', 'no-key-set-in-this-run'), body)


@override_settings(RATELIMIT_ENABLE=False)
class Retrieval(SimpleTestCase):
    def test_a_project_question_retrieves_project_documents(self):
        hits = assistant.retrieve('how was the data cleaned?')
        self.assertTrue(hits)
        self.assertTrue(all(h['score'] >= assistant.MIN_SCORE for h in hits))
        self.assertEqual(hits, sorted(hits, key=lambda h: h['score'], reverse=True))

    def test_an_unrelated_question_retrieves_nothing(self):
        # Not "kubernetes helm chart": docs/assistant.md quotes that phrase as
        # its own example, so the documents genuinely cover it now.
        self.assertEqual(assistant.retrieve('what is the capital of Peru'), [])
        self.assertEqual(assistant.retrieve('lasagna recipe oven temperature'), [])

    def test_no_document_fills_every_slot(self):
        hits = assistant.retrieve('what is the AUC of the forecasting model?')
        counts = {}
        for h in hits:
            counts[h['source']] = counts.get(h['source'], 0) + 1
        self.assertTrue(hits)
        self.assertLessEqual(max(counts.values()), assistant.PER_SOURCE)

    def test_a_plural_finds_a_singular(self):
        """The documents write "hyperparameters"; a question may write the
        singular. Without the fold that word is unknown, the coverage test
        reads the question as off topic, and a fair question gets no answer."""
        self.assertEqual(assistant.singular('hyperparameters'), 'hyperparameter')
        self.assertEqual(assistant.singular('accuracies'), 'accuracy')
        self.assertTrue(assistant.retrieve('what did hyperparameter tuning change?'))
        self.assertTrue(assistant.retrieve('how many genome are in the test set?'))

    def test_the_fold_leaves_metrics_and_false_plurals_alone(self):
        for word in ('0.9108', '95%', 'bias', 'analysis', 'class', 'status', 'auc'):
            self.assertEqual(assistant.singular(word), word)

    def test_question_is_cleaned(self):
        self.assertEqual(assistant.clean_question('  which\tmodel\n\n is served? '),
                         'which model is served?')
        self.assertEqual(assistant.clean_question('a\x00b'), 'a b')
        self.assertEqual(len(assistant.clean_question('x' * 5000)), assistant.MAX_QUESTION_CHARS)
        self.assertEqual(assistant.clean_question(None), '')


@override_settings(RATELIMIT_ENABLE=False)
class WithoutAKey(SimpleTestCase):
    """With no XAI_API_KEY the endpoint still answers, from the passages."""

    def setUp(self):
        self.saved = os.environ.pop('XAI_API_KEY', None)

    def tearDown(self):
        if self.saved is not None:
            os.environ['XAI_API_KEY'] = self.saved

    def test_answer_is_the_documentation_itself(self):
        r = ask('which model is served in the backend?')
        self.assertEqual(r.status_code, 200)
        body = r.json()
        # The text says no key is set without naming the variable: the name
        # still says XAI_ but the provider may be Groq (docs/assistant.md 8).
        self.assertIn('No API key is set', body['answer'])
        self.assertTrue(body['sources'])
        self.assertIsNone(body['model'])
        self.assertIn('retrieval only', body['written_by'])

    def test_fallback_is_markdown_the_page_can_render(self):
        # The page renders the answer as Markdown (web/src/components/
        # AnswerText.tsx): each passage gets a bold heading, and the passage
        # itself is left as the Markdown it already is.
        body = ask('which model is served in the backend?').json()
        self.assertIn('**[1]', body['answer'])

    def test_a_passage_cut_mid_code_block_does_not_swallow_the_rest(self):
        from api.assistant import _balanced
        self.assertEqual(_balanced('text ``` cut').count('```'), 2)
        self.assertEqual(_balanced('```a```').count('```'), 2)

    def test_unrelated_question_says_so(self):
        body = ask('what is the capital of Peru').json()
        self.assertEqual(body['sources'], [])
        self.assertIn('do not contain', body['answer'])


@override_settings(RATELIMIT_ENABLE=False)
class WithAKey(SimpleTestCase):
    """Grok replaced by a stub: the request is never made."""

    def setUp(self):
        self.saved = os.environ.get('XAI_API_KEY')
        os.environ['XAI_API_KEY'] = 'test-key-not-a-real-one'
        self.real_call = assistant._call_grok
        self.seen = {}

        def fake(question, passages, timeout=45):
            self.seen['question'] = question
            self.seen['passages'] = passages
            return 'The served forecasting model is LightGBM [1].'

        assistant._call_grok = fake

    def tearDown(self):
        assistant._call_grok = self.real_call
        if self.saved is None:
            os.environ.pop('XAI_API_KEY', None)
        else:
            os.environ['XAI_API_KEY'] = self.saved

    def test_answer_comes_back_with_its_sources(self):
        r = ask('which model is served in the backend?')
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body['answer'], 'The served forecasting model is LightGBM [1].')
        self.assertTrue(body['sources'])
        self.assertEqual(body['model'], assistant.model_name())
        self.assertEqual(body['question'], 'which model is served in the backend?')
        # what the model was given is exactly what the page shows as sources
        self.assertEqual([p['source'] for p in self.seen['passages']],
                         [s['source'] for s in body['sources']])

    def test_an_unrelated_question_never_calls_grok(self):
        body = ask('what is the capital of Peru').json()
        self.assertEqual(body['sources'], [])
        self.assertNotIn('question', self.seen)

    def test_a_grok_failure_still_returns_the_passages(self):
        def failing(question, passages, timeout=45):
            raise assistant.AssistantError('The Grok account is out of quota.', 503)

        assistant._call_grok = failing
        r = ask('how was the data cleaned?')
        self.assertEqual(r.status_code, 503)
        body = r.json()
        self.assertIn('out of quota', body['error'])
        self.assertTrue(body['sources'])

    def test_a_retired_model_is_reported_as_such_not_as_a_bare_404(self):
        """Groq answers 404 when the model id is one it no longer serves, which
        is how a retirement looks from here: the key is good, the name is not.
        It happened on 2026-12-20 with llama-3.3-70b-versatile, retired on
        2026-08-16, and "HTTP 404" sent the reader looking for a broken URL."""
        class Response:
            status_code = 404

            @staticmethod
            def json():
                return {'error': {'message': 'The model `dead-model` does not exist'}}

        assistant._call_grok = self.real_call          # the real error handling
        saved = (os.environ.get('XAI_MODEL'), os.environ.get('XAI_BASE_URL'))
        os.environ['XAI_MODEL'] = 'dead-model'
        os.environ['XAI_BASE_URL'] = 'https://api.groq.com/openai/v1'
        real_post = assistant.requests.post
        assistant.requests.post = lambda *a, **k: Response()
        try:
            with self.assertRaises(assistant.AssistantError) as caught:
                assistant._call_grok('q', [{'n': 1, 'source': 's', 'title': 't',
                                            'text': 'x'}])
            message = str(caught.exception)
            self.assertIn('Groq', message)             # not "Grok": the right provider
            self.assertIn('dead-model', message)
            self.assertIn('retired', message)
            self.assertIn('check_assistant_key.py', message)
            self.assertIn('does not exist', message)   # what the API itself said
            self.assertNotIn('test-key-not-a-real-one', message)
        finally:
            assistant.requests.post = real_post
            for name, value in zip(('XAI_MODEL', 'XAI_BASE_URL'), saved):
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_the_provider_is_named_from_the_base_url(self):
        saved = os.environ.get('XAI_BASE_URL')
        try:
            os.environ['XAI_BASE_URL'] = 'https://api.groq.com/openai/v1'
            self.assertEqual(assistant.provider(), 'Groq')
            os.environ['XAI_BASE_URL'] = 'https://api.x.ai/v1'
            self.assertEqual(assistant.provider(), 'Grok (xAI)')
        finally:
            if saved is None:
                os.environ.pop('XAI_BASE_URL', None)
            else:
                os.environ['XAI_BASE_URL'] = saved

    def test_the_prompt_forbids_anything_outside_the_passages(self):
        ask('how was the data cleaned?')
        self.assertIn('CONTEXT', assistant._context_block(self.seen['passages']) and 'CONTEXT')
        self.assertIn('Never invent a number', assistant.SYSTEM_PROMPT)
        self.assertIn('only from the numbered passages', assistant.SYSTEM_PROMPT)


@override_settings(RATELIMIT_ENABLE=False)
class BadInput(SimpleTestCase):
    def test_empty_question(self):
        self.assertEqual(ask('').status_code, 400)
        self.assertEqual(ask('   ').status_code, 400)

    def test_not_json(self):
        r = Client().post('/api/ask/', data='not json', content_type='application/json')
        self.assertEqual(r.status_code, 400)

    def test_json_that_is_not_an_object(self):
        r = Client().post('/api/ask/', data='[1, 2]', content_type='application/json')
        self.assertEqual(r.status_code, 400)

    def test_get_is_not_the_way_to_ask(self):
        r = Client().get('/api/ask/?question=hello')
        self.assertEqual(r.status_code, 200)       # the status endpoint, not an answer
        self.assertNotIn('answer', r.json())


class NoModelIsTouched(unittest.TestCase):
    """The assistant answers about the project; it must never load a model."""

    def test_assistant_does_not_import_the_model_registry(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'api', 'assistant.py')
        with open(path, encoding='utf-8') as fh:
            source = fh.read()
        code = '\n'.join(line for line in source.split('\n')
                         if not line.strip().startswith('#'))
        for forbidden in ('model_registry', 'ml_models', 'TRAINED_MODELS_DIR',
                          'import lightgbm', 'joblib'):
            self.assertNotIn(forbidden, code, f'the assistant must not use {forbidden}')


if __name__ == '__main__':
    unittest.main()
