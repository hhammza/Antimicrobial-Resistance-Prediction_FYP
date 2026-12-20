"""ALLOWED_HOSTS is the setting that silently breaks a deployment.

Django compares it against the Host header, which carries no scheme, so a
value pasted as "https://host" matches nothing and every URL answers a bare
"Bad Request (400)" with no explanation anywhere. That happened on the Render
deployment on 2026-12-20. settings.py now strips a scheme, a path and a
trailing slash, and picks up Render's own RENDER_EXTERNAL_HOSTNAME so a
deployment there needs no value at all.

Settings are read once per process, so each case is a fresh interpreter: the
test runs the real settings module rather than a copy of its logic.
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent

READ_SETTINGS = (
    'import json, django.conf;'
    'print(json.dumps(django.conf.settings.ALLOWED_HOSTS))'
)


def allowed_hosts(**env):
    """ALLOWED_HOSTS as a fresh Django process computes it from `env`."""
    child = dict(os.environ)
    for key in ('ALLOWED_HOSTS', 'RENDER_EXTERNAL_HOSTNAME', 'DEBUG'):
        child.pop(key, None)
    child.update({k: v for k, v in env.items() if v is not None})
    child.update(DJANGO_SETTINGS_MODULE='backend.settings',
                 SECRET_KEY='test-only', PYTHONPATH=str(BACKEND))
    out = subprocess.run([sys.executable, '-c', READ_SETTINGS], env=child,
                         capture_output=True, text=True, cwd=str(BACKEND))
    if out.returncode:
        raise AssertionError(out.stderr.strip().splitlines()[-1] if out.stderr
                             else 'settings failed to load')
    return json.loads(out.stdout.strip().splitlines()[-1])


class AllowedHosts(unittest.TestCase):

    def test_a_plain_hostname_is_kept(self):
        self.assertEqual(allowed_hosts(ALLOWED_HOSTS='a.onrender.com'),
                         ['a.onrender.com'])

    def test_a_pasted_scheme_is_stripped(self):
        # The mistake that produced 400 on every URL.
        self.assertEqual(allowed_hosts(ALLOWED_HOSTS='https://a.onrender.com'),
                         ['a.onrender.com'])

    def test_a_trailing_slash_is_stripped(self):
        self.assertEqual(allowed_hosts(ALLOWED_HOSTS='https://a.onrender.com/'),
                         ['a.onrender.com'])

    def test_several_hosts_are_cleaned_one_by_one(self):
        self.assertEqual(allowed_hosts(ALLOWED_HOSTS='https://a.com/, b.com'),
                         ['a.com', 'b.com'])

    def test_render_supplies_its_own_host(self):
        # A Render service needs no ALLOWED_HOSTS of its own.
        self.assertEqual(allowed_hosts(RENDER_EXTERNAL_HOSTNAME='r.onrender.com'),
                         ['r.onrender.com'])

    def test_renders_host_is_added_to_the_ones_given(self):
        hosts = allowed_hosts(ALLOWED_HOSTS='a.com',
                              RENDER_EXTERNAL_HOSTNAME='r.onrender.com')
        self.assertEqual(hosts, ['a.com', 'r.onrender.com'])

    def test_renders_host_is_not_added_twice(self):
        hosts = allowed_hosts(ALLOWED_HOSTS='r.onrender.com',
                              RENDER_EXTERNAL_HOSTNAME='r.onrender.com')
        self.assertEqual(hosts, ['r.onrender.com'])

    def test_production_with_no_host_anywhere_still_refuses_to_start(self):
        with self.assertRaises(AssertionError) as caught:
            allowed_hosts()
        self.assertIn('ALLOWED_HOSTS', str(caught.exception))


if __name__ == '__main__':
    unittest.main()


READ_CORS = (
    'import json, django.conf;'
    'print(json.dumps(django.conf.settings.CORS_ALLOWED_ORIGINS))'
)


def cors_origins(value):
    """CORS_ALLOWED_ORIGINS as a fresh Django process computes it."""
    child = dict(os.environ)
    for key in ('ALLOWED_HOSTS', 'RENDER_EXTERNAL_HOSTNAME', 'DEBUG'):
        child.pop(key, None)
    child.update(CORS_ALLOWED_ORIGINS=value, ALLOWED_HOSTS='a.com',
                 DJANGO_SETTINGS_MODULE='backend.settings',
                 SECRET_KEY='test-only', PYTHONPATH=str(BACKEND))
    out = subprocess.run([sys.executable, '-c', READ_CORS], env=child,
                         capture_output=True, text=True, cwd=str(BACKEND))
    if out.returncode:
        raise AssertionError(out.stderr.strip().splitlines()[-1] if out.stderr
                             else 'settings failed to load')
    return json.loads(out.stdout.strip().splitlines()[-1])


class CorsOrigins(unittest.TestCase):
    """An origin is scheme + host + port. django-cors-headers compares the
    browser's Origin header literally, so a trailing slash matches nothing and
    the API still answers curl with 200: the failure is visible only in a
    browser console."""

    def test_a_correct_origin_is_kept(self):
        self.assertEqual(cors_origins('https://a.vercel.app'),
                         ['https://a.vercel.app'])

    def test_a_trailing_slash_is_dropped(self):
        self.assertEqual(cors_origins('https://a.vercel.app/'),
                         ['https://a.vercel.app'])

    def test_several_origins_are_cleaned_one_by_one(self):
        self.assertEqual(cors_origins('https://a.vercel.app/, http://localhost:5173'),
                         ['https://a.vercel.app', 'http://localhost:5173'])

    def test_an_origin_with_no_scheme_is_refused_loudly(self):
        # Silently ignoring it would look exactly like forgetting to set it.
        with self.assertRaises(AssertionError) as caught:
            cors_origins('a.vercel.app')
        self.assertIn('needs a scheme', str(caught.exception))

    def test_none_set_is_allowed(self):
        # The Flask frontend calls the API from its server, not the browser.
        self.assertEqual(cors_origins(''), [])
