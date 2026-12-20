"""Check the assistant's API key end to end, without ever printing it.

    python scripts/check_assistant_key.py
    python scripts/check_assistant_key.py --ipv4     # if IPv6 hangs on this network

Reads XAI_API_KEY, XAI_BASE_URL and XAI_MODEL from the environment, exactly as
backend/api/assistant.py does. Lists the models the key can use, then sends one
short chat completion and prints the answer. The key itself is never written to
the console, to a file, or to any log: only its length and its prefix shape.

Exit status 0 means the assistant will work on this machine with these settings.
"""
import argparse
import os
import socket
import sys

import requests

DEFAULT_BASE = 'https://api.x.ai/v1'


def force_ipv4():
    """Make every lookup in this process return IPv4 addresses only.

    api.groq.com resolves to IPv6 first and some home connections route it
    nowhere, which shows up as a TLS handshake that times out."""
    original = socket.getaddrinfo

    def ipv4_only(host, port, family=0, *args, **kwargs):
        return original(host, port, socket.AF_INET, *args, **kwargs)

    socket.getaddrinfo = ipv4_only


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ipv4', action='store_true',
                        help='resolve to IPv4 only (use when the handshake times out)')
    parser.add_argument('--timeout', type=int, default=60, help='seconds per request')
    args = parser.parse_args()

    if args.ipv4:
        force_ipv4()
        print('Resolving IPv4 only.')

    key = (os.environ.get('XAI_API_KEY') or '').strip()
    base = os.environ.get('XAI_BASE_URL', DEFAULT_BASE).rstrip('/')
    model = os.environ.get('XAI_MODEL', 'grok-4.3').strip() or 'grok-4.3'

    if not key:
        print('XAI_API_KEY is not set in this terminal. Nothing to check.')
        print('The assistant still answers without it, with the matching documentation.')
        return 1

    shape = 'gsk_... (Groq)' if key.startswith('gsk_') else (
        'xai-... (xAI Grok)' if key.startswith('xai-') else 'unrecognised prefix')
    print(f'Key:   {len(key)} characters, {shape}')
    print(f'Base:  {base}')
    print(f'Model: {model}')
    print()

    headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}

    print(f'1. GET {base}/models')
    try:
        r = requests.get(f'{base}/models', headers=headers, timeout=args.timeout)
    except requests.Timeout:
        print(f'   TIMED OUT after {args.timeout}s.')
        if not args.ipv4:
            print('   Try again with --ipv4: this host resolves to IPv6 first and some')
            print('   connections route it nowhere.')
        return 1
    except requests.RequestException as exc:
        print(f'   Could not connect: {type(exc).__name__}')
        return 1

    print(f'   HTTP {r.status_code}')
    if r.status_code == 401:
        print('   The key was refused. Check it was pasted whole, with no spaces.')
        return 1
    if r.status_code >= 400:
        print(f'   {r.text[:300]}')
        return 1

    try:
        ids = sorted(m['id'] for m in r.json()['data'])
    except (ValueError, KeyError, TypeError):
        print('   The reply was not the model list this script expected.')
        return 1

    print(f'   {len(ids)} models available:')
    for i in ids:
        print(f'     - {i}{"   <- XAI_MODEL" if i == model else ""}')
    if model not in ids:
        print()
        print(f'   XAI_MODEL={model} is NOT in that list. Set XAI_MODEL to one of them.')
        return 1

    print()
    print(f'2. POST {base}/chat/completions  (model {model})')
    payload = {'model': model, 'temperature': 0, 'max_tokens': 40,
               'messages': [{'role': 'user',
                             'content': 'Reply with exactly: the key works.'}]}
    try:
        r = requests.post(f'{base}/chat/completions', json=payload,
                          headers=headers, timeout=args.timeout)
    except requests.RequestException as exc:
        print(f'   Could not connect: {type(exc).__name__}')
        return 1

    print(f'   HTTP {r.status_code}')
    if r.status_code >= 400:
        print(f'   {r.text[:300]}')
        return 1
    try:
        answer = r.json()['choices'][0]['message']['content'].strip()
    except (ValueError, KeyError, IndexError):
        print('   The reply had no answer in it.')
        return 1
    print(f'   Answer: {answer!r}')
    print()
    print('Both calls succeeded. The assistant will use this key.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
