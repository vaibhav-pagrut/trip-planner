import requests, json, sys

KEY = 'sk-pr29WP4GG1WSy8C042pNDJGpWZXxe'
URL = 'https://api.openai.com/v1/chat/completions'
HEADERS = {'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'}
PAYLOAD = {
    'model': 'gpt-3.5-turbo',
    'messages': [{'role': 'user', 'content': 'Hello from test'}],
    'max_tokens': 10
}

try:
    r = requests.post(URL, headers=HEADERS, json=PAYLOAD, timeout=10)
    print('STATUS_CODE:', r.status_code)
    print('RESPONSE_BODY:', r.text)
except Exception as e:
    print('EXCEPTION:', str(e))
    sys.exit(2)
