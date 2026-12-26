"""Ask one question from the command line:   python ask_cli.py path/to/dashboard.png "What is the approval rate?" """
import json
import sys

import requests

if len(sys.argv) < 3:
    sys.exit('Usage: python ask_cli.py IMAGE_PATH "your question" [server_url]')
url = (sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8000").rstrip("/") + "/ask"
with open(sys.argv[1], "rb") as f:
    r = requests.post(url, files={"image": f}, data={"question": sys.argv[2]}, timeout=600)
print(r.status_code, json.dumps(r.json(), indent=2, ensure_ascii=False))
