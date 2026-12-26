import http.client
import json
import re
import unicodedata


def _tokens(text):
    terms = set()
    text = unicodedata.normalize("NFKC", text).casefold()
    for word in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
        if word.isascii():
            terms.add(word)
        else:
            terms.update(word[i : i + 2] for i in range(len(word) - 1))
    return terms


def _post(endpoint, **payload):
    # HTTPConnection never follows redirects or consults proxy environment variables.
    conn = http.client.HTTPConnection("127.0.0.1", 19530, timeout=10)
    try:
        conn.request(
            "POST",
            "/v2/vectordb/" + endpoint,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local Milvus HTTP {response.status}")
        result = json.load(response)
        if result.get("code") != 0:
            raise RuntimeError(f"Local Milvus {endpoint} code {result.get('code')}")
        return result.get("data")
    finally:
        conn.close()
