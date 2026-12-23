"""Ollama wrappers. FAKE_MODELS=1 is an offline stand-in for plumbing tests only."""
import hashlib, re
import httpx, numpy as np
from . import config as C

def embed(texts):
    """Unit-length vectors, so dot product == cosine similarity."""
    if C.FAKE_MODELS:
        m = np.zeros((len(texts), 256), dtype="float32")
        for i, t in enumerate(texts):
            t = re.sub(r"^search_(query|document): ", "", t)
            for w in re.findall(r"[a-z]{3,}", t.lower()):
                m[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
    else:
        r = httpx.post(f"{C.OLLAMA_URL}/api/embed",
                       json={"model": C.EMBED_MODEL, "input": texts}, timeout=120)
        r.raise_for_status()
        m = np.array(r.json()["embeddings"], dtype="float32")
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n

def chat(system, user):
    if C.FAKE_MODELS:
        return "[offline test answer] " + user[:300]
    r = httpx.post(f"{C.OLLAMA_URL}/api/chat", timeout=180, json={
        "model": C.CHAT_MODEL, "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["message"]["content"].strip()
