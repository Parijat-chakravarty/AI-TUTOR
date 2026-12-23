import json, os
import numpy as np
from . import config as C

def folder(topic_id):
    if not (topic_id.isascii() and topic_id.isalnum() and len(topic_id) <= 32):  # no path traversal
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)

def save(topic_id, chunks, vectors):
    d = folder(topic_id)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "vectors.npy"), vectors)
    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f)

def load(topic_id):
    d = folder(topic_id)
    path = os.path.join(d, "chunks.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f), np.load(os.path.join(d, "vectors.npy"))
