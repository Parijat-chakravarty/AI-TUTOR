import json, os, re
from . import config as C, llm

def load_images():
    with open("data/images.json", encoding="utf-8") as f:
        items = json.load(f)
    return [i for i in items if os.path.exists(os.path.join("static/images", i["filename"]))]

def build_index(items):
    return llm.embed([f"search_document: {i['title']}. {', '.join(i['keywords'])}. {i['description']}"
                      for i in items]) if items else None

def pick(question, answer, items, vectors, grounded):
    """0.6 question + 0.4 answer similarity + keyword tie-breaker; None if unsure."""
    if not grounded or not items:
        return None
    q, a = llm.embed(["search_query: " + question, "search_query: " + answer[:500]])
    scores = 0.6 * (vectors @ q) + 0.4 * (vectors @ a)
    text = f"{question} {answer}".lower()
    for j, item in enumerate(items):
        scores[j] += 0.03 * sum(bool(re.search(rf"\b{re.escape(k)}\b", text)) for k in item["keywords"])
    j = int(scores.argmax())
    if scores[j] < C.IMG_MIN_SIM:
        return None
    return {**items[j], "url": "/static/images/" + items[j]["filename"], "score": round(float(scores[j]), 3)}
