"""Sentence-aware chunks with overlap, keeping page and section for citations."""
import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^\d{1,2}\.\d(\.\d)?\s+[A-Za-z].{2,80}$")

def chunk_pages(pages, target=140, overlap=30):
    chunks, buf, section, fresh = [], [], "Introduction", 0  # buf: (sentence, page)

    def size(items):
        return sum(len(s.split()) for s, _ in items)

    def flush():
        nonlocal buf, fresh
        if fresh and size(buf) >= 15:
            chunks.append({"id": f"c{len(chunks):03d}", "section": section,
                           "text": " ".join(s for s, _ in buf),
                           "pages": sorted({p for _, p in buf})})
        tail = []
        for item in reversed(buf):
            if size(tail) + size([item]) > overlap:
                break
            tail.insert(0, item)
        buf, fresh = tail, 0

    for page in pages:
        units, para = [], []
        for line in page["text"].split("\n"):
            if HEAD.match(line):
                units += [(False, " ".join(para)), (True, line)]
                para = []
            else:
                para.append(line)
        units.append((False, " ".join(para)))
        for is_head, text in units:
            if is_head:
                flush()
                buf, section = [], text
                continue
            for sentence in filter(None, SENT.split(text.strip())):
                words = sentence.split()
                for i in range(0, len(words), target):
                    buf.append((" ".join(words[i:i + target]), page["page"]))
                    fresh += 1
                    if size(buf) >= target:
                        flush()
    flush()
    return chunks
