"""PDF -> clean text per page: two columns, repeated bold lines, headers/footers."""
import re
import pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)

def clean(text):
    out = []
    for line in (l.strip() for l in text.splitlines()):
        if line and not NOISE.match(line) and (not out or line != out[-1]):
            out.append(line)
    return "\n".join(out)

def extract_pages(path):
    try:
        doc = pymupdf.open(path)
        pages = []
        for number, page in enumerate(doc, 1):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            blocks.sort(key=lambda b: (b[0] >= mid - 20, b[1], b[0]))
            text = clean("\n".join(b[4] for b in blocks))
            if text:
                pages.append({"page": number, "text": text})
    except Exception as e:
        raise ValueError(f"Could not read this PDF: {e}")
    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No extractable text. Scanned PDFs are not supported.")
    return pages
