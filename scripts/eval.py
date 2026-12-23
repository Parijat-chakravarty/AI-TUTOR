"""python -m scripts.eval Sound.pdf  -> scores per golden question, for tuning thresholds."""
import json, sys
from app import chunker, extract, images, rag

pages = extract.extract_pages(sys.argv[1])
items = images.load_images()
image_vectors = images.build_index(items)
gold = json.load(open("tests/golden.json"))
for size in (80, 140, 250):
    chunks = chunker.chunk_pages(pages, target=size)
    vectors = rag.index(chunks)
    ok_answer = ok_image = 0
    print(f"\nchunk size {size}: {len(chunks)} chunks")
    for g in gold:
        r = rag.answer(g["q"], chunks, vectors)
        img = images.pick(g["q"], r["answer"], items, image_vectors, r["grounded"])
        got = img["id"] if img else None
        ok_answer += r["grounded"] != g["expect_refusal"]
        ok_image += got == g["expect_image"]
        print(f"  {r['top_score']:.2f} grounded={r['grounded']!s:5} image={got} | {g['q']}")
    print(f"answer gating {ok_answer}/{len(gold)}, image {ok_image}/{len(gold)}")
