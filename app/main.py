import os, tempfile, uuid
import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from . import chunker, config as C, extract, images, rag, store

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.exception_handler(httpx.HTTPError)
def model_down(request, exc):
    return JSONResponse({"detail": "The model is not responding. Check that Ollama is running."}, 503)

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    data = file.file.read(C.MAX_PDF_MB * 1024 * 1024 + 1)
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF is larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "This is not a PDF file")
    fd, path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        pages = extract.extract_pages(path)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(path)
    chunks = chunker.chunk_pages(pages)
    if not chunks:
        raise HTTPException(422, "No usable text found")
    topic_id = uuid.uuid4().hex[:12]
    store.save(topic_id, chunks, rag.index(chunks))
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}

class ChatIn(BaseModel):
    topicId: str
    question: str = Field(max_length=500)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v):
        if len(v.strip()) < 2:
            raise ValueError("question is empty")
        return v.strip()

def topic(topic_id):
    try:
        found = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if found is None:
        raise HTTPException(404, "Unknown topic. Upload a PDF first.")
    return found

@app.post("/chat")
def chat(body: ChatIn):
    result = rag.answer(body.question, *topic(body.topicId))
    items = images.load_images()
    image = None
    if result["grounded"]:
        image = images.pick(body.question, result["answer"], items, images.build_index(items), True)
    return {**result, "image": image}

@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    topic(topic_id)
    return [{**i, "url": "/static/images/" + i["filename"]} for i in images.load_images()]
