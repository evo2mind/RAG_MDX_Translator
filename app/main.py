# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from .ingest import ingest_doc
from .retrieval import RAGTranslate
from .utils_hybrid import Embedder
from .config import settings
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import traceback


app = FastAPI(title="RAG-Translate OSS")

# ---- Pydantic request models ----
class IngestReq(BaseModel):
    doc_id: str
    text: str

class TranslateReq(BaseModel):
    query: str
    target_lang: str | None = None

class TranslateDocReq(BaseModel):
    doc_id: str
    target_lang: str | None = None

# singletons
embedder = Embedder(settings.emb_model)
rag = RAGTranslate()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ingest")
def ingest(req: IngestReq):
    return ingest_doc(req.doc_id, req.text, embedder)

@app.post("/translate")
def translate(req: TranslateReq):
    return rag.build_and_translate(req.query, req.target_lang or settings.target_lang)

@app.post("/translate_doc")
def translate_doc(req: TranslateDocReq):
    return rag.translate_full_doc(req.doc_id, req.target_lang or settings.target_lang)

@app.exception_handler(Exception)
async def all_exception_handler(request: Request, exc: Exception):
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    try:
        body = await request.body()
    except Exception:
        body = b""
    print("\n[UNCAUGHT EXCEPTION]")
    print("URL :", request.url)
    print("Method:", request.method)
    print("Headers (trimmed):", {k: v[:80] for k, v in request.headers.items()})
    print("Body (first 500):", body[:500])
    print("Traceback:\n", tb)
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "detail": "see server logs for traceback"},
    )