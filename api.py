import os
import tempfile
import time
import hashlib
from typing import List
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Depends, Header, UploadFile, File, Form
from pydantic import BaseModel, Field, AnyHttpUrl, validator
from dotenv import load_dotenv
import json  # added

from simple_pdfbot import upsert_document, query_document  # Fixed import

load_dotenv()

API_KEY = os.getenv("HACKRX_API_KEY", "hackrx_simple_key")
MAX_PDF_BYTES = int(os.getenv("MAX_PDF_BYTES", str(25 * 1024 * 1024)))  # 25 MB default
HTTP_TIMEOUT = 120

app = FastAPI(title="Simple PDFBot API", version="1.0.0", description="Lightweight PDF QA over Pinecone")


class HackRxRequest(BaseModel):
    documents: AnyHttpUrl = Field(..., description="Direct URL to a PDF file")
    questions: List[str] = Field(..., min_items=1, max_items=20)

    @validator("questions")
    def strip_and_filter(cls, v: List[str]):
        cleaned = [q.strip() for q in v if q and q.strip()]
        if not cleaned:
            raise ValueError("No valid questions provided")
        return cleaned


class HackRxResponse(BaseModel):
    answers: List[str]


# Simple in-memory cache mapping URL hash to local file path
DOC_CACHE = {}


def require_api_key(authorization: str = Header(None)):
    if not API_KEY:
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


async def download_pdf(url: str) -> str:
    """Download PDF (with caching) and return local file path."""
    url_hash = hashlib.sha256(url.encode()).hexdigest()[:16]
    if url_hash in DOC_CACHE and Path(DOC_CACHE[url_hash]).is_file():
        return DOC_CACHE[url_hash]

    tmp_dir = Path(tempfile.gettempdir()) / "simple_pdfbot"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_path = tmp_dir / f"{url_hash}.pdf"

    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=True) as client:
            async with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    raise HTTPException(status_code=422, detail=f"Failed to download PDF: HTTP {resp.status_code}")
                total = 0
                with open(local_path, "wb") as f:
                    async for chunk in resp.aiter_bytes():
                        if chunk:
                            total += len(chunk)
                            if total > MAX_PDF_BYTES:
                                raise HTTPException(status_code=413, detail="PDF exceeds max allowed size")
                            f.write(chunk)
    except HTTPException:
        if local_path.exists():
            local_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        if local_path.exists():
            local_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Download error: {e}")

    DOC_CACHE[url_hash] = str(local_path)
    return str(local_path)


@app.get("/", tags=["Health"])
async def root():
    return {"status": "ok", "endpoint": "/hackrx/run", "version": app.version}


@app.post("/hackrx/run", response_model=HackRxResponse, tags=["HackRx Competition"], summary="Answer questions about a PDF from URL")
async def hackrx_run(req: HackRxRequest, _: None = Depends(require_api_key)):
    start = time.time()
    pdf_path = await download_pdf(str(req.documents))
    try:
        doc_id = upsert_document(pdf_path, force=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {e}")

    answers: List[str] = []
    for q in req.questions:
        try:
            ans = query_document(doc_id, q)
        except Exception as e:
            ans = f"Error answering question: {e}"
        answers.append(ans)

    elapsed = round(time.time() - start, 2)
    return HackRxResponse(answers=answers)


@app.post("/upload", response_model=HackRxResponse, tags=["Upload"], summary="Upload a PDF and ask questions")
async def upload_endpoint(file: UploadFile = File(...), questions: str = Form(...), _: None = Depends(require_api_key)):
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=415, detail="Only PDF files are supported")
    try:
        q_list = [q.strip() for q in json.loads(questions) if q and q.strip()][:20]
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid questions JSON")
    if not q_list:
        raise HTTPException(status_code=422, detail="No valid questions provided")

    tmp_dir = Path(tempfile.gettempdir()) / "simple_pdfbot"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    file_bytes = await file.read()
    if len(file_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds max allowed size")
    fhash = hashlib.sha256(file_bytes).hexdigest()[:16]
    local_path = tmp_dir / f"upload-{fhash}.pdf"
    with open(local_path, 'wb') as f:
        f.write(file_bytes)

    doc_id = upsert_document(str(local_path), force=False)
    answers = [query_document(doc_id, q) for q in q_list]
    return HackRxResponse(answers=answers)
