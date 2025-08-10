import os
import time
import hashlib
import logging
from collections import deque
from typing import List, Dict, Tuple

from dotenv import load_dotenv
from pypdf import PdfReader
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENVIRONMENT", "gcp-starter")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "pdfbot-simple")
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
LLM_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200
SUMMARY_MAX_INPUT = 4000

# Simple heuristic trigger words for using summary directly
SUMMARY_TRIGGERS = {"summary", "overview", "about", "purpose", "abstract", "main idea", "main topic"}

if not OPENAI_API_KEY or not PINECONE_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY or PINECONE_API_KEY")

openai_client = OpenAI(api_key=OPENAI_API_KEY)
pinecone_client = Pinecone(api_key=PINECONE_API_KEY)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO), format='[%(asctime)s] %(levelname)s %(message)s')
logger = logging.getLogger("simple_pdfbot")

# In-memory caches
ANSWER_CACHE: Dict[Tuple[str, str], str] = {}
CACHE_MAX = 500
CACHE_ORDER = deque()


def ensure_index():
    existing = [i["name"] for i in pinecone_client.list_indexes()]
    if INDEX_NAME not in existing:
        pinecone_client.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        # wait until ready
        while True:
            d = pinecone_client.describe_index(INDEX_NAME)
            if d.get("status", {}).get("ready"):
                break
            time.sleep(2)
    return pinecone_client.Index(INDEX_NAME)


index = ensure_index()


def pdf_to_text(path: str) -> str:
    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        if txt.strip():
            parts.append(txt)
    return "\n\n".join(parts)


def pdf_to_pages(path: str) -> List[str]:
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        pages.append(txt)
    return pages


def chunk_text(text: str) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    resp = openai_client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def summarize(text: str, kind: str = "document") -> str:
    snippet = text[:SUMMARY_MAX_INPUT]
    prompt = f"Provide a concise {kind} summary (<=120 words) focusing on key topics and contributions.\n\nText:\n{snippet}" if kind == "document" else f"Summarize this page (<=60 words):\n{snippet}"
    try:
        resp = openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": "You produce terse, factual summaries."}, {"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=160
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"Summary unavailable ({e})"


def upsert_document(file_path: str, force: bool = False) -> str:
    with open(file_path, 'rb') as f:
        file_bytes = f.read()
    doc_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
    doc_id = doc_hash

    # quick existence check
    if not force:
        res = index.query(vector=[0.0]*EMBED_DIM, top_k=1, include_metadata=True, \
                           filter={"doc_id": doc_id, "type": "chunk"})
        if res.matches:
            return doc_id

    pages = pdf_to_pages(file_path)
    # Combine pages for chunking
    full_text = "\n\n".join(pages)
    chunks = chunk_text(full_text)

    # Summaries
    doc_summary = summarize(full_text, kind="document") if full_text.strip() else ""
    page_summaries = [summarize(p, kind="page") if p.strip() else "" for p in pages]

    texts_to_embed = chunks + ([doc_summary] if doc_summary else []) + [ps for ps in page_summaries if ps]
    embeddings = embed_texts(texts_to_embed)

    vectors = []
    idx = 0
    # Chunk vectors
    for i, c in enumerate(chunks):
        vectors.append({
            "id": f"{doc_id}-c-{i}",
            "values": embeddings[idx],
            "metadata": {"doc_id": doc_id, "type": "chunk", "i": i, "text": c[:800]}
        })
        idx += 1
    # Doc summary vector
    if doc_summary:
        vectors.append({
            "id": f"{doc_id}-doc-summary",
            "values": embeddings[idx],
            "metadata": {"doc_id": doc_id, "type": "doc_summary", "text": doc_summary}
        })
        idx += 1
    # Page summaries
    for pnum, ps in enumerate(page_summaries):
        if not ps:
            continue
        vectors.append({
            "id": f"{doc_id}-p-{pnum}-summary",
            "values": embeddings[idx],
            "metadata": {"doc_id": doc_id, "type": "page_summary", "page": pnum, "text": ps}
        })
        idx += 1

    # simple batching
    for i in range(0, len(vectors), 100):
        index.upsert(vectors=vectors[i:i+100])
    return doc_id


def _cache_put(key: Tuple[str, str], value: str):
    if key in ANSWER_CACHE:
        return
    ANSWER_CACHE[key] = value
    CACHE_ORDER.append(key)
    if len(CACHE_ORDER) > CACHE_MAX:
        old = CACHE_ORDER.popleft()
        ANSWER_CACHE.pop(old, None)


def query_document(doc_id: str, question: str, top_k: int = 8) -> str:
    norm_q = question.strip().lower()
    cache_key = (doc_id, norm_q)
    cached = ANSWER_CACHE.get(cache_key)
    if cached:
        logger.debug("Cache hit for question")
        return cached

    start_t = time.time()
    q_emb = embed_texts([question])[0]

    # If broad summary-style question and doc summary exists, fetch it first
    wants_summary = any(w in question.lower() for w in SUMMARY_TRIGGERS) and len(question.split()) <= 12
    if wants_summary:
        summary_res = index.query(vector=q_emb, top_k=3, include_metadata=True, \
                                   filter={"doc_id": doc_id, "type": "doc_summary"})
        for m in summary_res.matches:
            base_summary = m.metadata.get("text", "")
            if base_summary:
                # Provide summary directly
                follow_prompt = f"Question: {question}\nDocument Summary: {base_summary}\nIf the question asks for summary/overview respond with a refined concise answer."
                completion = openai_client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[{"role": "system", "content": "You answer succinctly."}, {"role": "user", "content": follow_prompt}],
                    temperature=0.15,
                    max_tokens=220
                )
                return completion.choices[0].message.content.strip()

    res = index.query(vector=q_emb, top_k=top_k, include_metadata=True, \
                      filter={"doc_id": doc_id, "type": "chunk"})
    context_parts = [m.metadata.get("text", "") for m in res.matches]
    match_ids = [m.id for m in res.matches]

    # Fallback: if almost empty context, broaden search once
    if not any(context_parts) or sum(len(c) for c in context_parts) < 200:
        res = index.query(vector=q_emb, top_k=top_k * 2, include_metadata=True, \
                          filter={"doc_id": doc_id, "type": "chunk"})
        context_parts = [m.metadata.get("text", "") for m in res.matches]
        match_ids = [m.id for m in res.matches]
    # Augment with top page summaries
    page_res = index.query(vector=q_emb, top_k=3, include_metadata=True, \
                           filter={"doc_id": doc_id, "type": "page_summary"})
    for m in page_res.matches:
        ps = m.metadata.get("text", "")
        if ps:
            context_parts.append(ps)
            match_ids.append(m.id)

    # Trim and dedupe
    seen = set()
    cleaned = []
    kept_ids = []
    for idx_c, c in enumerate(context_parts):
        snippet = c.strip()
        if not snippet:
            continue
        h = hash(snippet[:120])
        if h in seen:
            continue
        seen.add(h)
        cleaned.append(snippet)
        if idx_c < len(match_ids):
            kept_ids.append(match_ids[idx_c])
    context = "\n---\n".join(cleaned)[:8000]

    if not context:
        answer = "I don't have enough extracted text to answer confidently."
        _cache_put(cache_key, answer)
        return answer

    prompt = (
        "Answer the question using only the context. Cite key phrases when possible. If the answer isn't in the context, say you don't know.\n"\
        f"\nContext:\n{context}\n\nQuestion: {question}\nAnswer:" )
    completion = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": "You answer questions about a PDF succinctly."}, {"role": "user", "content": prompt}],
        temperature=0.15,
        max_tokens=400
    )
    base_answer = completion.choices[0].message.content.strip()
    # Simple citation extraction: list first 2 source vector ids
    citations = ", ".join(kept_ids[:2]) if kept_ids else ""
    answer = base_answer + (f"\nSources: {citations}" if citations else "")
    elapsed = (time.time() - start_t) * 1000
    logger.debug(f"Answered in {elapsed:.1f} ms with {len(cleaned)} context snippets")
    _cache_put(cache_key, answer)
    return answer


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf', required=True)
    ap.add_argument('--question', required=True)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    did = upsert_document(args.pdf, force=args.force)
    ans = query_document(did, args.question)
    print(ans)
