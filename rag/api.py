"""Phase 5: FastAPI service over the RAG pipeline.

Run:   uvicorn rag.api:app --port 8000        (docs at http://localhost:8000/docs)

Settings come from environment variables so Docker can configure them:
  RAG_DATA_DIR (data)            RAG_EMBEDDING_PROVIDER (local|openai)
  RAG_LLM_PROVIDER (ollama|openai|custom)   RAG_LLM_MODEL   RAG_LLM_BASE_URL
  RAG_MAX_UPLOAD_MB (20)

Endpoints are plain `def`, so FastAPI runs them in its threadpool: the event loop is never blocked by
embedding, reranking or LLM calls. Ingest takes a lock so two uploads never write Chroma/BM25 at once.
"""
from __future__ import annotations

import os
import tempfile
import threading
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .answering import Answerer
from .config import STRATEGIES, Config
from .llm import LLMError
from .pipeline import Pipeline
from .retrieval import MODES

ALLOWED_EXT = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}


# ------------------------------------------------------------------ response schemas (for OpenAPI docs)
class SourceOut(BaseModel):
    n: int
    id: str
    source: str
    heading: str
    page: int
    relevance: float
    text: str


class ClaimOut(BaseModel):
    claim: str
    citations: list[int]
    verdicts: dict[int, str]
    reasons: dict[int, str]
    status: str
    raw: str = ""
    evidence: dict[int, str] = {}
    supported_by: list[int] = []


class ConfidenceOut(BaseModel):
    retrieval: float
    coverage: float | None
    completeness: float | None
    composite: float
    label: str
    missing_parts: list[str] = []


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: Literal["hybrid", "dense"] = Field(
        "hybrid", description="First-stage retrieval. 'dense' = embeddings only (for side-by-side comparison).")
    verify: bool | None = Field(None, description="Check every citation with the LLM judge (default: Config).")
    check_completeness: bool | None = None
    min_confidence: float | None = Field(None, ge=0, le=1, description="Override the 'I don't know' threshold.")


class AskResponse(BaseModel):
    question: str
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    flagged_answer: str
    claims: list[ClaimOut]
    sources: list[SourceOut]
    confidence: ConfidenceOut
    found: list[str] = []
    not_found: str = ""
    suggested_documents: list[dict] = []
    missing_info: list[str] = []
    notes: list[str] = []
    mode: str = "hybrid"


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    rerank: bool = True
    top_n: int = Field(5, ge=1, le=20)


class ChunkOut(BaseModel):
    id: str
    text: str
    source: str
    heading: str
    page: int
    chunk_index: int
    strategy: str
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


class RetrieveResponse(BaseModel):
    question: str
    mode: str
    reranked: bool
    results: list[ChunkOut]


class DocumentOut(BaseModel):
    doc_id: str
    source: str
    strategy: str
    n_chunks: int


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    strategy: str
    n_chunks: int
    n_inserted: int
    n_duplicates: int


# ------------------------------------------------------------------ app state
class _State:
    pipe: Pipeline | None = None
    write_lock = threading.Lock()


state = _State()


def make_config_from_env() -> Config:
    kw: dict = {"data_dir": os.getenv("RAG_DATA_DIR", "data"),
                "embedding_provider": os.getenv("RAG_EMBEDDING_PROVIDER", "local"),
                "llm_provider": os.getenv("RAG_LLM_PROVIDER", "ollama")}
    if os.getenv("RAG_LLM_MODEL"):
        kw["llm_model"] = os.getenv("RAG_LLM_MODEL")
    if os.getenv("RAG_LLM_BASE_URL"):
        kw["llm_base_url"] = os.getenv("RAG_LLM_BASE_URL")
    return Config(**kw)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if state.pipe is None:                         # tests set state.pipe before startup
        state.pipe = Pipeline(make_config_from_env())
    yield


app = FastAPI(
    title="Hybrid RAG API",
    version="1.0.0",
    description="Grounded answers with verified citations over your own documents "
                "(dense + BM25 → RRF → cross-encoder rerank).",
    lifespan=lifespan,
)


def _pipe() -> Pipeline:
    if state.pipe is None:
        raise HTTPException(503, "Pipeline not ready")
    return state.pipe


class _ForcedMode:
    """Wraps a Retriever and forces the first-stage mode, so Answerer.ask() can run dense-only."""

    def __init__(self, inner, mode: str):
        self._inner, self._mode = inner, mode

    def retrieve(self, query, **kw):
        kw["mode"] = self._mode
        return self._inner.retrieve(query, **kw)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _doc_names(pipe: Pipeline) -> dict[str, str]:
    """data/raw files are stored as <doc_id>__<original name>."""
    names: dict[str, str] = {}
    raw = pipe.cfg.raw_dir
    if raw.exists():
        for p in raw.iterdir():
            if p.is_file() and "__" in p.name:
                doc_id, name = p.name.split("__", 1)
                names[doc_id] = name
    return names


# ------------------------------------------------------------------ endpoints
@app.get("/health", tags=["meta"])
def health() -> dict:
    pipe = _pipe()
    return {"status": "ok", "chunks": pipe.index.count(), "in_sync": pipe.index.is_in_sync(),
            "embedding_model": pipe.cfg.embedding_model, "llm": f"{pipe.cfg.llm_provider}:{pipe.cfg.llm_model}"}


@app.post("/v1/ask", response_model=AskResponse, tags=["qa"])
def ask(req: AskRequest) -> dict:
    """Answer a question from the indexed documents, with verified [n] citations and a confidence breakdown.
    When the documents don't contain the answer, `status` is `insufficient_evidence` and the response lists
    what was found, what wasn't, and which documents to check by hand."""
    pipe = _pipe()
    try:
        answerer = pipe.answerer
        if req.mode != "hybrid":                   # .llm is created lazily and can raise LLMError (bad provider settings)
            answerer = Answerer(_ForcedMode(pipe.retriever, req.mode), pipe.answerer.llm, pipe.cfg)
        ans = answerer.ask(req.question, verify=req.verify, check_completeness=req.check_completeness,
                           min_confidence=req.min_confidence)
    except LLMError as e:
        raise HTTPException(503, f"LLM unavailable: {e}")
    out = ans.to_dict()
    out["mode"] = req.mode
    return out


@app.post("/v1/retrieve", response_model=RetrieveResponse, tags=["qa"])
def retrieve(req: RetrieveRequest) -> dict:
    """Retrieval only, no LLM. Used by the dashboard for the hybrid vs dense-only comparison."""
    if req.mode not in MODES:
        raise HTTPException(422, f"mode must be one of {MODES}")
    res = _pipe().retriever.retrieve(req.question, mode=req.mode, rerank=req.rerank, top_n=req.top_n)
    return {"question": req.question, "mode": res.mode, "reranked": res.reranked,
            "results": [asdict(c) for c in res.results]}


@app.get("/v1/documents", response_model=list[DocumentOut], tags=["documents"])
def list_documents() -> list[dict]:
    """Indexed documents with chunk counts. Chunk ids look like <doc_id>:<strategy>:<i>."""
    pipe = _pipe()
    ids, _ = pipe.index._all()
    counts: dict[str, int] = defaultdict(int)
    strategy: dict[str, str] = {}
    for cid in ids:
        parts = cid.split(":")
        counts[parts[0]] += 1
        strategy[parts[0]] = parts[1] if len(parts) > 1 else ""
    names = _doc_names(pipe)
    return sorted(({"doc_id": d, "source": names.get(d, d), "strategy": strategy[d], "n_chunks": n}
                   for d, n in counts.items()), key=lambda r: r["source"])


@app.post("/v1/ingest", response_model=IngestResponse, status_code=201, tags=["documents"])
def ingest(file: UploadFile = File(..., description="md, txt, html or pdf"),
           strategy: str | None = Form(None, description=f"One of {STRATEGIES}. Default: the server's strategy. "
                                                         "Use the same strategy as existing documents.")) -> dict:
    pipe = _pipe()
    name = Path(file.filename or "upload").name
    if Path(name).suffix.lower() not in ALLOWED_EXT:
        raise HTTPException(415, f"Unsupported file type. Allowed: {sorted(ALLOWED_EXT)}")
    if strategy is not None and strategy not in STRATEGIES:
        raise HTTPException(422, f"strategy must be one of {STRATEGIES}")

    limit = int(os.getenv("RAG_MAX_UPLOAD_MB", "20")) * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File larger than {limit // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(400, "Empty file")

    with tempfile.TemporaryDirectory() as tmp:     # keep the original filename: the loader picks the parser by suffix
        path = Path(tmp) / name
        path.write_bytes(data)
        try:
            with state.write_lock:                 # Chroma and BM25 must be written by one request at a time
                rep = pipe.ingest_file(path, strategy)
        except RuntimeError as e:                  # e.g. embedding-model mismatch, scanned PDF without text
            raise HTTPException(422, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))
    return asdict(rep)
