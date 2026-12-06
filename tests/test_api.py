"""API tests: offline (hash embedder, lexical reranker, fake LLM). Needs: pip install httpx"""
import pytest
from fastapi.testclient import TestClient

from rag import api
from rag.config import Config
from rag.embeddings import HashEmbedder
from rag.llm import FakeLLM
from rag.pipeline import Pipeline
from rag.rerankers import LexicalOverlapReranker

DOC = (b"# How the web works\n\n## HTTP\nThe server replies with a status code.\n"
       b"200 means the request succeeded.\n404 means the server could not find the requested page.\n"
       b"500 means something went wrong on the server itself.\n")
Q = "what does a 404 status code mean"


def _handler(system: str, user: str, json_mode: bool) -> str:
    return "The 404 status code means the server could not find the requested page [1]."


@pytest.fixture
def client(tmp_path):
    pipe = Pipeline(Config(data_dir=tmp_path / "data"), embedder=HashEmbedder(),
                    reranker=LexicalOverlapReranker(), llm=FakeLLM(_handler))
    api.state.pipe = pipe
    with TestClient(api.app) as c:
        yield c
    api.state.pipe = None


def _ingest(client, name="how_the_web_works.md", data=DOC):
    return client.post("/v1/ingest", files={"file": (name, data)})


def test_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["chunks"] == 0


def test_ingest_and_list(client):
    r = _ingest(client)
    assert r.status_code == 201 and r.json()["n_inserted"] > 0
    docs = client.get("/v1/documents").json()
    assert [d["source"] for d in docs] == ["how_the_web_works.md"]
    assert docs[0]["n_chunks"] == r.json()["n_inserted"]


def test_reupload_replaces_not_duplicates(client):
    _ingest(client)
    _ingest(client)
    assert len(client.get("/v1/documents").json()) == 1


def test_rejects_bad_type_and_empty(client):
    assert _ingest(client, "x.exe", b"abc").status_code == 415
    assert _ingest(client, "x.md", b"").status_code == 400
    assert client.post("/v1/ingest", files={"file": ("a.md", DOC)}, data={"strategy": "nope"}).status_code == 422


def test_ask_answered(client):
    _ingest(client)
    j = client.post("/v1/ask", json={"question": Q, "verify": False, "check_completeness": False,
                                     "min_confidence": 0.0}).json()
    assert j["status"] == "answered" and "[1]" in j["answer"]
    assert j["sources"] and j["mode"] == "hybrid" and "composite" in j["confidence"]


def test_ask_declines_without_calling_llm(client):
    _ingest(client)
    j = client.post("/v1/ask", json={"question": Q, "min_confidence": 1.0}).json()
    assert j["status"] == "insufficient_evidence"
    assert j["not_found"] and j["claims"] == []


def test_ask_dense_mode(client):
    _ingest(client)
    r = client.post("/v1/ask", json={"question": Q, "mode": "dense", "verify": False,
                                     "check_completeness": False, "min_confidence": 0.0})
    assert r.status_code == 200 and r.json()["mode"] == "dense"


def test_retrieve_dense_without_rerank(client):
    _ingest(client)
    j = client.post("/v1/retrieve", json={"question": Q, "mode": "dense", "rerank": False}).json()
    assert j["reranked"] is False and j["results"][0]["dense_score"] is not None


def test_validation(client):
    assert client.post("/v1/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/v1/retrieve", json={"question": Q, "mode": "bogus"}).status_code == 422
