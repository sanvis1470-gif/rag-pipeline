"""Streamlit dashboard for the RAG API.   streamlit run dashboard/app.py   (env: RAG_API_URL)"""
import os

import requests
import streamlit as st

API = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")
st.set_page_config(page_title="RAG dashboard", layout="wide")


def call(method: str, path: str, **kw):
    try:
        r = requests.request(method, API + path, timeout=kw.pop("timeout", 300), **kw)
        if not r.ok:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            st.error(f"{r.status_code}: {detail}")
            return None
        return r.json()
    except requests.RequestException as e:
        st.error(f"Cannot reach the API at {API}: {e}")
        return None


def bar(label: str, value):
    if value is None:
        st.caption(f"{label}: not measured")
    else:
        st.progress(min(max(float(value), 0.0), 1.0), text=f"{label}: {value:.2f}")


def where(s: dict) -> str:
    page = f" p{s['page']}" if s.get("page", -1) and s["page"] > 0 else ""
    return f"{s['source']}{page}" + (f" › {s['heading']}" if s.get("heading") else "")


def show_answer(ans: dict, key: str = "main"):
    if ans["status"] == "insufficient_evidence":
        st.warning("The documents don't contain enough to answer this. No answer was written.")
        if ans.get("found"):
            st.markdown("**What the system found**")
            for f in ans["found"]:
                st.write("• " + f)
        st.markdown("**What it couldn't find**")
        st.write(ans.get("not_found") or "-")
        if ans.get("suggested_documents"):
            st.markdown("**Documents worth checking by hand**")
            st.dataframe(
                [{"document": d["source"], "sections": ", ".join(d["sections"]), "relevance": d["best_relevance"]}
                 for d in ans["suggested_documents"]], hide_index=True, width="stretch")
    else:
        cov = ans["confidence"]["coverage"]
        if cov is not None and cov < 0.5:
            st.error("Most claims in this answer could not be verified against the retrieved documents. "
                     "The model may be answering from its own knowledge. Treat this answer as unreliable.")
        st.markdown(ans["flagged_answer"])
        st.caption("[n?] = citation not supported, [n~] = partially supported")
        if ans.get("missing_info"):
            st.info("Not in the documents: " + "; ".join(ans["missing_info"]))

        # clickable citations: pick one to read the source with the judged evidence highlighted
        cited = sorted({n for c in ans["claims"] for n in c["citations"]})
        if cited:
            st.markdown("**Citations** (click to inspect)")
            cols = st.columns(min(len(cited), 8))
            for i, n in enumerate(cited):
                src = next((s for s in ans["sources"] if s["n"] == n), None)
                if cols[i % len(cols)].button(f"[{n}] {src['source'] if src else ''}", key=f"{key}-cite-{n}"):
                    st.session_state[f"{key}-sel"] = n
            sel = st.session_state.get(f"{key}-sel")
            src = next((s for s in ans["sources"] if s["n"] == sel), None)
            if src:
                text = src["text"]
                for c in ans["claims"]:
                    ev = c.get("evidence", {}).get(str(sel))
                    if ev and ev in text:
                        text = text.replace(ev, f"**{ev}**")
                with st.container(border=True):
                    st.caption(f"[{src['n']}] {where(src)}  ·  relevance {src['relevance']:.2f}")
                    st.markdown(text)

    st.subheader("Confidence")
    conf = ans["confidence"]
    c1, c2 = st.columns([1, 3])
    c1.metric(conf["label"].upper(), f"{conf['composite']:.2f}")
    with c2:
        bar("Retrieval", conf["retrieval"])
        bar("Citation coverage", conf["coverage"])
        bar("Completeness", conf["completeness"])
    if conf.get("missing_parts"):
        st.caption("Unaddressed parts: " + "; ".join(conf["missing_parts"]))

    if ans["claims"]:
        with st.expander("Claim-by-claim verification"):
            st.dataframe(
                [{"claim": c["claim"], "citations": c["citations"], "status": c["status"],
                  "reason": "; ".join(c["reasons"].values())} for c in ans["claims"]],
                hide_index=True, width="stretch")

    if ans["sources"]:
        st.subheader("Retrieved chunks (ranked by relevance)")
        for s in sorted(ans["sources"], key=lambda s: -s["relevance"]):
            with st.expander(f"[{s['n']}] {where(s)}  ·  {s['relevance']:.2f}"):
                st.text(s["text"])


def chunk_card(c: dict, rank: int, only_here: bool):
    scores = [f"rerank {c['rerank_score']:.2f}" if c.get("rerank_score") is not None else None,
              f"rrf {c['rrf_score']:.4f}" if c.get("rrf_score") else None,
              f"cosine {c['dense_score']:.3f}" if c.get("dense_score") is not None else None,
              f"bm25 {c['sparse_score']:.2f}" if c.get("sparse_score") is not None else None]
    tag = "  🔸 only in this list" if only_here else ""
    with st.expander(f"{rank}. {where(c)}{tag}"):
        st.caption(" · ".join(s for s in scores if s))
        st.text(c["text"])


def example_buttons(key: str, examples: list[str]):
    """One-click example questions: they fill the text box, so nothing has to be typed."""
    st.caption("Or click an example:")
    cols = st.columns(len(examples))
    for i, (col, ex) in enumerate(zip(cols, examples)):
        col.button(ex, key=f"{key}-ex-{i}", on_click=st.session_state.__setitem__, args=(key, ex))


tab_ask, tab_cmp, tab_docs = st.tabs(["Ask", "Hybrid vs dense", "Documents"])

with tab_ask:
    q = st.text_input("Question", key="q_ask", placeholder="e.g. what does a 404 status code mean")
    example_buttons("q_ask", ["what does a 404 status code mean", "how does the TCP handshake work"])
    if st.button("Ask", type="primary"):
        if not q.strip():
            st.warning("Type a question (or click an example) first.")
        else:
            with st.spinner("Retrieving, answering and verifying citations..."):
                st.session_state["ans"] = call("POST", "/v1/ask", json={"question": q})
                st.session_state.pop("main-sel", None)
    if st.session_state.get("ans"):
        show_answer(st.session_state["ans"])

with tab_cmp:
    q2 = st.text_input("Question", key="q_cmp", placeholder="e.g. idx_students_email")
    example_buttons("q_cmp", ["idx_students_email", "what does a 404 status code mean"])
    rerank_dense = st.checkbox("Also rerank the dense-only list", value=False)
    if st.button("Compare retrieval"):
        if not q2.strip():
            st.warning("Type a question (or click an example) first.")
        else:
            with st.spinner("Retrieving..."):
                h = call("POST", "/v1/retrieve", json={"question": q2, "mode": "hybrid", "rerank": True})
                d = call("POST", "/v1/retrieve", json={"question": q2, "mode": "dense", "rerank": rerank_dense})
            st.session_state["cmp"] = (h, d) if h and d else None
    if st.session_state.get("cmp"):
        h, d = st.session_state["cmp"]
        hid, did = {c["id"] for c in h["results"]}, {c["id"] for c in d["results"]}
        left, right = st.columns(2)
        with left:
            st.subheader("Hybrid + rerank")
            for i, c in enumerate(h["results"], 1):
                chunk_card(c, i, c["id"] not in did)
        with right:
            st.subheader("Dense only" + (" + rerank" if rerank_dense else ""))
            for i, c in enumerate(d["results"], 1):
                chunk_card(c, i, c["id"] not in hid)
        if st.button("Generate both answers"):
            with st.spinner("Generating..."):
                a1 = call("POST", "/v1/ask", json={"question": q2, "mode": "hybrid"})
                a2 = call("POST", "/v1/ask", json={"question": q2, "mode": "dense"})
            for col, title, a in ((left, "Hybrid answer", a1), (right, "Dense answer", a2)):
                if a:
                    col.markdown(f"**{title}** ({a['status']}, confidence {a['confidence']['composite']:.2f})")
                    col.write(a["flagged_answer"])

with tab_docs:
    docs = call("GET", "/v1/documents")
    if docs is not None:
        st.dataframe(docs, hide_index=True, width="stretch")
    up = st.file_uploader("Add a document", type=["md", "txt", "html", "htm", "pdf"])
    if up and st.button("Ingest"):
        with st.spinner("Chunking and embedding..."):
            res = call("POST", "/v1/ingest", files={"file": (up.name, up.getvalue())})
        if res:
            st.success(f"{res['source']}: {res['n_inserted']} chunks inserted, {res['n_duplicates']} duplicates skipped")
            st.rerun()
