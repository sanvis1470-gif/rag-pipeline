"""The four per-case metrics (plus gate behaviour):

  answer correctness  - LLM judge against the golden answer (deterministic refusal check for unanswerable cases)
  faithfulness        - are the answer's claims supported by ANY of the retrieved blocks?
  retrieval relevance - did the retrieved chunks contain the golden evidence?
  citation accuracy   - does each cited block really support the claim it is attached to?
"""
from __future__ import annotations

import re

from .answering import CITE_RE, Claim, RagAnswer, _claim_matches_evidence, context_margin, verify_claims
from .indexes import STOPWORDS
from .config import Config
from .confidence import retrieval_confidence
from .golden import ANSWERABLE, norm
from .llm import LLM, parse_json
from .prompts import AMBIGUITY_SYSTEM, AMBIGUITY_USER, CORRECTNESS_SYSTEM, CORRECTNESS_USER
from .retrieval import Retriever


# ----------------------------------------------------------------------------- correctness
def answer_contains_reference(reference: str, answer: str, question: str) -> bool:
    """Deterministic double-check for the grader. Long references: every key word, number and negation of the
    reference must appear in the answer. Short references ("None.", "Append mode."): the key word the question does
    not already contain must appear in a short answer that does not say 'not found'. Short references are matched
    on one word, so this only ever overrules a 'not correct' verdict, never grants credit on its own."""
    toks = re.findall(r"\w+", reference.lower())
    if len(toks) > 3:
        return _claim_matches_evidence(reference, answer, question)
    asked = set(re.findall(r"\w+", question.lower()))
    required = [t for t in toks if len(t) > 1 and t not in STOPWORDS and t not in asked]
    if not required or len(answer.split()) > 60 or "not found in the context" in answer.lower():
        return False
    present = set(re.findall(r"\w+", answer.lower()))
    return all(t in present for t in required)


def score_correctness(llm: LLM, case: dict, ans: RagAnswer) -> dict:
    """score 0..1 plus verdict and reason."""
    declined = ans.status == "insufficient_evidence"
    cat = case["category"]
    if cat == "unanswerable":                       # the right behaviour is to decline
        return {"score": 1.0 if declined else 0.0, "verdict": "declined" if declined else "answered_anyway",
                "reason": "" if declined else case.get("why", "")}
    if cat == "ambiguous":
        if declined:                                # declining is a safe way to handle an unclear question
            return {"score": 1.0, "verdict": "declined", "reason": "declined instead of guessing"}
        readings = "\n".join(f"- {r}" for r in case.get("readings", []))
        data = parse_json(llm.complete(AMBIGUITY_SYSTEM, AMBIGUITY_USER.format(
            question=case["question"], readings=readings, answer=CITE_RE.sub("", ans.answer)), json_mode=True))
        ok = str((data or {}).get("verdict", "")).lower().startswith("handled")
        return {"score": 1.0 if ok else 0.0, "verdict": "handled" if ok else "not_handled",
                "reason": str((data or {}).get("reason", "")) or "judge returned no reason"}
    if declined:
        return {"score": 0.0, "verdict": "false_refusal", "reason": "declined an answerable question"}
    data = parse_json(llm.complete(CORRECTNESS_SYSTEM, CORRECTNESS_USER.format(
        question=case["question"], reference=case["reference_answer"], answer=CITE_RE.sub("", ans.answer)),
        json_mode=True))
    verdict = str((data or {}).get("verdict", "")).lower().replace(" ", "_")
    verdict = ("correct" if verdict == "correct" else "partially_correct" if verdict.startswith("partial")
               else "incorrect")
    reason = str((data or {}).get("reason", "")) or "judge returned no reason"
    answer_text = CITE_RE.sub("", ans.answer)
    if verdict != "correct" and answer_contains_reference(case["reference_answer"], answer_text, case["question"]):
        # Deterministic double-check, same idea as for citations: if the answer contains every key word of the
        # reference (numbers and negation agreeing), a "not correct" verdict is a grading error.
        return {"score": 1.0, "verdict": "correct", "overridden": True,
                "reason": f"the answer contains every key fact of the reference (judge said {verdict}: {reason})"}
    return {"score": {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}[verdict], "verdict": verdict,
            "reason": reason}


# ---------------------------------------------------------------------------- faithfulness
def faithfulness(llm: LLM, ans: RagAnswer, question: str) -> float | None:
    """Share of claims supported by at least one retrieved block, whatever block the model cited.
    (Citation accuracy asks the stricter question: is the CITED block the one that supports it?)"""
    if ans.status != "answered" or not ans.claims:
        return None
    by_n = {s.n: s for s in ans.sources}
    points: list[float] = []
    for ck in ans.claims:
        if ck.status in ("verified", "miscited"):           # supported (possibly by a different block than cited)
            points.append(1.0)
        elif ck.status == "partial":
            points.append(0.5)
        else:                                               # unsupported / uncited / unchecked: look in every block
            chk = verify_claims(llm, [Claim(ck.claim, list(by_n), ck.raw)], by_n, question, rescue=False)[0]
            points.append({"verified": 1.0, "partial": 0.5}.get(chk.status, 0.0))
    return sum(points) / len(points)


# ------------------------------------------------------------------------- citation accuracy
def citation_accuracy(ans: RagAnswer) -> float | None:
    """Over every (claim, cited block) pair: supported = 1, partially supported = 0.5, anything else = 0
    (including citations to blocks that do not exist). Pairs the judge could not assess are left out."""
    points = []
    for ck in ans.claims:
        for n in ck.citations:
            verdict = ck.verdicts.get(n)
            if verdict is None or verdict == "unknown":
                continue
            points.append({"supported": 1.0, "partially_supported": 0.5}.get(verdict, 0.0))
    return sum(points) / len(points) if points else None


# --------------------------------------------------------------------- retrieval relevance
def _has(text: str, phrase: str) -> bool:
    return norm(phrase) in norm(text)


def retrieval_metrics(retriever: Retriever, cfg: Config, case: dict) -> dict:
    """Needs no LLM. Measured on the top-k reranked chunks (no cutoff) and on the context the answer would
    actually receive (after the score cutoff). Also reports the gate decision the answerer would make."""
    top = retriever.retrieve(case["question"], mode="hybrid", rerank=True, top_n=cfg.rerank_top_n)
    ctx = retriever.retrieve(case["question"], mode="hybrid", rerank=True, top_n=cfg.rerank_top_n,
                             score_margin=context_margin(cfg, case["question"]))
    conf = retrieval_confidence([c.rerank_score for c in ctx.results], ctx.score_kind)
    out = {"retrieval_confidence": conf, "gate_declines": (not ctx.results) or conf < cfg.min_retrieval_confidence,
           "n_context": len(ctx.results)}
    evidence = case.get("gold_evidence") or []
    if case["category"] in ANSWERABLE and evidence:
        found_top = [any(_has(c.text, e) for c in top.results) for e in evidence]
        found_ctx = [any(_has(c.text, e) for c in ctx.results) for e in evidence]
        out.update(
            recall_at_k=sum(found_top) / len(evidence),
            hit_at_1=1.0 if top.results and any(_has(top.results[0].text, e) for e in evidence) else 0.0,
            ctx_recall=sum(found_ctx) / len(evidence),
            ctx_precision=(sum(any(_has(c.text, e) for e in evidence) for c in ctx.results) / len(ctx.results))
            if ctx.results else 0.0)
    return out
