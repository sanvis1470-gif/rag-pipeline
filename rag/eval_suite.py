"""The Phase 4 evaluation suite: run the golden dataset, summarize, report, catch regressions, compare chunkers."""
from __future__ import annotations

import json
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from typing import TYPE_CHECKING

from .golden import ANSWERABLE, CATEGORIES
from .llm import CachedLLM

if TYPE_CHECKING:                       # heavy imports (ChromaDB, ...) stay out of read-only commands such as eval-show
    from .pipeline import Pipeline

# (summary key, label, higher is better)
METRICS = [
    ("correctness_answerable", "Answer correctness (answerable questions)", True),
    ("faithfulness", "Faithfulness (claims grounded in retrieved context)", True),
    ("citation_accuracy", "Citation accuracy (cited block supports the claim)", True),
    ("refusal_accuracy", "Refusal accuracy (unanswerable questions declined)", True),
    ("false_refusal_rate", "False refusal rate (answerable questions declined)", False),
    ("ambiguity_handled", "Ambiguity handled", True),
    ("recall_at_k", "Retrieval recall@5 (gold evidence in top 5)", True),
    ("hit_at_1", "Retrieval hit@1 (top chunk has gold evidence)", True),
    ("ctx_recall", "Context recall (gold evidence in the LLM's context)", True),
    ("ctx_precision", "Context precision (context chunks with gold evidence)", True),
    ("gate_refusal_accuracy", "Gate refusal accuracy (retrieval-only)", True),
    ("gate_false_refusal_rate", "Gate false refusal rate (retrieval-only)", False),
]
LABELS = {k: (label, hi) for k, label, hi in METRICS}
KEY_METRICS = ["correctness_answerable", "faithfulness", "citation_accuracy", "refusal_accuracy",
               "false_refusal_rate", "ambiguity_handled", "recall_at_k", "hit_at_1", "ctx_recall", "ctx_precision",
               "gate_refusal_accuracy", "gate_false_refusal_rate"]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def enable_cache(pipe: Pipeline) -> CachedLLM:
    """Wrap the answer/judge LLM in an on-disk cache so interrupted or repeated runs are cheap."""
    cfg = pipe.cfg
    cached = CachedLLM(pipe.answerer.llm, cfg.data_dir / "llm_cache.jsonl", tag=f"{cfg.llm_provider}:{cfg.llm_model}")
    pipe.answerer._llm = cached
    return cached


# --------------------------------------------------------------------------------- running
def run_suite(pipe: Pipeline, cases: list[dict], retrieval_only: bool = False, progress=None) -> list[dict]:
    from .metrics import citation_accuracy, faithfulness, retrieval_metrics, score_correctness
    rows = []
    for i, case in enumerate(cases, 1):
        t0 = time.time()
        row = {"id": case["id"], "category": case["category"], "question": case["question"],
               "retrieval": retrieval_metrics(pipe.retriever, pipe.cfg, case)}
        if not retrieval_only:
            llm = pipe.answerer.llm
            ans = pipe.answerer.ask(case["question"])
            row.update(status=ans.status, answer=ans.answer, confidence=ans.confidence.composite,
                       correctness=score_correctness(llm, case, ans),
                       faithfulness=faithfulness(llm, ans, case["question"]),
                       citation_accuracy=citation_accuracy(ans),
                       claims=[{"claim": c.claim, "status": c.status, "cites": c.citations} for c in ans.claims])
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        if progress:
            progress(f"[{i}/{len(cases)}] {case['id']} {case['category']:<12} {row['seconds']:>5.1f}s")
    return rows


def summarize(rows: list[dict], retrieval_only: bool = False) -> dict:
    answerable = [r for r in rows if r["category"] in ANSWERABLE]
    unanswerable = [r for r in rows if r["category"] == "unanswerable"]
    scored = [r["retrieval"] for r in answerable if "recall_at_k" in r["retrieval"]]
    s = {"n": len(rows), "n_by_category": dict(Counter(r["category"] for r in rows)),
         "recall_at_k": _mean(x["recall_at_k"] for x in scored), "hit_at_1": _mean(x["hit_at_1"] for x in scored),
         "ctx_recall": _mean(x["ctx_recall"] for x in scored), "ctx_precision": _mean(x["ctx_precision"] for x in scored),
         "gate_refusal_accuracy": _mean(1.0 if r["retrieval"]["gate_declines"] else 0.0 for r in unanswerable),
         "gate_false_refusal_rate": _mean(1.0 if r["retrieval"]["gate_declines"] else 0.0 for r in answerable)}
    if not retrieval_only:
        s.update(
            correctness_answerable=_mean(r["correctness"]["score"] for r in answerable),
            correctness_by_category={c: _mean(r["correctness"]["score"] for r in rows if r["category"] == c)
                                     for c in CATEGORIES},
            refusal_accuracy=_mean(r["correctness"]["score"] for r in unanswerable),
            false_refusal_rate=_mean(1.0 if r["status"] == "insufficient_evidence" else 0.0 for r in answerable),
            ambiguity_handled=_mean(r["correctness"]["score"] for r in rows if r["category"] == "ambiguous"),
            faithfulness=_mean(r["faithfulness"] for r in rows),
            citation_accuracy=_mean(r["citation_accuracy"] for r in rows),
            judge_overrides=sum(1 for r in rows if r["correctness"].get("overridden")),
            avg_confidence_answerable=_mean(r["confidence"] for r in answerable),
            avg_confidence_unanswerable=_mean(r["confidence"] for r in unanswerable),
            avg_seconds=_mean(r["seconds"] for r in rows))
    return s


# -------------------------------------------------------------------------------- reporting
def _f(v, digits=2):
    return "n/a" if v is None else f"{v:.{digits}f}"


def retrieval_issues(rows: list[dict]) -> list[str]:
    """Problems visible without any LLM: evidence not retrieved, evidence lost to the score cutoff, wrong gate decisions."""
    out = []
    for r in rows:
        ret = r["retrieval"]
        conf = ret["retrieval_confidence"]
        if r["category"] in ANSWERABLE:
            if ret.get("recall_at_k", 1.0) < 1.0:
                out.append(f"[{r['id']}] gold evidence missing from the top 5 (recall {ret['recall_at_k']:.2f}): {r['question']}")
            if ret.get("ctx_recall", 1.0) < ret.get("recall_at_k", 1.0):
                out.append(f"[{r['id']}] score cutoff removed gold evidence from the context "
                           f"(recall {ret['recall_at_k']:.2f} -> {ret['ctx_recall']:.2f}): {r['question']}")
            if ret["gate_declines"]:
                out.append(f"[{r['id']}] gate would wrongly decline (retrieval confidence {conf:.2f}): {r['question']}")
        elif r["category"] == "unanswerable" and not ret["gate_declines"]:
            out.append(f"[{r['id']}] gate would not decline (retrieval confidence {conf:.2f}): {r['question']}")
    return out


def failures(rows: list[dict], retrieval_only: bool, limit: int = 15) -> list[str]:
    if retrieval_only:
        return retrieval_issues(rows)[:limit]
    out = [f"[{r['id']}] {r['correctness']['verdict']}: {r['question']}  -> {r['correctness']['reason']}"
           for r in rows if r["correctness"]["score"] < 1.0]
    return out[:limit]


def format_suite(summary: dict, rows: list[dict], retrieval_only: bool = False) -> str:
    cats = ", ".join(f"{c} {n}" for c, n in summary["n_by_category"].items())
    lines = [f"Evaluation suite: {summary['n']} cases ({cats})" + ("  [retrieval-only: no LLM calls]" if retrieval_only else ""), ""]
    lines.append("Metric".ljust(58) + "value")
    lines.append("-" * 66)
    for key, label, _ in METRICS:
        if summary.get(key) is not None:
            lines.append(label.ljust(58) + _f(summary[key]))
    if not retrieval_only:
        lines += ["", "Answer correctness by category:"]
        for c, v in summary["correctness_by_category"].items():
            lines.append(f"  {c:<14}{_f(v)}   ({summary['n_by_category'].get(c, 0)} cases)")
        if summary.get("judge_overrides"):
            lines += ["", f"{summary['judge_overrides']} correctness verdict(s) were corrected by the deterministic check "
                          "(the answer contains every key fact of the reference); see `eval-show`."]
        lines += ["", f"Mean confidence: answerable {_f(summary['avg_confidence_answerable'])}, "
                      f"unanswerable {_f(summary['avg_confidence_unanswerable'])}; "
                      f"average {_f(summary['avg_seconds'], 1)} s per question"]
    fails = failures(rows, retrieval_only)
    lines += ["", "Cases to look at:" if fails else "No failing cases."]
    lines += [f"  {x}" for x in fails]
    if not retrieval_only:
        weak = [f"[{r['id']}] {c['status'].upper()}: {c['claim']}  (cites: {','.join(map(str, c['cites'])) or 'none'})"
                for r in rows for c in r.get("claims", []) if c["status"] != "verified"]
        if weak:
            lines += ["", "Claims that were not verified (see `eval-show --id <ID>` for the details):"]
            lines += [f"  {x}" for x in weak[:15]]
        issues = retrieval_issues(rows)[:15]
        if issues:
            lines += ["", "Retrieval and gate issues:"] + [f"  {x}" for x in issues]
    return "\n".join(lines)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def run_meta(pipe: Pipeline, retrieval_only: bool, strategy: str | None = None) -> dict:
    c = pipe.cfg
    return {"timestamp": datetime.now().isoformat(timespec="seconds"), "git_commit": _git_commit(),
            "strategy": strategy or detect_strategy(pipe), "retrieval_only": retrieval_only,
            "embedding_model": c.embedding_model, "reranker": c.reranker_model,
            "llm": None if retrieval_only else f"{c.llm_provider}:{c.llm_model}",
            "weights": [c.dense_weight, c.sparse_weight], "score_margin": c.answer_score_margin,
            "min_retrieval_confidence": c.min_retrieval_confidence}


def save_report(report_dir: str | Path, label: str, summary: dict, rows: list[dict], meta: dict,
                retrieval_only: bool) -> Path:
    d = Path(report_dir)
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = d / f"{label}_{stamp}.json"
    path.write_text(json.dumps({"meta": meta, "summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    md = [f"# Evaluation report: {label}", "", f"- run: {meta['timestamp']}, commit `{meta['git_commit']}`, chunking `{meta['strategy']}`",
          f"- models: embeddings `{meta['embedding_model']}`, reranker `{meta['reranker']}`, LLM `{meta['llm']}`", "",
          "```", format_suite(summary, rows, retrieval_only), "```"]
    path.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    return path


def compare_to_baseline(summary: dict, baseline: dict, max_drop: float = 0.05) -> tuple[list[str], list[str]]:
    """Return (report lines, names of regressed metrics). A metric regresses if it got worse by more than max_drop."""
    lines = ["Metric".ljust(58) + "baseline    now   change"]
    regressed = []
    for key in KEY_METRICS:
        base, now = baseline.get(key), summary.get(key)
        if base is None or now is None:
            continue
        label, higher = LABELS[key]
        delta = now - base
        bad = (-delta if higher else delta) > max_drop
        if bad:
            regressed.append(key)
        lines.append(f"{label[:56]:<58}{base:>8.2f} {now:>6.2f} {delta:+7.2f}" + ("   REGRESSION" if bad else ""))
    return lines, regressed


# ---------------------------------------------------------------------- chunking comparison
def detect_strategy(pipe: Pipeline) -> str:
    if pipe.index.count() == 0:
        return pipe.cfg.strategy
    return pipe.index.col.get(include=["metadatas"], limit=1)["metadatas"][0]["strategy"]


def compare_chunking(pipe: Pipeline, cases: list[dict], strategies: list[str], retrieval_only: bool = False,
                     progress=None) -> dict:
    """Rebuild the index with each strategy and run the same suite. The original strategy is restored at the end."""
    original = detect_strategy(pipe)
    results: dict[str, dict] = {}
    try:
        for strat in strategies:
            if progress:
                progress(f"== chunking strategy: {strat} ==")
            pipe.reindex(strat)
            metas = pipe.index.col.get(include=["metadatas"])["metadatas"]
            stats = {"chunks": len(metas), "avg_chars": sum(m["char_count"] for m in metas) / max(len(metas), 1)}
            rows = run_suite(pipe, cases, retrieval_only, progress)
            results[strat] = {"summary": summarize(rows, retrieval_only), "rows": rows, "stats": stats}
    finally:
        pipe.reindex(original)
    return results


def format_chunking_report(results: dict, meta: dict, retrieval_only: bool) -> str:
    strategies = list(results)
    present = [(k, label, hi) for k, label, hi in METRICS
               if any(results[s]["summary"].get(k) is not None for s in strategies)]
    wins = Counter()
    lines = ["# Chunking strategy comparison", "",
             f"Same {results[strategies[0]]['summary']['n']}-case golden dataset run against each strategy "
             f"(commit `{meta['git_commit']}`, {meta['timestamp']}).", "",
             f"Models: embeddings `{meta['embedding_model']}`, reranker `{meta['reranker']}`, LLM `{meta['llm']}`." +
             ("  Retrieval-only run: no answer-quality metrics." if retrieval_only else ""), "",
             "## Index", "", "| strategy | chunks | avg chunk size (chars) |", "|---|---|---|"]
    lines += [f"| {s} | {results[s]['stats']['chunks']} | {results[s]['stats']['avg_chars']:.0f} |" for s in strategies]
    lines += ["", "## Metrics (best value in bold)", "", "| metric | " + " | ".join(strategies) + " | winner |",
              "|---|" + "---|" * (len(strategies) + 1)]
    for key, label, higher in present:
        vals = {s: results[s]["summary"].get(key) for s in strategies}
        have = {s: v for s, v in vals.items() if v is not None}
        best = (max if higher else min)(have.values())
        tied = [s for s, v in have.items() if abs(v - best) < 0.005]
        winner = "tie" if len(tied) == len(have) else ", ".join(tied)
        if len(tied) < len(have):
            for s in tied:
                wins[s] += 1
        cells = [f"**{v:.2f}**" if v is not None and abs(v - best) < 0.005 else _f(v) for v in vals.values()]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {winner} |")
    if not retrieval_only:
        lines += ["", "## Answer correctness by question category", "", "| category | " + " | ".join(strategies) + " |",
                  "|---|" + "---|" * len(strategies)]
        for c in CATEGORIES:
            lines.append(f"| {c} | " + " | ".join(_f(results[s]["summary"]["correctness_by_category"].get(c)) for s in strategies) + " |")
    lines += ["", "## Wins (metrics where a strategy is strictly best or tied-best, ties across all strategies excluded)", ""]
    lines += [f"- {s}: {wins[s]} of {len(present)} metrics" for s in strategies]
    top = max(strategies, key=lambda s: wins[s])
    lines += ["", f"**Most metric wins: `{top}`.** Read the table before deciding: a strategy that wins on retrieval "
                  "can still lose on answer quality, and a one-case difference on a small dataset is noise."]
    return "\n".join(lines)


# ------------------------------------------------------------------------------- gate tuning
def gate_sweep(rows: list[dict], current: float, thresholds=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)) -> dict:
    """How would different min_retrieval_confidence values behave on this run's cases? Needs no models."""
    answerable = [r for r in rows if r["category"] in ANSWERABLE]
    unanswerable = [r for r in rows if r["category"] == "unanswerable"]
    conf = lambda r: r["retrieval"]["retrieval_confidence"]
    declines = lambda r, t: r["retrieval"]["n_context"] == 0 or conf(r) < t
    top_un = max(unanswerable, key=conf, default=None)
    low_an = sorted(answerable, key=conf)[:5]
    gap = (conf(low_an[0]) - conf(top_un)) if top_un and low_an else None
    suggested = round((conf(low_an[0]) + conf(top_un)) / 2, 3) if gap is not None and gap > 0 else None
    grid = set(thresholds) | {current} | ({suggested} if suggested is not None else set())
    table = [{"threshold": t,
              "refusal_accuracy": _mean(1.0 if declines(r, t) else 0.0 for r in unanswerable),
              "false_refusal_rate": _mean(1.0 if declines(r, t) else 0.0 for r in answerable)}
             for t in sorted(grid)]
    return {"current": current, "table": table, "highest_unanswerable": top_un, "lowest_answerable": low_an,
            "gap": gap, "suggested": suggested,
            "safe": [row["threshold"] for row in table if row["refusal_accuracy"] == 1.0]}


def format_gate_sweep(sweep: dict) -> str:
    lines = ["min_retrieval_confidence".ljust(26) + "unanswerable declined".rjust(24) + "answerable declined (false refusals)".rjust(40), "-" * 90]
    for row in sweep["table"]:
        mark = ("   <- current" if abs(row["threshold"] - sweep["current"]) < 1e-9 else
                "   <- midpoint of the gap" if sweep.get("suggested") is not None and abs(row["threshold"] - sweep["suggested"]) < 1e-9 else "")
        lines.append(f"{row['threshold']:<26.2f}{_f(row['refusal_accuracy']):>24}{_f(row['false_refusal_rate']):>40}{mark}")
    top = sweep["highest_unanswerable"]
    if top:
        lines += ["", f"Highest retrieval confidence among unanswerable cases: {top['retrieval']['retrieval_confidence']:.2f} "
                      f"[{top['id']}] {top['question']}"]
    lines += ["Lowest among answerable cases:"]
    lines += [f"  {r['retrieval']['retrieval_confidence']:.2f}  [{r['id']}] {r['question']}" for r in sweep["lowest_answerable"]]
    gap = sweep.get("gap")
    if gap is not None:
        if gap > 0:
            lines += ["", f"The two groups are separable by a gap of {gap:.2f}: a threshold anywhere inside it (midpoint "
                          f"{sweep['suggested']:.2f}) declines every unanswerable case and no answerable one."]
            if gap < 0.05:
                lines += ["That gap is too narrow to trust: one new question could land inside it."]
        else:
            lines += ["", "The groups overlap: no threshold separates them perfectly, so the gate trades false refusals against "
                          "answered-anyway cases. Improving retrieval confidence itself (reranker, chunking) is the other lever."]
    return "\n".join(lines)


# ------------------------------------------------------------------ inspecting one case
def format_case(row: dict, case: dict | None) -> str:
    """Everything the suite recorded for one case: use it to audit the judge's verdicts by hand."""
    ret = row["retrieval"]
    lines = [f"[{row['id']}] {row['category']}: {row['question']}", ""]
    if case and case.get("reference_answer"):
        lines += ["Reference answer:", f"  {case['reference_answer']}", ""]
    if case and case.get("gold_evidence"):
        lines += ["Gold evidence:"] + [f"  - {e}" for e in case["gold_evidence"]] + [""]
    if case and case.get("readings"):
        lines += ["Readings:"] + [f"  - {r}" for r in case["readings"]] + [""]
    if "answer" in row:
        lines += [f"System answer ({row['status']}, confidence {row['confidence']:.2f}):", f"  {row['answer']}", ""]
        c = row["correctness"]
        lines += [f"Judge: {c['verdict']} (score {c['score']:.1f}): {c['reason']}", ""]
        if row.get("claims"):
            lines += ["Claims:"] + [f"  [{x['status'].upper()}] {x['claim']}  (cites: {','.join(map(str, x['cites'])) or 'none'})"
                                    for x in row["claims"]]
        lines += ["", f"faithfulness {_f(row.get('faithfulness'))} | citation accuracy {_f(row.get('citation_accuracy'))}"]
    lines += ["", "Retrieval: " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in ret.items())]
    return "\n".join(lines)
