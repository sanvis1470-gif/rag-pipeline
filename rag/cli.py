from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .config import STRATEGIES, Config
from .loaders import SUPPORTED


def _expand(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        out += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED) if p.is_dir() else [p]
    return out


def _preview(text: str, limit: int = 250) -> str:
    text = " | ".join(line.strip() for line in text.splitlines() if line.strip())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " ..."          # cut at a word boundary, mark it


def main(argv: list[str] | None = None) -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(prog="rag")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--provider", choices=["local", "openai"], default="local")
    ap.add_argument("--model", default=None, help="embedding model name (default depends on provider)")
    ap.add_argument("--reranker-model", default=None,
                    help="cross-encoder used for reranking, e.g. BAAI/bge-reranker-base (default: ms-marco MiniLM)")
    ap.add_argument("--llm-provider", choices=["ollama", "openai", "custom"], default=None,
                    help="LLM that writes and checks answers (default: ollama, local and free)")
    ap.add_argument("--llm-model", default=None, help="e.g. llama3.2:3b (default depends on provider)")
    ap.add_argument("--llm-base-url", default=None, help="OpenAI-compatible endpoint (needed for --llm-provider custom)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="load, chunk, embed and index files/folders")
    p.add_argument("paths", nargs="+")
    p.add_argument("--strategy", choices=STRATEGIES, default="recursive")
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--chunk-overlap", type=int, default=200)

    p = sub.add_parser("reindex", help="re-chunk stored docs with a (different) strategy, no re-upload")
    p.add_argument("--strategy", choices=STRATEGIES, default="recursive")
    p.add_argument("--reparse", action="store_true", help="re-run loaders on the raw files first")

    p = sub.add_parser("search", help="sanity-check retrieval (dense and BM25 side by side)")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--full", action="store_true", help="print the whole chunk text")

    p = sub.add_parser("retrieve", help="hybrid retrieval: dense + BM25 -> RRF -> cross-encoder rerank")
    p.add_argument("query")
    p.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default="hybrid")
    p.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder")
    p.add_argument("--top-n", type=int, default=5)
    p.add_argument("--dense-weight", type=float, default=None)
    p.add_argument("--sparse-weight", type=float, default=None)
    p.add_argument("--margin", type=float, default=None,
                   help="drop results scoring more than this below the best reranker score (e.g. 5)")
    p.add_argument("--trace", action="store_true", help="also show every candidate before reranking")
    p.add_argument("--full", action="store_true", help="print whole chunk text")

    p = sub.add_parser("evaluate", help="dense vs sparse vs hybrid vs hybrid+rerank on labelled questions")
    p.add_argument("--questions", default="eval_hybrid.json")
    p.add_argument("--top-n", type=int, default=5)
    p.add_argument("--sweep", action="store_true", help="also sweep the dense/sparse weight ratio")
    p.add_argument("--margin", type=float, default=5.0, help="score margin used by the rerank+cutoff stage")

    p = sub.add_parser("ask", help="answer a question from your documents, with verified [n] citations")
    p.add_argument("question")
    p.add_argument("--no-verify", action="store_true", help="skip the citation judge (faster, no coverage score)")
    p.add_argument("--no-completeness", action="store_true", help="skip the completeness check")
    p.add_argument("--min-confidence", type=float, default=None, help="decline below this retrieval confidence (default 0.25)")
    p.add_argument("--json", action="store_true", help="print the structured response as JSON")
    p.add_argument("--show-context", action="store_true", help="always list the retrieved sources")

    p = sub.add_parser("evaluate-answers", help="check answers, citations and refusals on answerable + unanswerable questions")
    p.add_argument("--questions", default="eval_answers.json")
    p.add_argument("--verbose", action="store_true", help="list every claim that was not verified, with the judge's reason")

    for name, helptext in (("eval-suite", "run the golden dataset: correctness, faithfulness, retrieval relevance, citation accuracy"),
                           ("eval-chunking", "run the same suite across chunking strategies and write a comparison report")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--golden", default="eval_golden.json")
        p.add_argument("--retrieval-only", action="store_true", help="skip the LLM: retrieval relevance and gate only (fast)")
        p.add_argument("--limit", type=int, default=None, help="only the first N cases")
        p.add_argument("--category", action="append", choices=["lookup", "multi_hop", "unanswerable", "ambiguous"],
                       help="only these categories (repeatable)")
        p.add_argument("--no-cache", action="store_true", help="do not reuse cached LLM replies")
        p.add_argument("--report-dir", default="reports")
        if name == "eval-suite":
            p.add_argument("--label", default="suite")
            p.add_argument("--baseline", default=None, help="JSON report to compare against")
            p.add_argument("--max-drop", type=float, default=0.05, help="a key metric falling more than this is a regression")
            p.add_argument("--save-baseline", action="store_true", help="also write the result to <report-dir>/baseline.json")
            p.add_argument("--fail-on-regression", action="store_true", help="exit with status 1 if a key metric regressed")
        else:
            p.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))

    p = sub.add_parser("eval-show", help="show everything recorded for one golden case in a saved report (to audit the judge)")
    p.add_argument("--id", required=True, nargs="+", help="one or more case ids, e.g. L08 L25")
    p.add_argument("--report", default=None, help="a saved report JSON (default: the newest)")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--golden", default="eval_golden.json")

    p = sub.add_parser("gate-sweep", help="how would other min_retrieval_confidence thresholds behave? (reads a saved report, no models)")
    p.add_argument("--report", default=None, help="a reports/suite_*.json file (default: the newest one)")
    p.add_argument("--report-dir", default="reports")

    p = sub.add_parser("validate-golden", help="check that every golden case matches the stored documents")
    p.add_argument("--golden", default="eval_golden.json")

    p = sub.add_parser("compare", help="run eval questions against several chunking strategies")
    p.add_argument("--questions", default="eval_questions.json")
    p.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    p.add_argument("-k", type=int, default=5)

    sub.add_parser("stats")
    sub.add_parser("verify", help="check Chroma and BM25 hold the same chunk ids")

    a = ap.parse_args(argv)
    extra = {}
    dw, sw = getattr(a, "dense_weight", None), getattr(a, "sparse_weight", None)
    if dw is not None or sw is not None:                 # give one and the other defaults to the remainder
        extra["dense_weight"] = dw if dw is not None else 1 - sw
        extra["sparse_weight"] = sw if sw is not None else 1 - dw
    for attr in ("llm_provider", "llm_model", "llm_base_url", "reranker_model"):
        if getattr(a, attr, None) is not None:
            extra[attr] = getattr(a, attr)
    cfg = Config(data_dir=a.data_dir, **extra, embedding_provider=a.provider, embedding_model=a.model,
                 strategy=getattr(a, "strategy", "recursive"),
                 chunk_size=getattr(a, "chunk_size", 1000),
                 chunk_overlap=getattr(a, "chunk_overlap", 200))

    if a.cmd == "eval-show":
        import json
        from .eval_suite import format_case
        from .golden import load_golden
        path = Path(a.report) if a.report else None
        if path is None:                                   # newest report that includes answers (not retrieval-only)
            for f in sorted(Path(a.report_dir).glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
                if f.name.startswith(("baseline", "chunking")):
                    continue
                data = json.loads(f.read_text(encoding="utf-8"))
                if "rows" in data and not data.get("meta", {}).get("retrieval_only"):
                    path = f
                    break
        if path is None or not path.exists():
            raise SystemExit("No full report found. Run `python -m rag eval-suite` first.")
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        golden = load_golden(a.golden)
        print(f"Report: {path}\n")
        for case_id in a.id:
            row = next((r for r in rows if r["id"] == case_id), None)
            if row is None:
                print(f"{case_id} is not in this report. Cases there: {', '.join(r['id'] for r in rows)}\n")
                continue
            print(format_case(row, next((c for c in golden if c["id"] == case_id), None)) + "\n" + "=" * 70 + "\n")
        raise SystemExit(0)

    if a.cmd == "gate-sweep":
        import json
        from .eval_suite import format_gate_sweep, gate_sweep
        path = Path(a.report) if a.report else max(Path(a.report_dir).glob("suite_*.json"), key=lambda f: f.stat().st_mtime, default=None)
        if path is None or not path.exists():
            raise SystemExit("No report found. Run `python -m rag eval-suite --retrieval-only` first.")
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        print(f"Report: {path}\n\n" + format_gate_sweep(gate_sweep(rows, cfg.min_retrieval_confidence)))
        raise SystemExit(0)

    if a.cmd == "validate-golden":                      # needs no models: only the stored, parsed documents
        from .golden import load_golden, validate_golden
        from .store import DocumentStore
        docs = list(DocumentStore(cfg.raw_dir, cfg.processed_dir).iter_processed())
        cases = load_golden(a.golden)
        problems = validate_golden(cases, docs)
        print(f"{len(cases)} cases, {len(docs)} documents: " + ("valid" if not problems else f"{len(problems)} problems"))
        for pr in problems:
            print(" -", pr)
        raise SystemExit(1 if problems else 0)

    from .pipeline import Pipeline
    if a.cmd == "verify":
        idx = Pipeline(cfg, auto_repair=False).index
        ok = idx.is_in_sync()
        print(f"chroma={idx.count()} bm25={len(idx.bm25.ids)} in_sync={ok}")
        if not ok:
            print("BM25 is out of date (e.g. after a tokenizer change). Any other command, such as `stats`, rebuilds it.")
        return
    pipe = Pipeline(cfg)

    if a.cmd in ("ingest", "reindex"):
        reports = (pipe.ingest_many(_expand(a.paths), a.strategy) if a.cmd == "ingest"
                   else pipe.reindex(a.strategy, a.reparse))
        for r in reports:
            print(f"{r.source:40s} [{r.strategy}] chunks={r.n_chunks} inserted={r.n_inserted} dupes={r.n_duplicates}")
    elif a.cmd == "retrieve":
        res = pipe.retriever.retrieve(a.query, mode=a.mode, rerank=not a.no_rerank, top_n=a.top_n,
                                      score_margin=a.margin)
        dw, sw = res.weights
        stage = a.mode + ("" if a.mode != "hybrid" else f" (RRF dense {dw:.2f} / sparse {sw:.2f})")
        print(f"\nmode: {stage}{' + cross-encoder rerank' if res.reranked else ''}"
              f" | {len(res.candidates)} candidates -> top {len(res.results)}\n")
        if a.trace:
            print("-- candidates before reranking --")
            for i, c in enumerate(res.candidates, 1):
                print(f"  {i:2d}. rrf={c.rrf_score:.4f} dense#{c.dense_rank or '-'} sparse#{c.sparse_rank or '-'}"
                      f"  {c.source} [{c.heading}]")
            print("\n-- final --")
        for i, c in enumerate(res.results, 1):
            scores = f"rerank={c.rerank_score:.3f}  " if c.rerank_score is not None else ""
            body = c.text if a.full else _preview(c.text)
            print(f"{i}. {scores}rrf={c.rrf_score:.4f}  dense#{c.dense_rank or '-'}  sparse#{c.sparse_rank or '-'}  "
                  f"{c.source} p{c.page} [{c.heading}] ({len(c.text)} chars)\n    {body}\n")
    elif a.cmd == "evaluate":
        import json
        from .evaluate import format_eval, format_sweep, run_eval, sweep_weights
        questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))
        print(format_eval(run_eval(pipe.retriever, questions, a.top_n, margin=a.margin), questions, a.top_n))
        if a.sweep:
            print("\n" + format_sweep(sweep_weights(pipe.retriever, questions, a.top_n), len(questions), a.top_n))
    elif a.cmd == "ask":
        import json
        from .answering import format_answer
        from .llm import LLMError
        try:
            ans = pipe.answerer.ask(a.question, verify=False if a.no_verify else None,
                                    check_completeness=False if a.no_completeness else None,
                                    min_confidence=a.min_confidence)
        except LLMError as e:
            raise SystemExit(f"\nLLM error: {e}")
        print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False) if a.json else "\n" + format_answer(ans, a.show_context))
    elif a.cmd == "evaluate-answers":
        import json
        from .answer_eval import format_answer_eval, run_answer_eval
        from .llm import LLMError
        questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))
        try:
            print(format_answer_eval(run_answer_eval(pipe.answerer, questions), a.verbose))
        except LLMError as e:
            raise SystemExit(f"\nLLM error: {e}")
    elif a.cmd in ("eval-suite", "eval-chunking"):
        import json
        from .eval_suite import (compare_chunking, compare_to_baseline, enable_cache, format_chunking_report,
                                 format_suite, run_meta, run_suite, save_report, summarize)
        from .golden import load_golden
        from .llm import LLMError
        cases = load_golden(a.golden)
        if a.category:
            cases = [c for c in cases if c["category"] in a.category]
        if a.limit:
            cases = cases[:a.limit]
        try:
            if not a.retrieval_only and not a.no_cache:
                cache = enable_cache(pipe)
            if a.cmd == "eval-suite":
                rows = run_suite(pipe, cases, a.retrieval_only, progress=print)
                summary = summarize(rows, a.retrieval_only)
                print("\n" + format_suite(summary, rows, a.retrieval_only))
                meta = run_meta(pipe, a.retrieval_only)
                path = save_report(a.report_dir, a.label, summary, rows, meta, a.retrieval_only)
                print(f"\nReport saved: {path} (and .md)")
                if a.save_baseline:
                    (Path(a.report_dir) / "baseline.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1), encoding="utf-8")
                    print(f"Baseline saved: {Path(a.report_dir) / 'baseline.json'}")
                if a.baseline:
                    lines, regressed = compare_to_baseline(summary, json.loads(Path(a.baseline).read_text())["summary"], a.max_drop)
                    print("\nComparison with baseline:\n" + "\n".join(lines))
                    print("\nREGRESSIONS: " + ", ".join(regressed) if regressed else "\nNo regressions.")
                    if regressed and a.fail_on_regression:
                        raise SystemExit(1)
            else:
                results = compare_chunking(pipe, cases, a.strategies, a.retrieval_only, progress=print)
                meta = run_meta(pipe, a.retrieval_only, strategy="comparison")
                report = format_chunking_report(results, meta, a.retrieval_only)
                out = Path(a.report_dir)
                out.mkdir(parents=True, exist_ok=True)
                from datetime import datetime
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                (out / f"chunking_comparison_{stamp}.md").write_text(report, encoding="utf-8")
                (out / f"chunking_comparison_{stamp}.json").write_text(
                    json.dumps({"meta": meta, "results": results}, indent=1, ensure_ascii=False), encoding="utf-8")
                print("\n" + report + f"\n\nSaved: {out / f'chunking_comparison_{stamp}.md'}")
        except LLMError as e:
            raise SystemExit(f"\nLLM error: {e}")
    elif a.cmd == "compare":
        import json
        from .compare import format_report, run_comparison
        questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))
        results = run_comparison(pipe, questions, a.strategies, a.k)
        print(format_report(results, questions, a.k))
        print(f"\nThe index now holds the last strategy ({a.strategies[-1]}). "
              "Run `reindex --strategy <name>` to pick the one you want.")
    elif a.cmd == "search":
        q_emb = pipe.embedder.embed([a.query])[0]
        for title, hits in (("DENSE", pipe.index.search_dense(q_emb, a.k)),
                            ("BM25", pipe.index.search_bm25(a.query, a.k))):
            print(f"\n== {title} ==")
            for h in hits:
                body = h["text"] if a.full else _preview(h["text"])
                print(f"{h['score']:.3f} {h['source']} p{h['page']} [{h['heading']}] ({h['char_count']} chars)\n    {body}")
    elif a.cmd == "stats":
        got = pipe.index.col.get(include=["metadatas"])["metadatas"]
        print("chunks:", len(got))
        print("by strategy:", dict(Counter(m["strategy"] for m in got)))
        print("by source:", dict(Counter(m["source"] for m in got)))
        print("in sync:", pipe.index.is_in_sync())


if __name__ == "__main__":
    main()
