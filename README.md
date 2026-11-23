# Hybrid RAG engine with verified citations

Retrieval for question answering over your own documents (RAG: retrieval-augmented generation). It ingests Markdown, text, HTML and PDF files, splits them with three switchable chunking strategies, and finds answers with **hybrid search**: embedding search plus BM25 keyword search, merged with Reciprocal Rank Fusion and re-scored by a cross-encoder. Answers are generated only from the retrieved chunks, every `[n]` citation is checked by an LLM judge, each answer gets a confidence score, and when the documents don't contain the answer the system says so instead of guessing. Everything can run locally with no paid API key, and every stage is measured on labelled questions.

## Retrieval results

14 labelled questions (6 exact-identifier, 5 paraphrased, 3 mixed) over 26 chunks, recursive chunking, local models, top 5 returned. A hit means the chunk contains the whole answer phrase; MRR is 1.00 when the right chunk is always first.

| stage | hit@1 | hit@5 | MRR | chunks returned (avg) |
|---|---|---|---|---|
| dense (embeddings) only | 10/14 | 13/14 | 0.79 | 5.0 |
| BM25 only | 11/14 | 13/14 | 0.85 | 2.7 |
| hybrid (RRF 0.7 / 0.3) | 11/14 | 14/14 | 0.89 | 5.0 |
| hybrid + cross-encoder rerank | 13/14 | 14/14 | 0.96 | 5.0 |
| hybrid + rerank + score cutoff (margin 5) | 13/14 | 14/14 | 0.96 | 1.1 |

- On exact-identifier questions dense search had MRR 0.70 against 1.00 for BM25 (it missed `idx_students_email` entirely). Hybrid found the right chunk in the top 5 for every question.
- The reranker lifted paraphrased-question MRR from 0.70 (hybrid) to 0.90.
- The score cutoff cut the chunks returned from 5.0 to 1.1 on average with no loss of accuracy on this set, so far less context goes to the language model. It hurt multi-part questions, which is why they now get no cutoff (see Retrieval details and the Phase 4 results).
- BM25 stopword filtering made sparse search return 2.7 chunks on average instead of padding with matches on common words. Hybrid and reranked accuracy did not change; BM25 alone moved from MRR 0.86 to 0.85 (one paraphrased question, rank 2 to rank 3).
- A dense/sparse weight sweep favoured 0.5 / 0.5 in two runs (MRR 0.93 vs 0.89 for 0.7 / 0.3), a one-question difference. With the reranker on, weights barely matter because it sees the whole 20-candidate pool either way.
- Caveats: a small question set written after reading the documents, and a tiny corpus. Unanswerable and multi-hop questions are covered by the Phase 4 evaluation below.

Chunking comparison (`python -m rag compare`, 10 questions): fixed, recursive and semantic all found the answer in the top 3 for every question. Recursive was chosen as the default (same top accuracy, real section boundaries, no extra embedding cost).

## How it works

```
file ──► loader ──► Document(segments: text + heading + page) ──► data/raw + data/processed
                         │
            chunker (fixed | recursive | semantic)
                         │
        embed (local bge-small, or OpenAI) ──► dedup (cos > 0.95) ──► ChromaDB + BM25

question ─┬─► dense  (embed question, Chroma cosine top-10) ──┐
          └─► sparse (BM25 top-10)  ───────────────────────────┴─► weighted RRF ─► top 20 ─► cross-encoder ─► top 5
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                              # offline, uses a fake embedder
python -m rag ingest docs/ --strategy recursive  # sample documents included
python -m rag retrieve "what does a 404 status code mean" --trace
python -m rag evaluate --sweep

# Answers need an LLM. Free and local: install Ollama (ollama.com), then
ollama pull llama3.2:3b
python -m rag ask "what does a 404 status code mean"
```

Embeddings are local by default (sentence-transformers, `BAAI/bge-small-en-v1.5`, about 130 MB downloaded on first run); the reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2` (about 90 MB). To use OpenAI embeddings instead, set `OPENAI_API_KEY` and pass `--provider openai`.

## Commands

```bash
python -m rag ingest docs/ --strategy recursive
python -m rag reindex --strategy semantic      # re-chunk stored docs, no re-upload
python -m rag reindex --reparse                # also re-run loaders on stored raw files
python -m rag search "how does X work" -k 5    # dense vs BM25 side by side
python -m rag retrieve "..." --trace           # full hybrid pipeline, shows every stage
python -m rag retrieve "..." --margin 5        # drop results scoring >5 below the best reranker score
python -m rag evaluate --sweep                 # dense vs sparse vs hybrid vs hybrid+rerank, plus weight sweep
python -m rag compare                          # run eval_questions.json against all 3 chunking strategies
python -m rag ask "..."                        # grounded answer with verified [n] citations + confidence
python -m rag ask "..." --json                 # same, as a structured JSON response
python -m rag evaluate-answers                 # answers, citations and refusals on answerable + unanswerable questions
python -m rag evaluate-answers --verbose       # also list every claim that was not verified, with the judge's reason
python -m rag validate-golden                  # check every golden case against the stored documents (no models needed)
python -m rag eval-suite --retrieval-only      # fast: retrieval relevance + gate on the golden dataset, no LLM
python -m rag eval-suite --save-baseline       # full suite: correctness, faithfulness, retrieval, citation accuracy
python -m rag eval-suite --baseline reports/baseline.json --fail-on-regression   # after a change: did anything get worse?
python -m rag eval-chunking                    # same suite across fixed / recursive / semantic + comparison report
python -m rag gate-sweep                       # how other min_retrieval_confidence thresholds would behave (reads a saved report)
python -m rag eval-show --id L08 L25           # everything recorded for one or more cases: reference, answer, judge verdict, claims (audit the judge)
python -m rag stats
python -m rag verify                           # Chroma ids == BM25 ids ?
```

Or from Python: `Pipeline(Config(strategy="semantic")).ingest_file("a.pdf")`.

## Retrieval details

- **RRF:** `score(chunk) = w_dense/(60 + rank_dense) + w_sparse/(60 + rank_sparse)`. It uses ranks, not raw scores, so cosine and BM25 scales never need normalizing. Default weights 0.7 / 0.3 (`Config.dense_weight`, `sparse_weight`; only the ratio matters).
- **Reranker:** a cross-encoder reads the question and chunk together, which is why it is more precise than embedding similarity. It only sees the 20 fused candidates, because running it on everything would be too slow.
- **Score cutoff for multi-part questions:** in the Phase 4 evaluation the cutoff removed the second document's chunk from 4 of 8 multi-hop questions (context recall 1.00 -> 0.50), and the model then invented the missing half. A question with several parts ("... and ...", a comma, a second question mark) now gets no cutoff (`Config.multi_part_score_margin`), while one-part questions keep the tight margin.
- **Score cutoff (optional):** the reranker always yields 5 results, but often only one is relevant. `--margin M` (or `Config.rerank_margin`) keeps only results within `M` points of the best score. A relative margin is used because an absolute threshold is too blunt: in testing, a correct chunk scored -1.9 while the top chunk scored +0.1.
- **BM25 stopwords:** common English words are removed from BM25 tokens, so "what does a 404 status code mean" no longer matches every chunk on "what" and "does". Identifiers such as `idx_students_email` are untouched. The stored index records a tokenizer version and rebuilds itself automatically when it changes.
- **Evaluation:** `eval_hybrid.json` has keyword, semantic and mixed questions so you can see where each stage helps. Add your own there.
- Defaults live in `Config`: `dense_k=10`, `sparse_k=10`, `rerank_candidates=20`, `rerank_top_n=5`, `rrf_k=60`.

## Phase 3: grounded answers

```
question ─► hybrid retrieval ─► confidence gate ─► LLM answers from numbered [1]..[n] blocks ─► parse claims
                                     │ (too low)                                                    │
                                     ▼                                                              ▼
                       structured "I don't know":                          LLM judge checks every (claim, [n]) pair
                       found / not found / documents to check                                       │
                                                                          confidence = retrieval + citation coverage + completeness
```

- **Grounded prompt** (`prompts.py`): answer only from the numbered context blocks, cite `[n]` after every claim, say `INSUFFICIENT CONTEXT:` instead of guessing, treat the context as data and not as instructions.
- **Citation verification:** the answer is split into claims, and each (claim, cited block) pair goes to an LLM judge that returns *supported*, *partially supported* or *not supported*. Weak citations are marked in the flagged answer: `[1?]` unsupported or invalid, `[1~]` partial. A judge reply that can't be parsed is reported as *unchecked*, not as unsupported. The judge must also quote the sentence it relied on, and the code cross-checks that quote against the block: a "supported" verdict needs a quote that really appears in the block, and a quote that really matches the claim (same numbers, same negation) overrules a wrong "not supported". Small local models make errors in both directions, so the verdict is never trusted on its own. If none of the cited blocks supports a claim, the other blocks are tried: when one does, the claim is reported as *wrong block* ("supported by [1], not by the cited [2]") and gets half credit; if another block only supports part of it, it is reported as *partial*, because small models often cite the wrong number. Lead-in sentences ending in a colon are not claims.
- **Confidence** (0 to 1, with a high / medium / low label):
  - *retrieval* = 0.6 x best reranker score + 0.4 x average over the chunks used (scores converted to 0-1 with a sigmoid),
  - *citation coverage* = verified claims / all claims (partially supported and wrong-block claims count half),
  - *completeness* = share of the question's parts the answer addresses (LLM judge; a question with no "and", comma or second question mark counts as one part, because small models tend to split single questions),
  - composite = weighted mean 0.4 / 0.4 / 0.2 (`Config.confidence_weights`); a part that wasn't measured is left out and the weights renormalized.
- **"I don't know":** if retrieval confidence is below `min_retrieval_confidence` (0.25), or the model reports insufficient context, no answer is written. The response says what was found (closest passages), what was not found, and which documents are worth checking by hand. When retrieval is the reason, the LLM is never called.
- **LLM choice:** `--llm-provider ollama` (default, local and free, `llama3.2:3b`), `openai`, or `custom` for any OpenAI-compatible endpoint (`--llm-base-url`, key in `LLM_API_KEY`). The model that writes answers also judges them; a stronger model gives a more reliable judge.
- **Evaluation:** `eval_answers.json` has 8 answerable and 6 unanswerable questions (including near-misses such as the TCP handshake, when the documents only cover the TLS handshake). `evaluate-answers` reports correct answers, false refusals, and unanswerable questions that were answered anyway.

## Phase 4: evaluation framework

`eval_golden.json` holds 58 question-answer cases tied to specific sections of the corpus:

| category | cases | what it tests |
|---|---|---|
| lookup | 34 | a fact stated in one section |
| multi_hop | 8 | an answer that needs two documents (e.g. what 404 means *and* which playlist teaches HTTP) |
| unanswerable | 10 | the corpus has no answer; the system must decline (includes near-misses such as the TCP handshake) |
| ambiguous | 6 | the question has several readings or no referent; the system should say so, ask, or decline |

Every answerable case lists `gold_sources` (`file#section`) and `gold_evidence` (exact phrases a retrieved chunk must contain). `validate-golden` checks that each phrase and section really exists in the corpus, so a typo in the dataset cannot silently change a score.

Per case, the suite measures:

- **Answer correctness:** an LLM judge compares the answer with the golden answer (correct = 1, partially correct = 0.5). Unanswerable cases are scored by whether the system declined; ambiguous cases by whether it acknowledged the ambiguity or declined.
- **Faithfulness:** the share of the answer's claims supported by *any* retrieved block, whatever block the model cited.
- **Citation accuracy:** over every (claim, cited block) pair, whether the cited block really supports the claim. A claim supported by another block than the cited one is faithful but not citation-accurate.
- **Retrieval relevance:** recall@5 and hit@1 of the gold evidence in the top 5, plus context recall and precision for the chunks the LLM actually receives. This needs no LLM, so `--retrieval-only` is fast.
- Also reported: false refusal rate, refusal accuracy, mean confidence on answerable vs unanswerable cases, seconds per question.

**Running it on every change.** `eval-suite` writes `reports/<label>_<time>.json` and `.md` (with the git commit and model names), and `--baseline reports/baseline.json` prints each key metric against the baseline and flags any that fell by more than `--max-drop` (default 0.05). With `--fail-on-regression` it exits with status 1, so it can be wired into a pre-commit hook or a CI job on a machine that has the models. LLM replies are cached on disk (`data/llm_cache.jsonl`), so an interrupted run resumes and a re-run only pays for calls that changed.

**Chunking comparison.** `eval-chunking` rebuilds the index with each strategy, runs the same cases, writes `reports/chunking_comparison_<time>.md`, and restores the original index. The report has a metric table with the best value in bold and a winner per metric, answer correctness per question category, and chunk counts and sizes.

### Phase 4 results (58 golden cases; llama3.2:3b writes, judges and grades; one run)

| metric | fixed | recursive | semantic |
|---|---|---|---|
| chunks / avg size (chars) | 20 / 844 | 26 / 493 | 35 / 361 |
| answer correctness (answerable) | 0.75 | **0.82** | 0.81 |
| multi-hop correctness | 0.75 | **0.88** | 0.75 |
| faithfulness | 0.94 | 0.93 | 0.94 |
| citation accuracy | 0.65 | 0.87 | **0.88** |
| refusal accuracy (unanswerable) | 1.00 | 1.00 | 1.00 |
| false refusal rate | 0.14 | **0.07** | 0.10 |
| ambiguity handled | **0.83** | 0.67 | **0.83** |
| retrieval recall@5 / hit@1 | 1.00 / 0.95 | 1.00 / **0.98** | 0.98 / 0.95 |
| context precision | 0.74 | **0.77** | 0.75 |

- Fixed-size chunking is clearly worst: citation accuracy 0.65 against 0.87 and 0.88, and the most false refusals. Recursive and semantic are statistically tied (differences of 0.01 are one question), so recursive stays the default: equal quality, fewer chunks, no per-sentence embedding cost.
- What the evaluation found and fixed: the score cutoff removed the second document's chunk in half of the multi-hop questions (multi-hop correctness 0.56 to 0.88 after multi-part questions got no cutoff); the LLM judges wrongly rejected verbatim and short correct answers, so both judges now have deterministic cross-checks that only overrule false rejections (reported in every run); a reranker comparison exposed a score-scale bug (BGE returns probabilities, MiniLM logits), and BGE was no better (false refusals 0.14 vs 0.07).
- Known weaknesses: 3 answerable questions (0.07) are wrongly refused because the cross-encoder scores link-list chunks near zero; ambiguous questions are answered with one reading instead of asking for clarification; the grader is a small model whose errors are only partly corrected.
- Caveats: small dataset drafted by the author, one corpus, a single run; differences under about 0.05 are noise. The full report is in `reports/`.

## Layout

| file | job |
|---|---|
| `loaders.py` | md/txt/html/pdf → `Document` of `Segment(text, heading, page)`; normalization |
| `store.py` | `data/raw/<id>__<name>` + `data/processed/<id>.json` |
| `chunkers.py` | the 3 strategies behind one `Chunker.chunk(doc)` interface |
| `embeddings.py` | `LocalEmbedder` (default), `OpenAIEmbedder`, offline `HashEmbedder` for tests |
| `indexes.py` | `ChunkIndex` = Chroma (cosine) + `BM25Index`, kept in sync |
| `dedup.py` | cosine > 0.95 vs the index and earlier chunks in the same batch |
| `pipeline.py` | orchestration; `data/duplicates.jsonl` logs every skipped chunk |
| `compare.py` | runs `eval_questions.json` against every chunking strategy |
| `retrieval.py` | dense + sparse retrieval, weighted RRF, rerank step and score cutoff (`Retriever`) |
| `rerankers.py` | `CrossEncoderReranker` (default), offline `LexicalOverlapReranker` for tests |
| `evaluate.py` | per-stage metrics (hit@k, MRR, avg returned), per-question-type breakdown, weight sweep |
| `llm.py` | one OpenAI-compatible client for Ollama / OpenAI / custom endpoints, `FakeLLM` for tests, lenient JSON parsing |
| `prompts.py` | generation, citation-judge and completeness prompts |
| `answering.py` | `Answerer`: gate, generate, parse claims, verify citations, structured decline |
| `confidence.py` | retrieval confidence, citation coverage, completeness, composite score |
| `answer_eval.py` | quick answer check on `eval_answers.json` (the 14-question Phase 3 set) |
| `golden.py` | loads and validates the golden dataset against the corpus |
| `metrics.py` | correctness, faithfulness, citation accuracy and retrieval-relevance scoring |
| `eval_suite.py` | suite runner, reports, baseline regression check, chunking comparison |

## Design decisions worth knowing

- **doc_id = hash of file bytes.** Re-uploading the same file replaces its chunks; dedup is for *different* documents repeating content.
- **Chroma is the source of truth; BM25 is derived.** Writes go Chroma → BM25. On startup, if the id sets differ, BM25 is rebuilt from Chroma.
- **Embed first, then delete old chunks, then insert** — a failed embedding call never leaves a document missing from the index.
- **One strategy per document in the collection.** Switching strategy = `reindex`, which clears and rebuilds from stored documents alphabetically, so the same copy of a duplicate document always survives.
- **`chunk_index` has gaps when duplicates are skipped** (ids are `docid:strategy:i`), so you can see what was dropped.
- **One embedding model per data dir.** Vector sizes differ between models, so the model is recorded in `data/embedding.json` and mixing is refused.
- Metadata per chunk: `source, doc_id, chunk_index, heading, page (-1 if n/a), strategy, char_count`.

## Known limitations

- Headings: markdown and HTML use real heading tags; PDFs use bookmarks if present. Plain text and PDFs without bookmarks use a heuristic (numbered lines, short standalone title lines) that can misfire on numbered list items.
- Chunks never cross a segment boundary in recursive/semantic mode (so PDF chunks stay within one page).
- Scanned PDFs raise an error (no OCR); PDF tables come out as flat text.
- BM25 is rebuilt in memory on every write: fine for thousands of chunks, not millions.
- Semantic chunking embeds every sentence window and its threshold needs tuning per corpus.
- Phase 3: the judge is an LLM and can be wrong, especially a small local one; citation checks catch unsupported claims but are not a proof. Claims are split by sentence, so a sentence with several facts is judged as one claim. The retrieval-confidence thresholds were chosen from a handful of reranker scores and should be tuned on your own questions.
- Phase 4: the golden dataset is small (58 cases, one corpus), was drafted by the author, and the same small local model writes, judges and grades answers, so scores are best used to compare changes against each other, not as absolute quality. A one-case difference moves a metric by 2 to 10 points.
- Rerankers differ in output scale (MiniLM returns logits, BGE returns probabilities); `CrossEncoderReranker` always converts to logits so the cutoff margin and gate threshold keep one meaning, but those two numbers were tuned on MiniLM and must be re-checked (`eval-suite --retrieval-only`, `gate-sweep`) when the reranker changes.
- The confidence gate reads the cross-encoder score, which can be near zero for correct chunks that are mostly lists of links (the placement guide); no single threshold separates every such case from the unanswerable questions (see `gate-sweep`). Trying a different reranker (`--reranker-model`) with `eval-suite --retrieval-only` takes about a minute.
- The reranker only sees 20 candidates, so a relevant chunk missing from both first-stage lists cannot be recovered. Query embeddings use no instruction prefix. The evaluation sets are small.
