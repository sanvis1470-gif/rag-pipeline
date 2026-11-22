# Chunking strategy comparison

Same 58-case golden dataset run against each strategy (commit `5624222`, 2026-11-11T13:50:14).

Models: embeddings `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, LLM `ollama:llama3.2:3b`.

## Index

| strategy | chunks | avg chunk size (chars) |
|---|---|---|
| fixed | 20 | 844 |
| recursive | 26 | 493 |
| semantic | 35 | 361 |

## Metrics (best value in bold)

| metric | fixed | recursive | semantic | winner |
|---|---|---|---|---|
| Answer correctness (answerable questions) | 0.75 | **0.82** | 0.81 | recursive |
| Faithfulness (claims grounded in retrieved context) | **0.94** | 0.93 | **0.94** | fixed, semantic |
| Citation accuracy (cited block supports the claim) | 0.65 | 0.87 | **0.88** | semantic |
| Refusal accuracy (unanswerable questions declined) | **1.00** | **1.00** | **1.00** | tie |
| False refusal rate (answerable questions declined) | 0.14 | **0.07** | 0.10 | recursive |
| Ambiguity handled | **0.83** | 0.67 | **0.83** | fixed, semantic |
| Retrieval recall@5 (gold evidence in top 5) | **1.00** | **1.00** | 0.98 | fixed, recursive |
| Retrieval hit@1 (top chunk has gold evidence) | 0.95 | **0.98** | 0.95 | recursive |
| Context recall (gold evidence in the LLM's context) | **1.00** | **1.00** | 0.98 | fixed, recursive |
| Context precision (context chunks with gold evidence) | 0.74 | **0.77** | 0.75 | recursive |
| Gate refusal accuracy (retrieval-only) | **1.00** | **1.00** | **1.00** | tie |
| Gate false refusal rate (retrieval-only) | 0.14 | **0.07** | 0.10 | recursive |

## Answer correctness by question category

| category | fixed | recursive | semantic |
|---|---|---|---|
| lookup | 0.75 | 0.81 | 0.82 |
| multi_hop | 0.75 | 0.88 | 0.75 |
| unanswerable | 1.00 | 1.00 | 1.00 |
| ambiguous | 0.83 | 0.67 | 0.83 |

## Wins (metrics where a strategy is strictly best or tied-best, ties across all strategies excluded)

- fixed: 4 of 12 metrics
- recursive: 7 of 12 metrics
- semantic: 3 of 12 metrics

**Most metric wins: `recursive`.** Read the table before deciding: a strategy that wins on retrieval can still lose on answer quality, and a one-case difference on a small dataset is noise.