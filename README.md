# Retrace

**Trace every wrong answer back to the stage that caused it.**

[![CI](https://github.com/IamSaketKukatkar/retrace/actions/workflows/ci.yml/badge.svg)](https://github.com/IamSaketKukatkar/retrace/actions/workflows/ci.yml)
[![Start-up time](https://github.com/IamSaketKukatkar/retrace/actions/workflows/startup.yml/badge.svg)](https://github.com/IamSaketKukatkar/retrace/actions/workflows/startup.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3d4759)
![License: MIT](https://img.shields.io/badge/license-MIT-3d4759)

Retrace is a debugger for retrieval-augmented generation (RAG). Point it at a document collection and an eval set, and for every question your pipeline gets wrong it tells you *where* the answer was lost: chunking, retrieval, ranking, generation, or a broken eval item. It then suggests the config change most likely to help, re-runs it, and shows you exactly which questions got fixed and which broke.

Everything in the demo runs offline, deterministically, with no model downloads.

| Light | Dark |
| --- | --- |
| ![Overview, light theme](docs/overview-light.png) | ![Overview, dark theme](docs/overview-dark.png) |
| ![Trace view, light theme](docs/trace-light.png) | ![Trace view, dark theme](docs/trace-dark.png) |
| ![Run comparison, light theme](docs/compare-light.png) | ![Run comparison, dark theme](docs/compare-dark.png) |

## The problem

A support assistant tells an employee that hybrid workers can expense 50 dollars a month for internet. The handbook says 25. Someone files a bug, and the usual response is to rewrite the prompt or swap in a bigger model.

That is often the wrong fix. In a RAG system the answer can be lost at four different points before anyone looks at the prompt:

- The fact was **split across two chunks**, so no single chunk ever contained it.
- The right chunk was **never retrieved** because the question used different words than the document.
- It was retrieved but **ranked 6th** when only the top 3 reach the model.
- It **was in the context**, and the model still picked a neighbouring sentence about remote workers.

And sometimes the pipeline is fine and the **eval item is wrong**: the expected answer is stale or was never in the documents.

Aggregate scores like "72% accuracy" hide which of these is happening. Retrace makes the per-question cause explicit, with evidence you can inspect, so tuning becomes a measured experiment instead of guesswork.

## What it does

- **Configurable RAG pipeline.** Fixed-size, recursive (headings, then paragraphs, then sentences) and sentence-window chunking; BM25 implemented from scratch, dense embeddings, and hybrid retrieval with reciprocal rank fusion; an optional re-ranker; an offline extractive answerer or any OpenAI-compatible LLM.
- **Stage attribution for every failure,** with the evidence behind the verdict: chunk boundaries drawn through the gold passage, the gold chunk's rank before and after re-ranking, the context that was sent, and the answer with supported and unsupported spans highlighted.
- **Metrics:** recall@k, MRR, nDCG@k, answer accuracy, token F1, exact match and faithfulness, plus a failure breakdown by stage.
- **Experiments:** change chunk size, k, retriever or re-ranker, re-run, and compare two runs side by side with per-stage deltas and lists of what got fixed and what broke. Runs are stored in SQLite.
- **Fix suggestions** derived from the failure pattern, each one a config patch you can run with one click.
- **Bring your own data:** upload PDF, DOCX, Markdown or text files and a JSONL eval set.

## Demo results

The bundled corpus is a fictional 14-document employee handbook (about 10,400 words, roughly 25 pages) for an energy-software company, written for this project. The eval set has 45 questions, many phrased the way people actually ask ("I lost my YubiKey. How soon do I need to tell someone?"), including two deliberately broken items.

| | Baseline (`configs/default.toml`) | Tuned (`configs/tuned.toml`) |
| --- | --- | --- |
| Pipeline | fixed 120-word chunks, dense (LSA), k=3 | recursive chunks, hybrid + re-ranker, k=4 |
| Answer accuracy | 57.8% (26 of 45) | **77.8%** (35 of 45) |
| Recall@k | 81.4% | 93.0% |
| MRR | 0.763 | 0.880 |
| nDCG@k | 0.745 | 0.892 |
| Failures: chunking / retrieval / ranking / generation / eval | 4 / 3 / 4 / 6 / 2 | 0 / 3 / 0 / 5 / 2 |

Nine questions are fixed and none break. What remains is informative too: three vocabulary-mismatch questions that no lexical or LSA retriever can bridge, five generation errors that need a real model, and two eval items that no pipeline change can fix.

## How stage attribution works

For each question Retrace first locates the **evidence span** in the corpus: the gold passage if the eval item provides one (matched whitespace-insensitively), otherwise the sentence that contains the expected answer and best matches the question. Chunks keep character offsets into their source document, so the evidence span can be mapped exactly onto chunks.

A question that fails is then checked in pipeline order, and the verdict is the **first stage that lost the evidence**:

| Stage | Rule | Evidence shown |
| --- | --- | --- |
| **Eval** | The expected answer appears nowhere in the corpus, or the gold passage exists but does not contain the expected answer. | The missing answer or the contradicting passage. |
| **Chunking** | No single chunk contains the whole evidence span. | Each partial chunk and the share of the evidence it holds, with the boundary drawn through the passage. |
| **Retrieval** | No chunk holding the evidence is among the top `candidates` retrieved. | The gold chunk's rank in the full ranking (for example 70 of 94). |
| **Ranking** | The gold chunk was retrieved, but after re-ranking it sits below the cutoff `k`. | Its rank, and the `k` that would have included it. |
| **Generation** | The gold chunk was in the context, and the answer is still wrong. | Faithfulness spans, and which chunk the answer was actually drawn from. |

Ordering matters. A question whose evidence was split by chunking will also look like a retrieval miss, but changing the retriever cannot fix it, so it is attributed to chunking.

## Metric definitions

Let *Q* be the eval questions and *Q'* the subset whose evidence could be located (eval issues excluded). A chunk is **relevant** if it contains the whole evidence span; when chunking split the evidence, the partial chunks count as relevant for the ranking metrics so the retriever is not penalised twice.

| Metric | Definition |
| --- | --- |
| Answer accuracy | Share of *Q* answered correctly. Correct means normalized exact match, or the normalized expected answer appears as a whole phrase in the answer, or token F1 is at least 0.6. With the optional LLM judge enabled, the judge decides. |
| Exact match | SQuAD-style normalization (lowercase, strip punctuation and articles, collapse whitespace), then string equality. |
| Token F1 | Harmonic mean of token precision and recall between the normalized answer and expected answer. |
| Faithfulness | Share of answer content tokens that sit in a sentence supported by the context. A sentence is supported when one context sentence covers at least 70% of its content words. |
| Recall@k | Share of *Q'* with at least one relevant chunk in the top k. |
| MRR | Mean over *Q'* of 1 / rank of the first relevant chunk within the candidate list (0 if none). |
| nDCG@k | Binary-relevance DCG@k divided by the ideal DCG@k, averaged over *Q'*. |

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        D[Documents<br/>PDF, DOCX, MD, TXT]
        E[Eval set<br/>question, expected answer,<br/>optional gold passage]
    end
    subgraph Pipeline
        C[Chunk<br/>fixed, recursive,<br/>sentence window]
        R[Retrieve<br/>BM25, dense, hybrid RRF]
        K[Rank<br/>re-rank, top-k cutoff]
        G[Generate<br/>extractive or LLM]
    end
    subgraph Analysis
        S[Score<br/>EM, F1, faithfulness, judge]
        A[Attribute<br/>first stage that lost the evidence]
        M[Metrics and suggestions]
    end
    D --> C --> R --> K --> G --> S --> A --> M
    E --> A
    E --> S
    M --> DB[(SQLite runs)]
    DB --> API[FastAPI JSON API]
    API --> UI[Web UI]
    DB --> CLI[CLI]
```

| Module | Responsibility |
| --- | --- |
| `retrace/chunking.py` | Three chunkers, all preserving character offsets. |
| `retrace/retrieval/` | BM25 over an inverted index, dense retrieval over a numpy matrix, RRF fusion, embedding backends. |
| `retrace/rerank.py` | Offline cross-scorer and optional LLM grader. |
| `retrace/generation.py` | Extractive answerer and optional LLM generator. |
| `retrace/evidence.py`, `attribution.py` | Evidence location, chunk mapping, stage verdicts. |
| `retrace/scoring.py`, `metrics.py` | Answer and retrieval metrics. |
| `retrace/suggestions.py`, `compare.py` | Fix suggestions and run diffs. |
| `retrace/store.py` | SQLite store, one row per question result. |
| `retrace/server.py`, `retrace/static/` | API and a dependency-free single-page UI. |

## Quick start

```bash
git clone https://github.com/IamSaketKukatkar/retrace.git
cd retrace
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m retrace serve          # http://127.0.0.1:8104
```

On first launch the server runs the baseline and tuned configs on the sample data so the UI opens on real results. Full instructions, including Windows, optional model endpoints and troubleshooting, are in **[SETUP.md](SETUP.md)**.

### CLI

```bash
python -m retrace run --config configs/default.toml          # summary
python -m retrace run --config configs/default.toml --json   # full run as JSON
python -m retrace compare baseline tuned                      # by name, id, id prefix, latest or previous
python -m retrace demo                                        # baseline and tuned, then a diff
```

### Eval set format

JSONL, one object per line. `gold_passage` is optional but makes attribution precise; copy it verbatim from the document.

```json
{"id": "q05", "question": "How many weeks of paid parental leave does the secondary caregiver receive?", "expected_answer": "8 weeks", "gold_passage": "The secondary caregiver receives 8 weeks of fully paid parental leave."}
```

## Design decisions

- **Attribution is rule-based, not model-judged.** Every verdict comes from offsets and ranks you can check by hand. An LLM can optionally grade answers, but it never decides which stage failed.
- **First failing stage wins.** It produces one actionable cause per question and avoids double counting. The trade-off is that a question can have a second, hidden problem downstream; the compare view surfaces those as questions that "moved" stage after a fix.
- **Offline by default.** The dense baseline is TF-IDF projected with truncated SVD (latent semantic analysis). It captures co-occurrence but blurs rare exact terms, which is the same failure profile real embedding models have, so the demo stays honest without a download. Real embeddings plug in through any OpenAI-compatible `/embeddings` endpoint or `fastembed`.
- **An extractive answerer for the demo.** It picks the context sentences with the best IDF-weighted overlap with the question, with a small bonus for sentences containing numbers when the question asks for a quantity. Like a real generator it can be distracted by a neighbouring sentence, which is exactly what generation failures look like.
- **numpy instead of a vector database.** Exact cosine search over a few thousand chunks takes milliseconds and has no moving parts.
- **SQLite with one row per question.** The UI reads JSON, and you can still run `SELECT stage, COUNT(*) FROM question_results GROUP BY stage`.
- **Fast start-up, checked on every change.** scikit-learn is imported only when an embedder is built, so `retrace --help` and `retrace list` start in about 0.16 s instead of 0.66 s (measured on an M-series Mac with [PerfGate](https://github.com/IamSaketKukatkar/perfgate)). The `Start-up time` workflow installs the code before and after each change, times `retrace --help` on both with PerfGate, and fails if start-up time, CPU time or memory clearly gets worse.
- **No frontend build step.** Plain HTML, CSS and JavaScript with hand-written SVG charts, a strict Content Security Policy (inline theme script allowed by hash), light and dark themes from one set of CSS custom properties, and a stage palette checked for colour-vision deficiency.

## Limitations

- The extractive answerer always copies context, so offline faithfulness is 100% by construction and exact match is near zero. Use an LLM generator to measure hallucination.
- Without a gold passage, evidence is located by searching for the expected answer string. Free-form expected answers ("yes, with approval") may not be found and will be reported as eval issues; add a gold passage for those.
- One evidence span per question. Multi-hop questions that need two separate passages are attributed by their first passage.
- Runs execute synchronously in the request. Fine for corpora of a few hundred pages; larger collections would want a job queue and a persistent index.
- PDF text extraction is whatever `pypdf` returns; scanned PDFs need OCR first.
- The offline re-ranker is a lexical cross-scorer, not a trained cross-encoder.

## Project layout

```
retrace/            package (pipeline, API, static UI, sample data)
configs/            default.toml (baseline) and tuned.toml
tests/              pytest suite, runs offline
docs/               screenshots
```

## License

[MIT](LICENSE)
