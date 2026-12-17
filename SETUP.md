# Setup

This guide takes you from a fresh clone to a running UI, the offline demo, the CLI, and optional model endpoints.

## Requirements

- Python 3.11, 3.12 or 3.13
- Git
- About 150 MB of disk for the virtual environment
- No GPU, no API keys and no model downloads for the default setup

## 1. Clone

```bash
git clone https://github.com/IamSaketKukatkar/retrace.git
cd retrace
```

## 2. Create a virtual environment and install

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` from `cmd.exe`.

The `dev` extra adds pytest, ruff and httpx. For a runtime-only install use `pip install -e .`.

## 3. Run the web UI

```bash
python -m retrace serve
```

Open <http://127.0.0.1:8104>. Use `--port` and `--host` to change where it listens.

On first launch, when the run store is empty, the server runs `configs/default.toml` and `configs/tuned.toml` against the sample data (about a second) so the UI opens on real results. Set `RETRACE_NO_SEED=1` to skip that.

Runs, uploaded datasets and the SQLite database live in `./.retrace/` relative to where you start the server. Set `RETRACE_HOME` to put them elsewhere.

## 4. Walk through the offline demo

1. **Overview** shows the baseline run: accuracy 57.8%, with failures in every stage. Select a stage in the pipeline strip to filter the failure table.
2. **Failures** lists every wrong answer with its stage, gold rank and answer. Press `/` to search.
3. Open **q21** ("What is the target bonus for eligible managers?"). The trace shows the gold passage cut by a chunk boundary, the truncated answer, and the waterfall with the fault pinned on the chunk span. Use `[` and `]` to step through questions.
4. Back on **Overview**, select **Try it** on "enable the re-ranker". Retrace runs the patched config and opens the comparison: two ranking failures fixed.
5. In **Experiments**, start from the "Preset: tuned" config, run it, and compare: accuracy rises to 77.8%, nine questions are fixed, none break.

The same flow from the terminal:

```bash
python -m retrace demo
```

## 5. CLI

| Command | What it does |
| --- | --- |
| `python -m retrace run --config configs/default.toml` | Run a config, store it, print a summary and the top suggestions. |
| `python -m retrace run --config configs/default.toml --json` | Same, printing the full run (every question, chunk and verdict) as JSON. |
| `python -m retrace run --no-save ...` | Run without storing. |
| `python -m retrace compare RUN_A RUN_B` | Metric and stage deltas, plus fixed and broken questions. Accepts an id, a unique id prefix, a run name, `latest` or `previous`. Add `--json` for machine-readable output. |
| `python -m retrace list` | List stored runs. |
| `python -m retrace show RUN` | Summary and failing questions for one run. |
| `python -m retrace demo` | Run the baseline and tuned configs and diff them. |
| `python -m retrace serve` | Start the UI on port 8104. |

After `pip install -e .` the same commands are available as `retrace ...`.

### Config files

Configs are TOML. Every field is optional and falls back to the defaults in `retrace/config.py`.

```toml
name = "my-experiment"
corpus = "sample"        # "sample", an uploaded dataset name, or a folder path
eval_set = "sample"      # "sample", an uploaded dataset name, or a .jsonl path

[chunking]
strategy = "recursive"   # fixed | recursive | sentence_window
size = 120               # words per chunk (fixed, recursive)
overlap = 0              # words (fixed) or sentences (sentence_window)
window = 3               # sentences per chunk (sentence_window)

[retrieval]
method = "hybrid"        # bm25 | dense | hybrid
dense_backend = "lsa"    # lsa | openai | fastembed
lsa_dims = 32
k = 4                    # chunks sent to the generator
candidates = 20          # retrieval depth before re-ranking and the cutoff

[rerank]
method = "overlap"       # none | overlap | llm

[generation]
method = "extractive"    # extractive | llm
max_sentences = 2

[scoring]
f1_threshold = 0.6
support_threshold = 0.7
judge = "none"           # none | llm
```

### Using your own data

Upload documents (PDF, DOCX, Markdown, text) and a JSONL eval set in **Corpus**, then pick the dataset in the **New run** form. From the CLI, point `corpus` at a folder and `eval_set` at a JSONL file:

```toml
corpus = "/path/to/handbook"
eval_set = "/path/to/eval.jsonl"
```

Each eval line needs `question` and `expected_answer` (or `answer`); `id`, `gold_passage`, `gold_doc` and `tags` are optional.

## 6. Optional LLM and embedding endpoints

Retrace talks to any server that implements the OpenAI-compatible `/chat/completions` and `/embeddings` APIs. Nothing is sent anywhere unless you set these variables and pick an LLM or embedding option in a config.

- `generation.method = "llm"` answers from the retrieved context.
- `rerank.method = "llm"` grades each candidate chunk 0 to 10.
- `scoring.judge = "llm"` decides correctness instead of the string rules.
- `retrieval.dense_backend = "openai"` embeds chunks through the endpoint.

### Hosted provider example

```bash
export RETRACE_LLM_BASE_URL="https://api.openai.com/v1"
export RETRACE_LLM_API_KEY="your-api-key"
export RETRACE_LLM_MODEL="gpt-4o-mini"

export RETRACE_EMBED_BASE_URL="https://api.openai.com/v1"
export RETRACE_EMBED_API_KEY="your-api-key"
export RETRACE_EMBED_MODEL="text-embedding-3-small"
```

Any other OpenAI-compatible provider works the same way: set its base URL (ending in `/v1` or whatever prefix it documents), key and model name.

### Local example with Ollama

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text

export RETRACE_LLM_BASE_URL="http://localhost:11434/v1"
export RETRACE_LLM_MODEL="llama3.1:8b"
export RETRACE_EMBED_BASE_URL="http://localhost:11434/v1"
export RETRACE_EMBED_MODEL="nomic-embed-text"
```

No API key is needed for Ollama. On Windows PowerShell use `$env:RETRACE_LLM_MODEL = "llama3.1:8b"` instead of `export`.

Then run, for example:

```bash
python -m retrace run --config configs/tuned.toml --name tuned-llm   # after setting generation.method = "llm"
```

### fastembed (local ONNX embeddings)

```bash
pip install -e ".[fastembed]"
```

Set `retrieval.dense_backend = "fastembed"`. The first run downloads the model (`BAAI/bge-small-en-v1.5` by default, override with `RETRACE_FASTEMBED_MODEL`).

### Environment variables

| Variable | Default | Used for |
| --- | --- | --- |
| `RETRACE_LLM_BASE_URL` | unset | Base URL of an OpenAI-compatible chat API, for LLM generation, re-ranking and judging. |
| `RETRACE_LLM_API_KEY` | unset | Bearer token for the chat API. Leave unset for local servers. |
| `RETRACE_LLM_MODEL` | unset | Chat model name. |
| `RETRACE_EMBED_BASE_URL` | unset | Base URL of an OpenAI-compatible embeddings API. |
| `RETRACE_EMBED_API_KEY` | unset | Bearer token for the embeddings API. |
| `RETRACE_EMBED_MODEL` | unset | Embedding model name. |
| `RETRACE_FASTEMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Model for the `fastembed` backend. |
| `RETRACE_HOME` | `./.retrace` | Where runs (SQLite) and uploaded datasets are stored. |
| `RETRACE_NO_SEED` | unset | When set, the server does not run the demo configs on first launch. |

**Settings** in the UI shows which variables are set, never their values.

## 7. Tests and lint

```bash
pytest            # the whole suite runs offline in a few seconds
ruff check .
ruff format --check .
```

CI runs the same commands on Python 3.11, 3.12 and 3.13 (`.github/workflows/ci.yml`).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Address already in use` on start | Another process holds port 8104. Use `python -m retrace serve --port 8110`, or stop the other process. |
| `ModuleNotFoundError: No module named 'retrace'` | Activate the virtual environment and run `pip install -e .` from the repository root. |
| UI fonts look different from the screenshots | The UI loads Geist from Google Fonts and falls back to your system font when offline. Everything else works offline. |
| "Optional LLM is not configured" when starting a run | Set `RETRACE_LLM_BASE_URL` and `RETRACE_LLM_MODEL`, or switch the generator, re-ranker and judge back to the offline options. |
| Connection errors with an endpoint | Check that the base URL includes the API prefix (for example `/v1`) and that `curl $RETRACE_LLM_BASE_URL/models` responds. |
| Many questions reported as eval issues on your data | The expected answers are not literally in the documents. Add a `gold_passage` copied from the document, or rephrase the expected answer to match it. |
| A PDF yields empty text | It is probably scanned. Run OCR first or export the text to Markdown. |
| Want a clean slate | Stop the server and delete the `.retrace` folder (or your `RETRACE_HOME`). |
