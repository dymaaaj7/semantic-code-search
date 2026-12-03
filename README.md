# Semantic Code Search

Index a Python repository and search its code by meaning, so an AI agent can
ask *"where are passwords hashed?"* without knowing the function names.

1. **Parsing:** tree-sitter splits the code into functions, methods and classes.
2. **Embedding:** each one is turned into a vector with a code embedding model
   (`jina-embeddings-v2-base-code`).
3. **Storage:** entities and vectors go into one SQLite file. Re-indexing only
   processes files that changed.
4. **Search:** the query is embedded too, and the closest vectors (cosine
   similarity) are the results.

## Usage

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu  # optional: smaller CPU-only torch
pip install -e .

code-search index path/to/repo      # first run downloads the model (~300 MB)
code-search search "where are session cookies signed"
code-search serve --repo path/to/repo   # HTTP API, docs at http://127.0.0.1:8000/docs
```

To let Claude Code (or another MCP client) search the repository:

```bash
claude mcp add code-search -- /abs/path/to/venv/bin/code-search mcp \
    --repo /abs/path/to/repo --db /abs/path/to/code_search.db
```

The agent gets four tools: `search_code` (by meaning), `find_symbol` (by
name), `get_code` (full source of a result) and `index_repository`.

## Evaluation

35 hand-labelled questions on Flask 3.1.0 (`python evals/run_eval.py`):

| Model | Recall@1 | Recall@10 | MRR@10 |
|---|---|---|---|
| Bag of words (baseline) | 0.20 | 0.51 | 0.30 |
| `jina-embeddings-v2-base-code` | **0.43** | **0.80** | **0.54** |

## Tests

The tests use the real embedding model (downloaded on the first run):

```bash
pip install -e ".[dev,test]"
pytest
ruff check . && mypy
```
