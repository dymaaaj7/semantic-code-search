"""Measure how well search finds the right code for natural-language queries.

Indexes Flask (pinned to a release tag) with one or more embedding models,
runs every query in ``flask_queries.json`` and reports:

* Recall@k: fraction of queries with at least one relevant result in the
  top k.
* MRR@10: mean reciprocal rank of the first relevant result (0 if it is not
  in the top 10). 1.0 means it was always ranked first.

Usage::

    python evals/run_eval.py                       # Jina model + baseline
    python evals/run_eval.py --models hashing      # baseline only (fast)
"""

import argparse
import json
import subprocess
from pathlib import Path

from semantic_code_search import CodeIndex, HashingEmbedder, TransformerEmbedder

HERE = Path(__file__).parent
FLASK_URL = "https://github.com/pallets/flask.git"
FLASK_TAG = "3.1.0"
K_VALUES = (1, 5, 10)


def main() -> None:
    """Evaluate each model and print the results table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["hashing", "jinaai/jina-embeddings-v2-base-code"],
    )
    parser.add_argument("--repo", type=Path, default=HERE / "repos" / "flask")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="per-query ranks",
    )
    args = parser.parse_args()

    if not args.repo.exists():
        subprocess.run(  # noqa: S603
            [  # noqa: S607
                "git",
                "clone",
                "--quiet",
                "--depth",
                "1",
                "--branch",
                FLASK_TAG,
                FLASK_URL,
                str(args.repo),
            ],
            check=True,
        )
    queries = json.loads((HERE / "flask_queries.json").read_text())
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)

    results = []
    for model in args.models:
        embedder = (
            HashingEmbedder()
            if model == "hashing"
            else TransformerEmbedder(model)
        )
        db = out_dir / f"flask_{model.replace('/', '_')}.db"
        ranks: list[int | None] = []
        with CodeIndex(db, embedder) as code_index:
            code_index.index(args.repo)
            for q in queries:
                relevant = set(q["relevant"])
                hits = code_index.search(q["query"], limit=max(K_VALUES))
                ranks.append(
                    next(
                        (
                            rank
                            for rank, hit in enumerate(hits, 1)
                            if f"{hit.entity.file_path}::"
                            f"{hit.entity.qualified_name}" in relevant
                        ),
                        None,
                    ),
                )
        n = len(ranks)
        results.append(
            {
                "model": model,
                "queries": n,
                **{
                    f"recall@{k}": sum(r is not None and r <= k for r in ranks)
                    / n
                    for k in K_VALUES
                },
                "mrr@10": sum(1 / r for r in ranks if r is not None) / n,
                "ranks": {
                    q["query"]: r for q, r in zip(queries, ranks, strict=True)
                },
            },
        )
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\n{len(queries)} queries over Flask {FLASK_TAG}\n")
    print("| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 |")
    print("|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r['model']} | {r['recall@1']:.2f} | {r['recall@5']:.2f} "
            f"| {r['recall@10']:.2f} | {r['mrr@10']:.2f} |",
        )
    if args.verbose:
        for r in results:
            print(f"\n{r['model']}:")
            for query, rank in r["ranks"].items():
                print(f"  {rank or '-':>2}  {query}")


if __name__ == "__main__":
    main()
