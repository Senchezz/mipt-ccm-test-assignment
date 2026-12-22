"""Export a completed classification run and compare methods on matched questions."""

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from .checkpoints import read_results

METHODS = ("B0", "B1", "M1", "M2")


def read_contexts(directory: Path) -> list[dict]:
    """Load one setup and its calibration history per context and method."""
    uri = (directory / "queries.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute("SELECT payload FROM contexts ORDER BY rowid")
        return [json.loads(payload) for (payload,) in rows]


def _prediction(row, query, records, texts):
    """Join the gold label to the retrieval log only after prediction."""
    if row["answer"] != query.answer or len(query.answer) != 1:
        raise ValueError(f"Unexpected target for {query.qa_pair_id}")
    ids = row.get("retrieved_ids", [])
    gold_count = None
    if ids and row["method"] != "B0":
        gold_count = sum(records[int(i)].label == query.answer[0] for i in ids)
        if bool(gold_count) != bool(row["gold_coverage"]):
            raise ValueError(f"Retrieval mismatch for {query.qa_pair_id}")

    return {
        "dataset": row["dataset"],
        "method": row["method"],
        "context_id": row["context_id"],
        "qa_pair_id": query.qa_pair_id,
        "question": query.text,
        "gold": query.answer[0],
        "output": row.get("output"),
        "status": row["status"],
        "correct": row["exact_match"],
        "raw_em": row.get("exact_match_upstream"),
        "in_stream": query.text in texts,
        "coverage": row.get("gold_coverage"),
        "units": len(ids),
        "labels": len(row.get("retrieved_groups", [])),
        "gold_examples": gold_count,
        "memory_tokens": row.get("memory_tokens"),
        "prompt_tokens": row.get("input_len"),
        "completion_tokens": row.get("output_len"),
        "retrieval_seconds": row.get("memory_construction_time"),
        "inference_seconds": row.get("query_time_len"),
        "seconds": row["seconds"],
        "selected_groups": " ".join(row.get("selected_groups", [])),
        "retrieved_ids": " ".join(ids),
    }


def _predictions(directory, config):
    from .adapter import load_conversations, read_split
    from .data import dataset_config
    from .memory import parse_mcc

    split = read_split()
    rows = {
        (r["dataset"], r["context_id"], r["method"], r["qa_pair_id"]): r
        for r in read_results(directory)
    }
    backend = config["backend"]
    for dataset in config["datasets"]:
        cfg = dataset_config(dataset, backend["seed"], config["chunk_size"], backend["max_new_tokens"])
        _, conversations = load_conversations(cfg, split)
        for context_id, conversation in enumerate(conversations):
            records = parse_mcc(conversation.text)
            texts = {record.text for record in records}
            for method in config["methods"]:
                for query in conversation.queries:
                    key = dataset, context_id, method, query.qa_pair_id
                    if key not in rows:
                        raise ValueError(f"Incomplete run, missing {key}")
                    yield _prediction(rows.pop(key), query, records, texts)
    if rows:
        raise ValueError(f"{len(rows)} extra rows in the run")


def summarize(predictions: pd.DataFrame, contexts: list[dict]) -> pd.DataFrame:
    """Count all official questions, including any failed requests."""
    keys = ["dataset", "method"]
    summary = predictions.groupby(keys, sort=False).agg(
        n=("correct", "size"),
        score=("correct", "mean"),
        exact_match_upstream=("raw_em", "mean"),
        failures=("status", lambda s: (~s.isin(["ok", "parse_error"])).sum()),
        parse_errors=("status", lambda s: s.eq("parse_error").sum()),
        gold_coverage=("coverage", "mean"),
        memory_tokens=("memory_tokens", "mean"),
        prompt_tokens=("prompt_tokens", "mean"),
        completion_tokens=("completion_tokens", "mean"),
        retrieval_seconds=("retrieval_seconds", "mean"),
        inference_seconds=("inference_seconds", "mean"),
        seconds=("seconds", "mean"),
    )
    setup = pd.DataFrame(contexts).groupby(keys, sort=False).agg(
        setup_seconds=("setup_seconds", "sum"),
        calibration_seconds=("calibration_seconds", "sum"),
        memory_units=("record_count", "sum"),
        prototypes=("prototype_count", "sum"),
        alpha=("alpha", "mean"),
    )
    setup.loc[setup.prototypes.eq(0), "alpha"] = np.nan
    return summary.join(setup, validate="one_to_one").reset_index()


def paired_deltas(predictions: pd.DataFrame, seed: int = 42, samples: int = 2000) -> pd.DataFrame:
    """Resample paired changes in correctness within each fixed dataset."""
    rng = np.random.default_rng(seed)
    comparisons = []
    for dataset, rows in predictions.groupby("dataset", sort=False):
        scores = rows.pivot(index=["context_id", "qa_pair_id"], columns="method", values="correct")
        if scores.isna().any().any():
            raise ValueError(f"Unpaired questions in {dataset}")
        for before, after in pairwise(METHODS):
            if before not in scores or after not in scores:
                continue
            diff = (scores[after] - scores[before]).to_numpy()
            draws = rng.choice(diff, (samples, len(diff)), replace=True).mean(axis=1)
            low, high = np.quantile(draws, [0.025, 0.975])
            comparisons.append({
                "dataset": dataset, "from": before, "to": after,
                "n_pairs": len(diff), "wins": (diff > 0).sum(), "losses": (diff < 0).sum(),
                "delta": diff.mean(), "ci_low": low, "ci_high": high,
            })
    return pd.DataFrame(comparisons)


def _policy_rows(contexts):
    for context in contexts:
        for block in context["trajectory"]:
            yield {
                "dataset": context["dataset"],
                "context_id": context["context_id"],
                "block": block["block"],
                "prior_records": block["prior_records"],
                "observed": block["records"],
                "probes": block["paired_window"],
                "probe_ids": " ".join(p["record_id"] for p in block["probes"]),
                "alpha": block["alpha"],
                **{f"score_{a}": score for a, score in block["scores"].items()},
                "seconds": block["seconds"],
            }


def export_classification(directory: Path, target: Path) -> None:
    """Export measured results for a single budget without updating the source database."""
    metadata = directory / "config.json"
    config = json.loads(metadata.read_text(encoding="utf-8"))["config"]
    if config["backend"]["backend"] != "local" or config["mode"] != "full":
        raise ValueError("Only measured full runs can be used in the report")
    if len(config["budgets"]) != 1 or config["max_queries"]:
        raise ValueError("Expected all questions and a single memory budget")

    predictions = pd.DataFrame(_predictions(directory, config))
    contexts = read_contexts(directory)
    tables = {
        "predictions": predictions,
        "summary": summarize(predictions, contexts),
        "paired_deltas": paired_deltas(predictions),
        "policy": pd.DataFrame(_policy_rows(contexts)),
    }
    target.mkdir(parents=True, exist_ok=True)
    (target / "config.json").write_bytes(metadata.read_bytes())
    for name, table in tables.items():
        table.to_csv(target / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    export_classification(args.run_dir, args.output or args.run_dir / "tables")

