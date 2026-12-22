"""Run the pinned Test-Time Learning protocol and resume at query boundaries."""

import argparse
import hashlib
import os
import platform
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import yaml
from tqdm.auto import tqdm

from .adapter import LocalBM25Agent, QwenTokenizer, RetrievalFailure, load_conversations, read_split, vendor_chunks
from .calibration import CalibrationSettings, calibrate
from .checkpoints import open_run
from .data import (
    DATA_REVISION, DATASETS, NLTK_DATA, PARQUET, SPLIT, TOKENIZER, TOKENIZER_REVISION,
    dataset_config, digest, verify,
)
from .llm_backend import BackendSettings, ChatBackend, InferenceError
from .memory import parse_mcc
from .retrieval import MemoryIndex, RetrievalSettings
from .scoring import score_result
from .upstream import REVISION, ROOT, VENDOR

MODES = {"smoke": 1, "full": 0}
METHODS = ("B0", "B1", "M1", "M2")


@dataclass(frozen=True)
class RunSettings:
    backend: BackendSettings
    retrieval: RetrievalSettings = RetrievalSettings()
    calibration: CalibrationSettings = CalibrationSettings()
    mode: str = "smoke"
    datasets: tuple[str, ...] = tuple(DATASETS)
    methods: tuple[str, ...] = METHODS
    budgets: tuple[int, ...] = (4096,)
    chunk_size: int = 3072
    max_queries: int = 1
    tokenizer_path: str | None = None

    def __post_init__(self):
        if self.mode not in MODES or self.max_queries < 0:
            raise ValueError("Invalid run mode or max_queries")
        if (self.mode == "full") != (self.max_queries == 0):
            raise ValueError("Use max_queries=0 only in full mode")
        if self.mode == "full" and self.backend.backend != "local":
            raise ValueError("Use the local backend in full mode")
        for choices, available in ((self.datasets, DATASETS), (self.methods, METHODS)):
            if not choices or len(set(choices)) != len(choices) or set(choices) - set(available):
                raise ValueError(f"Invalid or repeated selections: {choices}")
        if not self.budgets or len(set(self.budgets)) != len(self.budgets) or any(
            not 64 <= budget < self.backend.max_context for budget in self.budgets
        ):
            raise ValueError("Memory budgets must be distinct and fit in the model context")
        retrieval = self.retrieval
        if (not 0 <= retrieval.alpha <= 1 or retrieval.global_first < 0
                or min(retrieval.top_groups, retrieval.local_top_r, retrieval.prototype_terms, retrieval.min_support) < 1
                or retrieval.prototype not in {"compact", "concat"} or self.chunk_size < 1):
            raise ValueError("Invalid retrieval settings")
        calibration = self.calibration
        if (retrieval.alpha not in calibration.alphas or len(set(calibration.alphas)) != len(calibration.alphas)
                or not all(0 <= alpha <= 1 for alpha in calibration.alphas)
                or min(calibration.blocks, calibration.probes_per_block, calibration.minimum_probes) < 1
                or calibration.window < calibration.minimum_probes):
            raise ValueError("Invalid calibration settings")


def from_yaml(path: Path, **overrides) -> RunSettings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    backend = replace(BackendSettings(**raw.pop("backend", {})), **overrides.pop("backend_overrides", {}))
    retrieval = RetrievalSettings(**raw.pop("retrieval", {}))
    if prototype := overrides.pop("prototype", None):
        retrieval = replace(retrieval, prototype=prototype)
    calibration = raw.pop("calibration", {})
    if "alphas" in calibration:
        calibration["alphas"] = tuple(calibration["alphas"])
    raw.update({key: value for key, value in overrides.items() if value is not None})
    mode = raw.get("mode", "smoke")
    if mode == "smoke":
        backend = replace(backend, backend="mock")
    raw.setdefault("max_queries", MODES[mode])
    for name in ("datasets", "methods", "budgets"):
        if name in raw:
            raw[name] = tuple(raw[name])
    return RunSettings(backend=backend, retrieval=retrieval, calibration=CalibrationSettings(**calibration), **raw)


def provenance(settings: RunSettings, identity: dict, tokenizer_path: Path) -> dict:
    vendor_files = (
        "agent.py", "conversation_creator.py", "utils/templates.py",
        "utils/eval_data_utils.py", "utils/eval_other_utils.py",
    )
    modules = sorted(
        path for path in Path(__file__).parent.glob("*.py")
        if path.name != "analysis.py"
    )
    sources = modules + [VENDOR / path for path in vendor_files]
    implementation = hashlib.sha256("".join(digest(path) for path in sources).encode()).hexdigest()
    return {
        **asdict(settings), "upstream_revision": REVISION, "implementation_sha256": implementation,
        "dataset_revision": DATA_REVISION, "parquet_sha256": verify(PARQUET),
        "tokenizer_revision": TOKENIZER_REVISION if tokenizer_path == TOKENIZER else None,
        "tokenizer_sha256": digest(tokenizer_path),
        "punkt_sha256": {
            path.name: digest(path) for path in sorted((NLTK_DATA / "tokenizers/punkt_tab/english").iterdir())
            if path.is_file()
        },
        "dataset_configs_sha256": {
            name: digest(VENDOR / "configs/data_conf" / SPLIT / DATASETS[name])
            for name in settings.datasets
        },
        "python_version": platform.python_version(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED", "random"),
        "versions": {name: version(name) for name in ("datasets", "nltk", "rank-bm25", "tokenizers", "numpy")},
        "lock_sha256": digest(ROOT / "uv.lock"), "model_identity": identity,
    }


def _prepare_memory(key, records, settings, config, backend, tokenizer, previous):
    """Restore the selected weight on resume without repeating model calls."""
    dataset, method, budget, context_id = key
    start = perf_counter()
    index = MemoryIndex(settings.retrieval, hierarchical=method in {"M1", "M2"})
    agent = LocalBM25Agent(
        config, backend, tokenizer, budget, index, settings.retrieval.alpha
    )
    tqdm.write(f"{dataset} {method}: preparing {len(records)} memory units")
    if method == "M2" and previous is None:
        alpha, trajectory = calibrate(
            agent, records, settings.calibration, config
        )
    else:
        agent.observe(records)
        alpha = previous["alpha"] if previous else settings.retrieval.alpha
        trajectory = previous["trajectory"] if previous else []
    agent.alpha = alpha
    if previous is not None:
        return agent, previous

    diagnostics = {
        "dataset": dataset, "method": method, "budget": budget, "context_id": context_id,
        "alpha": alpha, "trajectory": trajectory, "setup_seconds": perf_counter() - start,
        "calibration_seconds": sum(block["seconds"] for block in trajectory),
        "record_count": len(records), "group_count": len(index.members),
        "prototype_count": len(index.prototypes), "unassigned": sum(not record.groups for record in records),
        "chunk_size": config["chunk_size"],
    }
    return agent, diagnostics


def evaluate_context(
    dataset, method, budget, context_id, conversation, records, settings,
    config, backend, tokenizer, checkpoint, query_offset,
):
    """Run held-out queries in upstream order, committing after every outcome."""
    key = dataset, method, budget, context_id
    completed = checkpoint.complete_ids(key)
    queries = conversation.queries
    if settings.max_queries:
        queries = queries[:max(0, settings.max_queries - query_offset)]
    pending = [(query_offset + i, query) for i, query in enumerate(queries) if query.qa_pair_id not in completed]
    if not pending:
        return len(queries)

    agent, diagnostics = _prepare_memory(
        key, records, settings, config, backend, tokenizer, checkpoint.context(key)
    )
    checkpoint.save_context(key, diagnostics)
    desc = f"{dataset} {method} {budget}"
    failures = 0
    with tqdm(total=len(queries), initial=len(queries) - len(pending), desc=desc, unit="query", leave=False) as bar:
        for query_index, query in pending:
            start = perf_counter()
            try:
                output = agent.answer(query.text, query.formatted, context_id, query_index)
                result = score_result(output, query, config, query_index)
                result["status"] = "parse_error" if result["parse_error"] else "ok"
            except (InferenceError, RetrievalFailure) as exc:
                result = {"status": getattr(exc, "status", "retrieval_failed"), "error": str(exc),
                          "qa_pair_id": query.qa_pair_id, "query_id": query_index, "query": query.formatted,
                          "answer": query.answer, "exact_match": 0, "parse_error": False}
                failures += 1
                if failures <= 3:
                    tqdm.write(f"{desc}, {query.qa_pair_id}: {exc}")
            result.update(
                dataset=dataset, method=method, budget=budget, context_id=context_id,
                seconds=perf_counter() - start, alpha=agent.alpha,
            )
            checkpoint.record(key, result)
            if "device" not in diagnostics and result["status"] in {"ok", "parse_error"}:
                diagnostics["device"] = backend.placement()
                checkpoint.save_context(key, diagnostics)
            bar.update()
            bar.set_postfix(errors=failures, refresh=False)
    return len(queries)


def _evaluate_dataset(dataset, split, settings, backend, tokenizer, checkpoint, progress):
    """Reuse parsed demonstrations across budgets, rebuilding chunks per budget."""
    model = settings.backend
    limit = model.max_new_tokens
    examples = None
    for budget in settings.budgets:
        chunk_size = min(settings.chunk_size, budget - 32)
        config = dataset_config(dataset, model.seed, chunk_size, limit)
        creator, conversations = load_conversations(config, split)
        chunks = None
        for method in settings.methods:
            progress.set_postfix_str(f"{dataset} {method}, budget={budget}")
            if method == "B0":
                if chunks is None:
                    chunks = vendor_chunks(creator, tokenizer)
                memories = chunks
            else:
                if examples is None:
                    contexts = tqdm(conversations, desc=f"Parse {dataset}", unit="context", leave=False)
                    examples = [parse_mcc(c.text) for c in contexts]
                memories = examples

            offset = 0
            for context_id, (conversation, records) in enumerate(zip(conversations, memories, strict=True)):
                offset += evaluate_context(
                    dataset, method, budget, context_id, conversation, records,
                    settings, config, backend, tokenizer, checkpoint, offset,
                )
            progress.update()


def run(settings: RunSettings, results_root: Path = ROOT / "results", *, resume=True, force=False) -> Path:
    """Run requested method, dataset and budget combinations with resumable checkpoints."""
    tokenizer_path = Path(settings.tokenizer_path).resolve() if settings.tokenizer_path else TOKENIZER
    tokenizer = QwenTokenizer(tokenizer_path, ollama_template=settings.backend.protocol == "ollama")
    with ChatBackend(settings.backend) as backend:
        identity = backend.identity()
        if settings.backend.backend == "local":
            backend.create(
                model=settings.backend.model_id, temperature=settings.backend.temperature,
                messages=[{"role": "user", "content": "Reply with only the digit 7."}],
                max_tokens=16,
            )
        run_config = provenance(settings, identity, tokenizer_path)
        with open_run(results_root, run_config, force=force, resume=resume) as (directory, checkpoint):
            tqdm.write(f"Run directory: {directory}")
            split = read_split()
            count = len(settings.datasets) * len(settings.budgets) * len(settings.methods)
            with tqdm(total=count, desc="Evaluation", unit="combination") as progress:
                for dataset in settings.datasets:
                    _evaluate_dataset(
                        dataset, split, settings, backend, tokenizer, checkpoint, progress
                    )
        return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "ollama.yaml")
    parser.add_argument("--mode", choices=MODES, required=True, help="smoke uses a CPU test double, full uses the local model")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--budgets", nargs="+", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--model", dest="model_id")
    parser.add_argument("--model-digest")
    parser.add_argument("--quantization")
    parser.add_argument("--base-url")
    parser.add_argument("--tokenizer", dest="tokenizer_path")
    parser.add_argument("--prototype", choices=("compact", "concat"))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    args = vars(parser.parse_args())
    config_path = args.pop("config")
    resume, force = args.pop("resume"), args.pop("force")
    backend_keys = ("seed", "model_id", "model_digest", "quantization", "base_url")
    backend_overrides = {key: value for key in backend_keys if (value := args.pop(key)) is not None}
    settings = from_yaml(config_path, backend_overrides=backend_overrides, **args)
    try:
        print(run(settings, resume=resume, force=force))
    except KeyboardInterrupt:
        print("Interrupted. Committed queries can be resumed with the same configuration.")
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
