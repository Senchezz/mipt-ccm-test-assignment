"""Fetch pinned public artifacts and audit the upstream TTL split."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from .upstream import ROOT, VENDOR

SPLIT = "Test_Time_Learning"
DATA_REPO = "ai-hyz/MemoryAgentBench"
DATA_REVISION = "7ea066982b140a19337e17e60d45d4076e042faf"
TOKENIZER_REPO = "Qwen/Qwen3-8B"
TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
WORK = ROOT / "work" / "ttl"
PARQUET = WORK / "Test_Time_Learning.parquet"
TOKENIZER = WORK / "qwen3-tokenizer.json"
NLTK_DATA = WORK / "nltk_data"
DATASETS = {
    "Banking77": "ICL/ICL_banking77.yaml",
    "CLINC150": "ICL/ICL_clinic150.yaml",
    "NLU": "ICL/ICL_nlu.yaml",
    "TREC-Coarse": "ICL/ICL_trec_coarse.yaml",
    "TREC-Fine": "ICL/ICL_trec_fine.yaml",
}
HASHES = {
    PARQUET: "5338753be48f925d03318eed66117286e3489025fabe050a547bd086cd7d79c0",
    TOKENIZER: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}


def digest(path: Path) -> str:
    """Return a file's SHA-256 without buffering the whole file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path) -> str:
    """Require the pinned copy of a dataset or tokenizer artifact."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run uv run --locked -m src.data fetch.")
    actual = digest(path)
    if actual != HASHES[path]:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")
    return actual


def fetch() -> None:
    """Use the Hugging Face and NLTK downloaders for public, non-weight assets."""
    import nltk
    from huggingface_hub import hf_hub_download

    WORK.mkdir(parents=True, exist_ok=True)
    assets = (
        (DATA_REPO, "dataset", DATA_REVISION, f"data/{SPLIT}-00000-of-00001.parquet", PARQUET),
        (TOKENIZER_REPO, "model", TOKENIZER_REVISION, "tokenizer.json", TOKENIZER),
    )
    for repo, repo_type, revision, name, target in assets:
        if not target.exists():
            downloaded = hf_hub_download(
                repo, name, repo_type=repo_type, revision=revision, cache_dir=WORK / "hf"
            )
            shutil.copyfile(downloaded, target)
        print(f"{target.name}: {verify(target)}")
    if not (NLTK_DATA / "tokenizers/punkt_tab/english").is_dir():
        nltk.download("punkt_tab", download_dir=str(NLTK_DATA), raise_on_error=True)


def dataset_config(name: str, seed: int, chunk_size: int, generation_limit: int) -> dict:
    """Use the official source selector and disable context-level subsampling."""
    import yaml

    config_path = VENDOR / "configs" / "data_conf" / SPLIT / DATASETS[name]
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(
        seed=seed,
        chunk_size=chunk_size,
        generation_max_length=generation_limit,
        max_test_samples=2**31 - 1,
        debug=False,
    )
    return config


def audit() -> list[dict]:
    """Report split counts and metadata integrity without printing test labels."""
    import pyarrow.parquet as pq

    sources = {}
    verify(PARQUET)
    contexts = pq.read_table(PARQUET).to_pylist()
    for name in DATASETS:
        config = dataset_config(name, 42, 3072, 20)
        source = config["sub_dataset"]
        rows = [row for row in contexts if row["metadata"]["source"] == source]
        if not rows:
            raise ValueError(f"Missing metadata.source={source}")
        ids = [qa_id for row in rows for qa_id in row["metadata"]["qa_pair_ids"]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Repeated question identifiers for {source}")
        for row in rows:
            if not len(row["questions"]) == len(row["answers"]) == len(row["metadata"]["qa_pair_ids"]):
                raise ValueError(f"Misaligned QA fields for {source}")
        sources[name] = {
            "dataset": name,
            "source": source,
            "contexts": len(rows),
            "questions": len(ids),
            "unique_qa_pair_ids": len(set(ids)),
            "context_characters": sum(len(row["context"]) for row in rows),
        }
    unknown = {row["metadata"]["source"] for row in contexts if row["metadata"]["source"].startswith("icl_")} - {
        row["source"] for row in sources.values()
    }
    if unknown:
        raise ValueError(f"Unrecognized TTL sources: {sorted(unknown)}")
    return list(sources.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "audit"))
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    else:
        print(json.dumps(audit(), indent=2))
