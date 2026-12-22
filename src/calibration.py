"""Select a fusion weight using only sequential, observed demonstrations."""

import random
from collections import deque
from dataclasses import dataclass
from statistics import mean
from time import perf_counter

from tqdm.auto import tqdm

from .adapter import AGENT_NAME, LocalBM25Agent, RetrievalFailure
from .llm_backend import InferenceError
from .memory import Record
from .scoring import normalize_class

from utils.templates import get_template


@dataclass(frozen=True)
class CalibrationSettings:
    blocks: int = 4
    probes_per_block: int = 2
    alphas: tuple[float, ...] = (0.0, 0.5, 1.0)
    window: int = 6
    minimum_probes: int = 2


def _evaluate_probe(agent, record, block_id, template, alphas):
    """Compare every weight on the same hidden target and memory prefix."""
    if agent.index.records[-1].stream_position >= record.stream_position:
        raise RuntimeError("A calibration probe was present during prediction")
    formatted = template.format(question=record.text)
    results = {}
    for alpha in alphas:
        agent.alpha = alpha
        start = perf_counter()
        try:
            output = agent.answer(record.text, formatted, block_id, record.stream_position)
            result = {
                "score": int(normalize_class(output["output"]) == record.label),
                "status": "ok",
                "input_len": output["input_len"],
                "output_len": output["output_len"],
            }
        except (InferenceError, RetrievalFailure) as exc:
            result = {"status": getattr(exc, "status", "retrieval_failed"), "error": str(exc)}
        result["seconds"] = perf_counter() - start
        results[str(alpha)] = result
    return results


def choose_alpha(averages: dict, fixed: float) -> float:
    """Break ties in favor of the weight closest to M1, then the smaller one."""
    return max(averages, key=lambda a: (averages[a], -abs(a - fixed), -a))


def calibrate(
    agent: LocalBM25Agent,
    records: list[Record],
    settings: CalibrationSettings,
    config: dict,
) -> tuple[float, list[dict]]:
    """Evaluate each probe on the previous blocks before revealing its target."""
    index = agent.index
    fixed = index.settings.alpha
    alpha = fixed
    scores = {candidate: deque(maxlen=settings.window) for candidate in settings.alphas}
    template = get_template(config["sub_dataset"], "query", AGENT_NAME)
    rng = random.Random(config["seed"])
    history = []
    seen = set()
    blocks = tqdm(range(settings.blocks), desc="M2 calibration", unit="block", leave=False)
    for position in blocks:
        start_time = perf_counter()
        first = len(records) * position // settings.blocks
        last = len(records) * (position + 1) // settings.blocks
        block = records[first:last]
        eligible = [r for r in block if r.text not in seen]
        count = min(len(eligible), settings.probes_per_block) if index.records else 0
        evaluated = []
        for record in rng.sample(eligible, count):
            sample = _evaluate_probe(
                agent, record, position, template, settings.alphas
            )
            paired = all(value["status"] == "ok" for value in sample.values())
            if paired:
                for candidate, window in scores.items():
                    window.append(sample[str(candidate)]["score"])
            evaluated.append({
                "record_id": record.record_id,
                "position": record.stream_position,
                "paired": paired,
                "candidates": sample,
            })

        averages = {a: mean(window) if window else None for a, window in scores.items()}
        observed = len(scores[fixed])
        if observed >= settings.minimum_probes:
            alpha = choose_alpha(averages, fixed)

        # Reveal this block only after every policy has finished its predictions.
        agent.observe(block)
        seen.update(record.text for record in block)
        history.append({
            "block": position + 1,
            "prior_records": first,
            "records": last,
            "prototypes": len(index.prototypes),
            "eligible_probes": len(eligible),
            "paired_window": observed,
            "scores": {str(a): score for a, score in averages.items()},
            "alpha": alpha,
            "probes": evaluated,
            "seconds": perf_counter() - start_time,
        })
        blocks.set_postfix(alpha=alpha, probes=observed)
    return alpha, history
