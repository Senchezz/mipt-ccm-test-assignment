"""Keep the official evaluator and report the narrow numeric response correction."""

import re
from collections import defaultdict

from .upstream import enable_upstream

enable_upstream()

from utils.eval_other_utils import drqa_exact_match_score, metrics_summarization

NUMERIC = re.compile(r"\s*(?:answer\s*:\s*)?(?:label\s*:\s*)?(\d+)\s*", re.I)


def normalize_class(text: str) -> str | None:
    """Accept a bare number or the upstream-requested prefixed label."""
    match = NUMERIC.fullmatch(text)
    return match[1] if match else None


def score_result(output: dict, query, config: dict, query_id: int) -> dict:
    """Produce an upstream per-query result augmented by control metrics."""
    _, results = metrics_summarization(
        output, query.formatted, query.answer, config, defaultdict(list), [],
        query_id=query_id, qa_pair_id=query.qa_pair_id,
    )
    result = results[0]
    normalized = normalize_class(result["output"])
    result.update(
        parsed_numeric=normalized,
        parse_error=normalized is None,
        exact_match_upstream=result["exact_match"],
        exact_match=int(normalized is not None and any(
            drqa_exact_match_score(normalized, answer) for answer in query.answer
        )),
        gold_coverage=int(bool(set(query.answer).intersection(result["retrieved_groups"]))),
    )
    return result
