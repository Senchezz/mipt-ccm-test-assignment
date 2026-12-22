"""Global and hierarchical BM25 over demonstrations with a shared prompt budget."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .memory import Record, analyze


@dataclass(frozen=True)
class RetrievalSettings:
    alpha: float = 0.5
    top_groups: int = 8
    local_top_r: int = 3
    prototype_terms: int = 48
    min_support: int = 2
    global_first: int = 2
    prototype: str = "compact"


def minmax(scores: np.ndarray) -> np.ndarray:
    """Map scores to [0, 1], giving a constant signal no ranking weight."""
    low, high = scores.min(), scores.max()
    return (scores - low) / (high - low) if high > low else np.zeros_like(scores)


class MemoryIndex:
    """Observe records in order, then refresh both indexes before searching."""

    def __init__(self, settings: RetrievalSettings, hierarchical: bool = False):
        self.settings = settings
        self.hierarchical = hierarchical
        self.records: list[Record] = []
        self.members: dict[str, list[int]] = defaultdict(list)
        self.term_counts: dict[str, Counter] = defaultdict(Counter)
        self.term_support: dict[str, Counter] = defaultdict(Counter)
        self.group_names: list[str] = []
        self.prototypes: dict[str, tuple[str, ...]] = {}
        self.group_index: BM25Okapi | None = None
        self.exemplar_index: BM25Okapi | None = None
        self.member_indices: tuple[np.ndarray, ...] = ()
        self.dirty = False

    def observe(self, block: Sequence[Record]) -> None:
        """Store one block and update document support for observed groups."""
        for record in block:
            index = len(self.records)
            self.records.append(record)
            if self.hierarchical:
                for group in record.groups:
                    self.members[group].append(index)
                    self.term_counts[group].update(record.tokens)
                    self.term_support[group].update(set(record.tokens))
        self.dirty = True

    def _prototype(self, group: str, group_frequency: Counter) -> tuple[str, ...]:
        if self.settings.prototype == "concat":
            return tuple(term for i in self.members[group] for term in self.records[i].tokens)

        counts = self.term_counts[group]
        support = self.term_support[group]
        eligible = [word for word in counts if support[word] >= self.settings.min_support]
        # Rare groups can have no repeated term. Keep them searchable.
        if not eligible:
            eligible = list(counts)

        def weight(word: str) -> float:
            idf = 1 + math.log((1 + len(self.members)) / (1 + group_frequency[word]))
            return math.log1p(counts[word]) * idf

        ranked = sorted(eligible, key=lambda word: (-weight(word), word))
        return tuple(ranked[:self.settings.prototype_terms])

    def rebuild(self) -> None:
        """Refresh corpus-wide IDF and the prototypes after each observed block."""
        documents = [record.tokens for record in self.records]
        self.exemplar_index = BM25Okapi(documents) if any(documents) else None

        frequency = Counter(word for counts in self.term_counts.values() for word in counts)
        self.prototypes = {
            group: self._prototype(group, frequency)
            for group, counts in self.term_counts.items() if counts
        }
        self.group_names = sorted(self.prototypes)
        self.member_indices = tuple(np.asarray(self.members[name]) for name in self.group_names)
        prototypes = [self.prototypes[name] for name in self.group_names]
        self.group_index = BM25Okapi(prototypes) if prototypes else None
        self.dirty = False

    def _select_groups(self, terms, scores: np.ndarray, alpha: float) -> list[int]:
        # Use the same exemplar IDF for all groups, even when their sizes differ.
        local = []
        for members in self.member_indices:
            r = min(self.settings.local_top_r, len(members))
            local.append(np.partition(scores[members], -r)[-r:].mean())

        prototype = self.group_index.get_scores(terms)
        combined = alpha * minmax(prototype) + (1 - alpha) * minmax(np.asarray(local))
        order = np.argsort(-combined, kind="stable")
        return [i for i in order[:self.settings.top_groups] if combined[i] > 0]

    def rank(self, query: str, alpha: float) -> tuple[list[int], tuple[str, ...]]:
        """Rank members by the global exemplar index and a fused group signal."""
        if self.dirty:
            raise RuntimeError("Rebuild indexes after observing records")
        if self.exemplar_index is None:
            return list(range(len(self.records))), ()
        terms = analyze(query)
        scores = self.exemplar_index.get_scores(terms)
        global_order = np.argsort(-scores, kind="stable").tolist()
        if self.group_index is None:
            return global_order, ()

        selected = self._select_groups(terms, scores, alpha)
        preferred = {i for group in selected for i in self.members[self.group_names[group]]}
        head = global_order[:self.settings.global_first]
        tail = global_order[self.settings.global_first:]
        # The two partitions retain the global BM25 order within each priority level.
        return (
            head + [i for i in tail if i in preferred] + [i for i in tail if i not in preferred],
            tuple(self.group_names[i] for i in selected),
        )


def memory_block(records: Sequence[Record]) -> str:
    """Mirror the vendor's memory section for independent budget accounting."""
    return "\n".join(f"Memory {i}:\n{record.raw_record}\n" for i, record in enumerate(records, 1))


def pack_memory(
    records: Sequence[Record], order: Sequence[int], budget: int, count: Callable[[str], int],
    standalone_tokens: Sequence[int],
) -> tuple[list[Record], int]:
    """Greedily pack complete records, then enforce the exact rendered limit."""
    selected = []
    draft_tokens = 0
    for index in order:
        estimated = standalone_tokens[index] + 6
        if draft_tokens + estimated <= budget:
            selected.append(records[index])
            draft_tokens += estimated
        if budget - draft_tokens < 8:
            break

    while selected:
        chronological = sorted(selected, key=lambda record: record.stream_position)
        cost = count(memory_block(chronological))
        if cost <= budget:
            return chronological, cost
        selected.pop()
    return [], 0
