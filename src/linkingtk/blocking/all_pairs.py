"""Cartesian-product blocking strategy (no filtering at all)."""

from __future__ import annotations

from linkingtk.blocking.base import BlockingStrategy
from linkingtk.core.entity import Entity
from linkingtk.core.source import EntitySource


class AllPairs(BlockingStrategy):
    """Pairs every ``dataset1`` entity with every ``dataset2`` entity.

    Leaves all the filtering to the linker's own scorer. Useful for small
    inline datasets where labels need not overlap at all (e.g. Word Sense
    Alignment by gloss similarity, or Lesk over a handful of senses),
    where any label-based blocker would drop the real match before it is
    ever scored.

    Args:
        max_pairs: Refuse (``ValueError``) to generate more than this many
            pairs, since the cost grows with ``len(dataset1) * len(dataset2)``.
            ``None`` disables the check.
    """

    def __init__(self, max_pairs: int | None = 1_000_000) -> None:
        self.max_pairs = max_pairs

    def candidate_pairs(
        self, dataset1: list[Entity], dataset2: list[Entity] | EntitySource
    ) -> list[tuple[Entity, Entity]]:
        if isinstance(dataset2, EntitySource):
            raise TypeError(
                "AllPairs requires a fully materialized list[Entity] for dataset2 "
                "-- an EntitySource can't be enumerated."
            )
        total = len(dataset1) * len(dataset2)
        if self.max_pairs is not None and total > self.max_pairs:
            raise ValueError(
                f"AllPairs would generate {total} pairs, more than max_pairs={self.max_pairs}; "
                "use a filtering blocking strategy instead."
            )
        return [(entity1, entity2) for entity1 in dataset1 for entity2 in dataset2]
