import pytest

from linkingtk.blocking import AllPairs
from linkingtk.core.entity import Entity
from linkingtk.core.source import EntitySource


class _Source(EntitySource):
    def search(self, query: str, top_k: int = 10) -> list[Entity]:
        return []

    def get(self, entity_id: str) -> Entity | None:
        return None


def test_pairs_every_entity_with_every_target() -> None:
    a = [Entity(id="a1", labels=["x"]), Entity(id="a2", labels=["y"])]
    b = [Entity(id="b1", labels=["p"]), Entity(id="b2", labels=["q"])]
    pairs = AllPairs().candidate_pairs(a, b)
    assert [(e1.id, e2.id) for e1, e2 in pairs] == [
        ("a1", "b1"),
        ("a1", "b2"),
        ("a2", "b1"),
        ("a2", "b2"),
    ]


def test_refuses_oversized_cross_product() -> None:
    a = [Entity(id=f"a{i}", labels=["x"]) for i in range(3)]
    with pytest.raises(ValueError, match="max_pairs"):
        AllPairs(max_pairs=5).candidate_pairs(a, a)


def test_rejects_entity_source() -> None:
    with pytest.raises(TypeError):
        AllPairs().candidate_pairs([Entity(id="a", labels=["x"])], _Source())
