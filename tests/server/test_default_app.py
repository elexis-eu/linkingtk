import json

import pytest
from fastapi.testclient import TestClient

from linkingtk.server import default_app
from linkingtk.server.default_app import create_default_app, default_linkers


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv(default_app.LLM_MODEL_ENV, raising=False)
    return TestClient(create_default_app(include_network_sources=False))


def _link(client: TestClient, linker: str, **body) -> list[dict]:
    response = client.post(f"/link/{linker}", data={"request": json.dumps(body)})
    assert response.status_code == 200, response.text
    return response.json()


def test_registers_training_free_linkers(client: TestClient) -> None:
    assert client.get("/linkers").json() == [
        "candidates",
        "description-jaccard",
        "exact-match",
        "label-jaccard",
        "label-levenshtein",
        "label-levenshtein-1to1",
        "lesk",
    ]
    assert client.get("/blockings").json() == [
        "all-pairs",
        "exact",
        "levenshtein",
        "ngram",
        "tfidf-description",
        "tfidf-label",
    ]
    catalog = client.get("/catalog").json()
    assert all(item["description"] for item in catalog["linkers"] + catalog["blockings"])


def test_exact_match_keeps_its_old_behavior(client: TestClient) -> None:
    links = _link(
        client,
        "exact-match",
        dataset1=[{"id": "s1", "labels": ["cat"]}],
        dataset2_entities=[{"id": "t1", "labels": ["cat"]}, {"id": "t2", "labels": ["dog"]}],
    )
    assert [(link["source_id"], link["target_id"]) for link in links] == [("s1", "t1")]


def test_fuzzy_blocking_finds_misspelled_label(client: TestClient) -> None:
    body = {
        "dataset1": [{"id": "s1", "labels": ["colour"]}],
        "dataset2_entities": [
            {"id": "t1", "labels": ["color"]},
            {"id": "t2", "labels": ["flavour"]},
        ],
    }
    assert _link(client, "label-levenshtein", **body) == []  # no exact label match
    links = _link(client, "label-levenshtein", **body, blocking="levenshtein")
    assert links[0]["target_id"] == "t1"
    assert links[0]["alternatives"] == ["t2"]


def test_lesk_with_all_pairs(client: TestClient) -> None:
    links = _link(
        client,
        "lesk",
        blocking="all-pairs",
        dataset1=[{"id": "m1", "labels": ["bank"], "context": "I deposited money at the bank"}],
        dataset2_entities=[
            {"id": "bank.n.01", "labels": ["bank"], "description": "sloping land beside water"},
            {"id": "bank.n.02", "labels": ["bank"], "description": "institution for money"},
        ],
    )
    assert links[0]["target_id"] == "bank.n.02"


def test_llm_linkers_need_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not any(name.startswith("llm-") for name in default_linkers())

    class _FakeClient:
        pass

    monkeypatch.setattr("linkingtk.llm.client.create_client", lambda model: _FakeClient())
    linkers = default_linkers(llm_model="ollama/llama3.1")
    assert {"llm-ea", "llm-el", "llm-wsd", "llm-wsa"} <= linkers.keys()


def test_llm_linkers_skipped_when_client_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(model: str):
        raise ValueError("no API key")

    monkeypatch.setattr("linkingtk.llm.client.create_client", _fail)
    assert not any(name.startswith("llm-") for name in default_linkers(llm_model="openai/x"))


def test_app_attribute_is_built_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(default_app.LLM_MODEL_ENV, raising=False)
    monkeypatch.delattr(default_app, "app", raising=False)
    assert default_app.app.title == "linkingtk REST server"
