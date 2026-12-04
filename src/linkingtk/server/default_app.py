"""A ready-to-serve REST app with every linker that works without training.

[create_app][linkingtk.server.app.create_app] leaves it to the deployer to
construct linkers; this module is one such deployment, covering the linkers,
blocking strategies and entity sources that need no model checkpoint, GPU
or fitted weights, so it runs as-is on a CPU-only server:

    uvicorn linkingtk.server.default_app:app

Linkers:

- ``candidates`` -- returns the blocking strategy's candidate pairs as links,
  unscored. ``exact-match`` is the same linker under its older name.
- ``label-jaccard``, ``label-levenshtein`` -- label similarity (token-set
  Jaccard / normalized edit distance), best candidate per source entity.
- ``label-levenshtein-1to1`` -- as above, but a globally optimal one-to-one
  assignment (Entity Alignment between two KGs).
- ``description-jaccard`` -- gloss/description similarity (Word Sense
  Alignment).
- ``lesk`` -- a mention's context against each sense's gloss (WSD).
- ``llm-ea``, ``llm-el``, ``llm-wsd``, ``llm-wsa`` -- only when
  ``LINKINGTK_LLM_MODEL`` is set to a ``"<provider>/<model>"`` spec (see
  [create_client][linkingtk.llm.client.create_client]) and the provider's
  SDK and API key are available.

Blocking strategies (picked per request with the ``blocking`` field; without
one, a linker uses exact label match):

- ``exact`` -- identical labels; works with every source.
- ``ngram``, ``levenshtein`` -- approximate label match (inline targets only).
- ``tfidf-label``, ``tfidf-description`` -- TF-IDF cosine similarity of labels
  or descriptions (inline targets only).
- ``all-pairs`` -- no filtering, for small inline datasets.

Sources: ``wikidata`` and ``wikipedia`` (live APIs, queried on request) and
``wordnet`` when `wn` and its ``oewn:2021`` lexicon are installed.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from linkingtk.algorithms.base import DEFAULT_BLOCKING, BaseLinker
from linkingtk.algorithms.string_similarity import StringSimilarityLinker
from linkingtk.algorithms.wsd.lesk import LeskLinker
from linkingtk.blocking import AllPairs, EmbeddingSimilarityBlocker, ExactMatch, LabelOverlap
from linkingtk.blocking.base import BlockingStrategy
from linkingtk.core.entity import Entity
from linkingtk.core.result import AlignmentResult
from linkingtk.core.source import EntitySource
from linkingtk.matchers import OptimalMatcher
from linkingtk.server.app import create_app
from linkingtk.utils.graph import Graph

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger("linkingtk")

LLM_MODEL_ENV = "LINKINGTK_LLM_MODEL"


class CandidatesLinker(BaseLinker):
    """Returns the blocking strategy's candidate pairs directly as links (score 1.0)."""

    def link(
        self,
        dataset1: list[Entity],
        dataset2: list[Entity] | EntitySource,
        graph: Graph = None,
        blocking: BlockingStrategy = DEFAULT_BLOCKING,
    ) -> list[AlignmentResult]:
        pairs = blocking.candidate_pairs(dataset1, dataset2)
        return [AlignmentResult(source_id=a.id, target_id=b.id) for a, b in pairs]


_DESCRIPTIONS = {
    # Linkers
    "candidates": "Blocking candidates returned as links, unscored.",
    "exact-match": "Alias of 'candidates'; with the default blocking, exact label matches.",
    "label-jaccard": "Best candidate by token-set Jaccard similarity of labels.",
    "label-levenshtein": "Best candidate by normalized edit-distance similarity of labels.",
    "label-levenshtein-1to1": "Label edit-distance similarity, optimal one-to-one assignment.",
    "description-jaccard": "Best candidate by Jaccard similarity of descriptions (glosses).",
    "lesk": "Simplified Lesk: mention context vs. sense gloss word overlap (WSD).",
    "llm-ea": "LLM picks the matching entity (entity alignment).",
    "llm-el": "LLM picks the matching entity (entity linking).",
    "llm-wsd": "LLM picks the matching sense (word sense disambiguation).",
    "llm-wsa": "LLM picks the matching sense (word sense alignment).",
    # Blocking strategies
    "exact": "Identical labels (case-sensitive; works with every source).",
    "ngram": "Up to 10 candidates sharing the most character trigrams with a label.",
    "levenshtein": "Up to 10 candidates with the closest labels by edit distance.",
    "tfidf-label": "Up to 10 candidates with the most similar labels by TF-IDF cosine.",
    "tfidf-description": "Up to 10 candidates with the most similar descriptions by TF-IDF.",
    "all-pairs": "Every source paired with every target (small inline datasets only).",
    # Sources
    "wikidata": "Live Wikidata search (QIDs).",
    "wikipedia": "Live Wikipedia search (page titles).",
    "wordnet": "Open English WordNet 2021 synsets.",
}


def default_linkers(llm_model: str | None = None) -> dict[str, BaseLinker]:
    """Linkers that need no training, plus LLM linkers when ``llm_model`` is given.

    Args:
        llm_model: A ``"<provider>/<model>"`` spec for
            [create_client][linkingtk.llm.client.create_client]. If the
            client can't be built (missing SDK or API key), the LLM linkers
            are left out with a warning rather than failing startup.
    """
    candidates = CandidatesLinker()
    linkers: dict[str, BaseLinker] = {
        "candidates": candidates,
        "exact-match": candidates,
        "label-jaccard": StringSimilarityLinker(metric="jaccard"),
        "label-levenshtein": StringSimilarityLinker(metric="levenshtein"),
        "label-levenshtein-1to1": StringSimilarityLinker(
            metric="levenshtein", matching=OptimalMatcher()
        ),
        "description-jaccard": StringSimilarityLinker(
            source_field="description", target_field="description", metric="jaccard"
        ),
        "lesk": LeskLinker(),
    }
    if llm_model:
        linkers.update(_llm_linkers(llm_model))
    return linkers


def _llm_linkers(model: str) -> dict[str, BaseLinker]:
    from linkingtk.algorithms.llm import LlmBaseLinker
    from linkingtk.llm.client import create_client

    try:
        client = create_client(model)
    except Exception as exc:  # missing SDK, bad spec, missing API key, ...
        logger.warning("LLM linkers disabled: could not create client for %r: %s", model, exc)
        return {}
    return {f"llm-{task}": LlmBaseLinker(client, task=task) for task in ("ea", "el", "wsd", "wsa")}


def default_blockings(top_k: int = 10) -> dict[str, BlockingStrategy]:
    """Blocking strategies a request can choose from by name.

    Args:
        top_k: How many candidates the ranked strategies keep per source
            entity (and how many results ``exact`` asks an
            ``EntitySource`` for per label).
    """
    return {
        "exact": ExactMatch(top_k=top_k),
        "ngram": LabelOverlap(metric="ngram", max_matches=top_k),
        "levenshtein": LabelOverlap(metric="levenshtein", max_matches=top_k),
        "tfidf-label": EmbeddingSimilarityBlocker(field="label", top_k=top_k),
        "tfidf-description": EmbeddingSimilarityBlocker(field="description", top_k=top_k),
        "all-pairs": AllPairs(),
    }


def default_sources(
    include_network: bool = True, wordnet_lexicon: str = "oewn:2021"
) -> dict[str, EntitySource]:
    """Entity sources available in this environment.

    Args:
        include_network: Register the live ``wikidata`` and ``wikipedia``
            sources (they make HTTP calls when a request uses them).
        wordnet_lexicon: The `wn` lexicon served as ``wordnet``, if it is
            installed.
    """
    sources: dict[str, EntitySource] = {}
    if include_network:
        try:
            from linkingtk.sources.wikidata import WikidataEntitySource
            from linkingtk.sources.wikipedia import WikipediaEntitySource

            sources["wikidata"] = WikidataEntitySource()
            sources["wikipedia"] = WikipediaEntitySource()
        except Exception as exc:  # requests not installed
            logger.info("Wikidata/Wikipedia sources unavailable: %s", exc)
    try:
        import wn

        from linkingtk.sources.wn import WnEntitySource

        if wn.lexicons(lexicon=wordnet_lexicon):
            sources["wordnet"] = WnEntitySource(lexicon=wordnet_lexicon)
    except Exception as exc:  # wn not installed, or its database isn't set up
        logger.info("WordNet source unavailable: %s", exc)
    return sources


def create_default_app(
    llm_model: str | None = None,
    include_network_sources: bool = True,
    top_k: int = 10,
) -> FastAPI:
    """Build the REST app from this module's default linkers, blockings and sources.

    Args:
        llm_model: See [default_linkers][linkingtk.server.default_app.default_linkers].
            Defaults to the ``LINKINGTK_LLM_MODEL`` environment variable.
        include_network_sources: See
            [default_sources][linkingtk.server.default_app.default_sources].
        top_k: See [default_blockings][linkingtk.server.default_app.default_blockings].
    """
    if llm_model is None:
        llm_model = os.environ.get(LLM_MODEL_ENV) or None
    return create_app(
        linkers=default_linkers(llm_model),
        sources=default_sources(include_network=include_network_sources),
        blockings=default_blockings(top_k=top_k),
        descriptions=_DESCRIPTIONS,
    )


app: FastAPI  # built lazily by __getattr__ below


def __getattr__(name: str) -> FastAPI:
    # `app` is built on first access (e.g. by uvicorn), so importing the
    # helpers above has no side effects.
    if name == "app":
        global app
        app = create_default_app()
        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
