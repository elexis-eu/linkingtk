# REST server mode

[`create_app`](../reference/server.md) wraps any [`BaseLinker`](../reference/algorithms.md)
as a REST service, mainly by exposing
[`BaseLinker.link`](../reference/algorithms.md) as `POST /link/{linker_name}`.
The deployer constructs whatever linker(s)/[`EntitySource`](../reference/core.md)(s)
they need in Python -- however they need to (model paths, device,
checkpoints, API keys, ...) -- and registers them by name; there's no
generic "build a linker from JSON config" layer, since the ~25 linkers in
this library have very different constructors.

```python
--8<-- "examples/rest_server_example.py"
```

Run with:

```bash
uv run python examples/rest_server_example.py
```

or, for production-style deployment where `uvicorn` manages the process:

```bash
uvicorn examples.rest_server_example:app
```

Requires the `server` extra: `uv sync --extra server` (or `pip install
"linkingtk[server]"`).

## Ready-made deployment

[`linkingtk.server.default_app`](../reference/server.md) registers every
linker that needs no training, model checkpoint or GPU, plus a choice of
blocking strategies and the live Wikidata/Wikipedia sources:

```bash
uvicorn linkingtk.server.default_app:app
```

| Linker | What it does |
| --- | --- |
| `candidates` (alias `exact-match`) | Returns the blocking strategy's candidates as links, unscored |
| `label-jaccard` | Best candidate by token-set Jaccard similarity of labels |
| `label-levenshtein` | Best candidate by normalized edit-distance similarity of labels |
| `label-levenshtein-1to1` | Same, as a globally optimal one-to-one assignment (entity alignment) |
| `description-jaccard` | Best candidate by Jaccard similarity of descriptions (word sense alignment) |
| `lesk` | Mention context vs. sense gloss word overlap (WSD) |
| `llm-ea`, `llm-el`, `llm-wsd`, `llm-wsa` | An LLM picks the match; only when `LINKINGTK_LLM_MODEL` is set, e.g. `anthropic/<model>`, `openai/<model>` or `ollama/llama3.1` |

| Blocking | Candidates per source entity |
| --- | --- |
| `exact` | Targets with an identical label (also works with a named source) |
| `ngram` | Up to 10 sharing the most character trigrams with a label |
| `levenshtein` | Up to 10 with the closest labels by edit distance |
| `tfidf-label`, `tfidf-description` | Up to 10 with the most similar labels/descriptions by TF-IDF cosine |
| `all-pairs` | Every target (small inline datasets only) |

Only `exact` works with a named source such as `wikidata`; the others need
`dataset2_entities` and return 400 otherwise. A `wordnet` source is added
when `wn` and its `oewn:2021` lexicon are installed. For other
combinations, call `create_default_app()`'s building blocks
(`default_linkers`, `default_blockings`, `default_sources`) from your own
module and pass them to `create_app` alongside your own linkers.

## Endpoints

- `GET /health` -- liveness check.
- `GET /linkers` -- names of the registered linkers.
- `GET /sources` -- names of the registered entity sources.
- `GET /blockings` -- names of the registered blocking strategies.
- `GET /catalog` -- all of the above, each with its type and a short
  description.
- `POST /link/{linker_name}` -- runs `link()`. A `multipart/form-data`
  request with:
    - `request` (required): a JSON object with `dataset1` (a list of
      entities) and *exactly one* of `dataset2_entities` (a list of
      entities, sent inline) or `dataset2_source` (the name of a
      pre-registered `EntitySource`, passed straight through to `link()` so
      search-based blocking still works instead of materializing every
      candidate). Optionally `blocking`, the name of a registered
      blocking strategy; without it, the linker uses its own default
      (usually exact label match).
    - `graph` (optional): an uploaded file with the supporting graph.
    - `graph_format` (optional, default `"triples"`): `"triples"` for a
      JSON list of `[subject, predicate, object]` triples, `"rdf"` for any
      RDF serialization `rdflib` can parse (Turtle, N-Triples, RDF/XML,
      JSON-LD, ...), or `"graphml"` / `"gexf"` / `"edgelist"` for the
      matching NetworkX file format.

Response: a JSON list of `{"source_id", "target_id", "score",
"alternatives"}` objects, mirroring
[`AlignmentResult`](../reference/core.md).

## Targeting an EntitySource by name

Pass a `sources` dict to `create_app` alongside `linkers` to let requests
reference a live source (Wikidata, a local vector index, ...) instead of
sending `dataset2` inline:

```python
app = create_app(
    linkers={"exact-match": ExactMatchLinker()},
    sources={"wikidata": WikidataEntitySource()},
)
```

```bash
curl -X POST localhost:8000/link/exact-match \
  -F 'request={"dataset1":[{"id":"s1","labels":["cat"]}],"dataset2_source":"wikidata"}'
```

## Uploading a graph

```bash
curl -X POST localhost:8000/link/my-linker \
  -F 'request={"dataset1":[...],"dataset2_entities":[...]}' \
  -F 'graph_format=rdf' \
  -F 'graph=@my_graph.ttl'
```

## Choosing a blocking strategy

Register strategies with `create_app(..., blockings={...})`, then name one
in the request to look past exact label matches:

```bash
curl -X POST localhost:8000/link/label-levenshtein   -F 'request={"dataset1":[{"id":"s1","labels":["colour"]}],
               "dataset2_entities":[{"id":"t1","labels":["color"]}],
               "blocking":"levenshtein"}'
```

A strategy that can't serve the request (e.g. one that must index the whole
target set, used with a named source) returns 400.
