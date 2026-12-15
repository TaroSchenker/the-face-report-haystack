# the-face-report-haystack

[Haystack](https://haystack.deepset.ai/) 2.x/3.x components and keyless MCP examples for face-shape eyewear, hairstyle, and beard guides plus 2.05M-analysis dataset statistics from [The Face Report](https://thefacereport.com/developers).

No account or API key is required. All styling data and published statistics are first-party editorial and aggregated dataset reference material (no clinical, medical, or beauty-score outputs).

## Components

- **`FaceShapeGuideLoader`** — Converts all 6 face-shape styling guides (`oval`, `round`, `square`, `heart`, `diamond`, `oblong`) and the 2,048,842-analysis distribution dataset (1 August to 31 October 2026, CC-BY 4.0, DOI `10.5281/zenodo.24868025`) into typed Haystack `Document` objects locally for BM25 or vector RAG pipelines.
- **`FaceShapeStyleLookup`** — Queries `https://thefacereport.com/api/v1/face-shape-styles?shape=<shape>&category=<cat>` with strict allowlist validation (`oval|round|square|heart|diamond|oblong`, `all|eyewear|hairstyles|beards`) and optional deterministic offline fallback.
- **`FaceShapeStatsFetcher`** — Fetches `https://thefacereport.com/api/v1/face-shape-stats` (or bundled dataset with `offline=True`) and emits a summary `Document`, per-shape `Document`s, and the structured stats dict.

## Installation

```bash
pip install git+https://github.com/TaroSchenker/the-face-report-haystack.git
```

For the Streamable HTTP MCP example:

```bash
pip install mcp-haystack
```

## Quick Start: Local BM25 Style RAG Pipeline

```python
from haystack import Pipeline
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from the_face_report_haystack import FaceShapeGuideLoader

store = InMemoryDocumentStore()
indexing = Pipeline()
indexing.add_component("loader", FaceShapeGuideLoader(include_stats=True))
indexing.add_component("writer", DocumentWriter(document_store=store))
indexing.connect("loader.documents", "writer.documents")
indexing.run({})

retriever = InMemoryBM25Retriever(document_store=store, top_k=2)
docs = retriever.run(query="cat-eye browline prominent cheekbones narrow forehead")["documents"]
print(docs[0].id, "->", docs[0].meta["source_url"])
```

## Using the Hosted MCP Server via `mcp-haystack`

The Face Report runs a keyless Streamable HTTP MCP server (`face-shape-hairstyle-finder`) at `https://thefacereport.com/api/mcp`:

```python
from haystack_integrations.tools.mcp import MCPToolset, StreamableHttpServerInfo

server = StreamableHttpServerInfo(url="https://thefacereport.com/api/mcp")
toolset = MCPToolset(
    server_info=server,
    tool_names=["find_face_shape", "styles_for_face_shape", "face_shape_statistics"],
    eager_connect=True,
)
```

Pass `toolset` directly to a Haystack `Agent` alongside your chat generator. No photos are ever sent to these tools.

## Testing

```bash
python -m unittest discover -s tests -v
```

## Links & License

- Website: https://thefacereport.com/
- API & MCP Documentation: https://thefacereport.com/developers
- Face Shape Tool: https://thefacereport.com/tools/face-shape
- Published Statistics (CC-BY 4.0, DOI `10.5281/zenodo.24868025`): https://thefacereport.com/guides/face-shape-statistics
- Code License: MIT
