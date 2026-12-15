"""Local keyless Haystack BM25 RAG pipeline indexing all 6 face-shape styling guides
and the 2.05M-analysis dataset statistics from The Face Report.
"""

from haystack import Pipeline
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore

from the_face_report_haystack import FaceShapeGuideLoader


def main() -> None:
    store = InMemoryDocumentStore()

    indexing = Pipeline()
    indexing.add_component("loader", FaceShapeGuideLoader(include_stats=True))
    indexing.add_component("writer", DocumentWriter(document_store=store))
    indexing.connect("loader.documents", "writer.documents")
    indexing.run({})

    query_pipe = Pipeline()
    query_pipe.add_component("retriever", InMemoryBM25Retriever(document_store=store, top_k=2))

    queries = [
        "cat-eye browline glasses prominent cheekbones narrow forehead",
        "soften angular square jawline curved frames waves",
        "most common rarest face shape distribution statistics zenodo",
    ]

    print(f"Indexed {store.count_documents()} documents locally (no API key required).")
    for query in queries:
        result = query_pipe.run({"retriever": {"query": query}})
        top = result["retriever"]["documents"][0]
        print(f"  Query: {query!r}")
        print(f"    -> Top hit: {top.id} ({top.meta.get('source_url')})")


if __name__ == "__main__":
    main()
