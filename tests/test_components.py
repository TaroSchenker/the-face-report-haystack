import unittest

from haystack import Pipeline
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore

from the_face_report_haystack import (
    VALID_CATEGORIES,
    VALID_SHAPES,
    FaceShapeGuideLoader,
    FaceShapeStatsFetcher,
    FaceShapeStyleLookup,
    normalize_category,
    normalize_face_shape,
)


class TestTheFaceReportHaystack(unittest.TestCase):
    def test_loader_returns_six_guides_plus_stats(self) -> None:
        docs = FaceShapeGuideLoader().run()["documents"]
        self.assertEqual(len(docs), 7)
        guide_shapes = {d.meta["shape"] for d in docs if d.meta["doc_type"] == "face_shape_guide"}
        self.assertEqual(guide_shapes, set(VALID_SHAPES))
        stats_docs = [d for d in docs if d.meta["doc_type"] == "face_shape_statistics"]
        self.assertEqual(len(stats_docs), 1)
        self.assertEqual(stats_docs[0].meta["total_analyses"], 2048842)

        eyewear_only = FaceShapeGuideLoader(include_stats=False, category="eyewear").run()["documents"]
        self.assertEqual(len(eyewear_only), 6)
        for doc in eyewear_only:
            self.assertIn("Eyewear Recommendations:", doc.content)
            self.assertNotIn("Beard Style Recommendations:", doc.content)

    def test_strict_allowlist_and_injection_rejection(self) -> None:
        self.assertEqual(normalize_face_shape(" Oval "), "oval")
        self.assertIsNone(normalize_face_shape("../etc/passwd"))
        self.assertIsNone(normalize_face_shape("oval&admin=1"))
        self.assertEqual(normalize_category("glasses"), "eyewear")
        self.assertEqual(normalize_category("haircuts"), "hairstyles")
        self.assertIsNone(normalize_category("eyewear;drop"))

        lookup = FaceShapeStyleLookup(offline=True)
        with self.assertRaises(ValueError):
            lookup.run("../etc/passwd")
        with self.assertRaises(ValueError):
            lookup.run("oval", category="invalid_cat")

        fetcher = FaceShapeStatsFetcher(offline=True)
        with self.assertRaises(ValueError):
            fetcher.run(highlight_shape="triangle")

    def test_offline_style_lookup_all_shapes_and_categories(self) -> None:
        lookup = FaceShapeStyleLookup(offline=True)
        for shape in VALID_SHAPES:
            for category in VALID_CATEGORIES:
                res = lookup.run(shape=shape, category=category)
                self.assertEqual(res["styles"]["shape"], shape)
                self.assertEqual(res["document"].meta["shape"], shape)
                self.assertEqual(res["document"].meta["category"], category)

    def test_offline_stats_fetcher(self) -> None:
        res = FaceShapeStatsFetcher(offline=True).run(highlight_shape="diamond")
        self.assertEqual(res["stats"]["totalAnalyses"], 2048842)
        self.assertEqual(len(res["stats"]["shapes"]), 6)
        self.assertEqual(len(res["documents"]), 7)
        self.assertIn("Diamond: 5.4% (110,929 analyses) [highlighted]", res["document"].content)
        self.assertIn("not of people", res["document"].content)

    def test_bm25_rag_pipeline_end_to_end(self) -> None:
        store = InMemoryDocumentStore()
        pipe = Pipeline()
        pipe.add_component("loader", FaceShapeGuideLoader(include_stats=True))
        pipe.add_component("writer", DocumentWriter(document_store=store))
        pipe.connect("loader.documents", "writer.documents")
        pipe.run({})
        self.assertEqual(store.count_documents(), 7)

        retriever = InMemoryBM25Retriever(document_store=store, top_k=2)
        diamond_hits = retriever.run(
            query="cat-eye browline prominent cheekbones narrow forehead"
        )["documents"]
        self.assertEqual(diamond_hits[0].meta["shape"], "diamond")

        square_hits = retriever.run(
            query="soften angular jawline curved frames waves"
        )["documents"]
        self.assertEqual(square_hits[0].meta["shape"], "square")

        stats_hits = retriever.run(
            query="most common rarest face shape distribution statistics zenodo"
        )["documents"]
        self.assertEqual(stats_hits[0].id, "tfr:stats:overview")


if __name__ == "__main__":
    unittest.main()
