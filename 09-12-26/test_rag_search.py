import unittest
from unittest.mock import Mock

from rag_search import (
    CHUNK_SIZE,
    DEFAULT_MIN_RELEVANCE,
    search_documents,
    split_page_text,
)


class RagSearchTests(unittest.TestCase):
    def test_chunks_stay_within_configured_size(self) -> None:
        text = "A sentence with useful details. " * 80

        chunks = split_page_text(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= CHUNK_SIZE for chunk in chunks))

    def test_chunks_do_not_split_words_at_the_overlap(self) -> None:
        words = [f"word{index:03d}" for index in range(120)]
        chunks = split_page_text(" ".join(words))

        self.assertTrue(
            all(
                chunk.split()[0] in words and chunk.split()[-1] in words
                for chunk in chunks
            )
        )

    def test_search_applies_minimum_relevance_cutoff(self) -> None:
        vector_store = Mock()
        vector_store.similarity_search_with_relevance_scores.return_value = []

        results = search_documents(
            vector_store,
            "a query unrelated to these documents",
            top_k=5,
            min_relevance=DEFAULT_MIN_RELEVANCE,
        )

        self.assertEqual(results, [])
        vector_store.similarity_search_with_relevance_scores.assert_called_once_with(
            "a query unrelated to these documents",
            k=5,
            score_threshold=DEFAULT_MIN_RELEVANCE,
        )


if __name__ == "__main__":
    unittest.main()
