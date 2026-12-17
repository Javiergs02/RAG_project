"""VectorStore tests with a fake embedding function, so no model has to be downloaded."""

import chromadb
import pytest

from app.ingestion import Chunk
from app.vector_store import VectorStore


class ConstantEmbedding(chromadb.EmbeddingFunction):
    """Every text gets the same vector: semantic search cannot tell chunks apart, so any
    ordering must come from the keyword side."""

    def __init__(self) -> None:
        pass

    def __call__(self, input):  # noqa: A002 (name required by Chroma)
        return [[1.0, 0.0, 0.0] for _ in input]

    @staticmethod
    def name() -> str:
        return "constant"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return ConstantEmbedding()


CHUNKS = [
    Chunk("The schematic editor draws circuits.", "a.pdf", 1),
    Chunk("Footprint files use the kicad_mod extension.", "a.pdf", 2),
    Chunk("The board editor places tracks.", "b.pdf", 3),
]


def make_store(tmp_path, hybrid):
    store = VectorStore(
        tmp_path, "test", "unused", hybrid=hybrid, embedding_function=ConstantEmbedding()
    )
    store.replace(CHUNKS)
    return store


def test_hybrid_search_uses_the_keyword_ranking(tmp_path):
    (best,) = make_store(tmp_path, hybrid=True).search("kicad_mod extension", k=1).chunks
    assert (best.source, best.page) == ("a.pdf", 2)


def test_semantic_only_search_ignores_keywords(tmp_path):
    results = make_store(tmp_path, hybrid=False).search("kicad_mod extension", k=3).chunks
    assert len(results) == 3  # all tie semantically; no keyword reordering is applied


def test_search_returns_chunks_with_their_metadata(tmp_path):
    (best,) = make_store(tmp_path, hybrid=True).search("board tracks", k=1).chunks
    assert best == CHUNKS[2]


def test_k_larger_than_the_collection_is_fine(tmp_path):
    assert len(make_store(tmp_path, hybrid=True).search("editor", k=10).chunks) == 3


def test_empty_store_returns_nothing(tmp_path):
    store = VectorStore(tmp_path, "empty", "unused", embedding_function=ConstantEmbedding())
    found = store.search("anything", k=3)
    assert found.chunks == [] and found.top_similarity == 0.0


def test_replace_refreshes_the_keyword_index(tmp_path):
    store = make_store(tmp_path, hybrid=True)
    store.replace([Chunk("Completely different simulator text.", "c.pdf", 9)])
    (best,) = store.search("simulator", k=1).chunks
    assert best.source == "c.pdf"
    assert store.count() == 1


def test_keyword_index_is_rebuilt_from_disk_on_restart(tmp_path):
    make_store(tmp_path, hybrid=True)
    reopened = VectorStore(
        tmp_path, "test", "unused", hybrid=True, embedding_function=ConstantEmbedding()
    )
    (best,) = reopened.search("kicad_mod", k=1).chunks
    assert best.page == 2


@pytest.mark.parametrize("hybrid", [True, False])
def test_search_k_zero_returns_nothing(tmp_path, hybrid):
    assert make_store(tmp_path, hybrid).search("editor", k=0).chunks == []


def test_top_similarity_is_the_cosine_similarity_of_the_closest_chunk(tmp_path):
    # ConstantEmbedding gives every text and query the same vector: cosine similarity is 1.
    assert make_store(tmp_path, hybrid=True).search(
        "anything", k=1
    ).top_similarity == pytest.approx(1)
