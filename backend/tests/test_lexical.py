import pytest

from app.lexical import BM25Index, reciprocal_rank_fusion, tokenize

DOCS = [
    "The schematic editor draws circuits.",
    "Footprint files use the .kicad_mod extension.",
    "The board editor places footprints and tracks.",
    "The the the the the the",
]


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("Use .kicad_mod, v10!") == ["use", "kicad", "mod", "v10"]


def test_bm25_ranks_the_document_with_the_rare_word_first():
    assert BM25Index(DOCS).search("kicad_mod extension", k=3)[0] == 1


def test_documents_without_query_words_are_not_returned():
    assert BM25Index(DOCS).search("simulation", k=3) == []


def test_rare_word_outweighs_a_common_one():
    # "the" appears in every document, "tracks" in one: only the second should matter.
    assert BM25Index(DOCS).search("the tracks", k=1) == [2]


def test_repeating_a_word_has_diminishing_returns():
    index = BM25Index(["word " * 3, "word " * 30, "other text here"], k1=1.5, b=0.0)
    low, high, none = index.scores("word")
    assert 0 < low < high < 10 * low and none == 0


def test_longer_documents_are_penalised_when_b_is_positive():
    docs = ["tracks", "tracks " + "filler " * 20]
    short, long = BM25Index(docs, b=0.75).scores("tracks")
    assert short > long
    short, long = BM25Index(docs, b=0.0).scores("tracks")
    assert short == long


def test_empty_index_and_empty_query():
    assert BM25Index([]).search("anything", k=3) == []
    assert BM25Index(DOCS).search("", k=3) == []


def test_search_respects_k():
    assert len(BM25Index(DOCS).search("editor", k=1)) == 1


def test_fusion_rewards_items_ranked_well_by_both():
    assert reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])[:2] == [1, 3]


def test_fusion_keeps_items_present_in_only_one_ranking():
    assert set(reciprocal_rank_fusion([[1, 2], [3]])) == {1, 2, 3}


def test_fusion_of_a_single_ranking_is_the_same_ranking():
    assert reciprocal_rank_fusion([[5, 2, 9]]) == [5, 2, 9]


def test_fusion_score_matches_the_formula():
    # item 7: rank 1 in A and rank 2 in B -> 1/61 + 1/62; item 8: rank 1 in B only -> 1/61
    assert reciprocal_rank_fusion([[7], [8, 7]]) == [7, 8]


@pytest.mark.parametrize("rankings", [[], [[]]])
def test_fusion_of_nothing_is_empty(rankings):
    assert reciprocal_rank_fusion(rankings) == []
