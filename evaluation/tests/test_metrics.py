import pytest
from evaluation.metrics import first_relevant_rank, hit_at_k, reciprocal_rank, score

RELEVANT = {("a.pdf", 3), ("b.pdf", 7)}


def test_rank_is_one_based_and_first_match_wins():
    retrieved = [("a.pdf", 1), ("b.pdf", 7), ("a.pdf", 3)]
    assert first_relevant_rank(retrieved, RELEVANT) == 2


def test_same_page_in_another_document_is_not_relevant():
    assert first_relevant_rank([("b.pdf", 3)], RELEVANT) is None


def test_no_results_means_no_rank():
    assert first_relevant_rank([], RELEVANT) is None


def test_hit_at_k_boundaries():
    assert hit_at_k(3, 3)
    assert not hit_at_k(4, 3)
    assert not hit_at_k(None, 10)


def test_reciprocal_rank():
    assert reciprocal_rank(1, 10) == 1
    assert reciprocal_rank(4, 10) == 0.25
    assert reciprocal_rank(11, 10) == 0
    assert reciprocal_rank(None, 10) == 0


def test_score_aggregates_ranks():
    result = score([1, 2, None, 5], ks=[1, 3, 5])
    assert result.hit_rates == {1: 0.25, 3: 0.5, 5: 0.75}
    assert result.mrr == pytest.approx((1 + 0.5 + 0 + 0.2) / 4)
    assert result.questions == 4


def test_mrr_ignores_hits_beyond_the_largest_k():
    assert score([7], ks=[1, 5]).mrr == 0


@pytest.mark.parametrize("ranks, ks", [([], [1]), ([1], [])])
def test_score_rejects_empty_input(ranks, ks):
    with pytest.raises(ValueError):
        score(ranks, ks)
