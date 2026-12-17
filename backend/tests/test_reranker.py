from app.reranker import Reranker


class WordOverlapScorer:
    """Fake model: score = number of query words found in the text."""

    def predict(self, pairs):
        return [len(set(q.split()) & set(t.split())) for q, t in pairs]


def make():
    return Reranker("unused", scorer=WordOverlapScorer())


def test_orders_by_score_descending():
    texts = ["nothing here", "board editor", "board editor tracks"]
    assert make().rank("board editor tracks", texts) == [2, 1, 0]


def test_ties_keep_the_original_order():
    assert make().rank("zzz", ["a", "b", "c"]) == [0, 1, 2]


def test_empty_candidates():
    assert make().rank("anything", []) == []


def test_every_candidate_is_ranked_exactly_once():
    texts = ["a b", "b c", "c d", "a d"]
    assert sorted(make().rank("a b c", texts)) == [0, 1, 2, 3]
