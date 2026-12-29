import numpy as np

from palmprint.evaluate import cmc, cosine_scores, summarize, verification


def test_cmc_perfect_and_rank2():
    scores = np.array([[0.9, 0.1, 0.0], [0.5, 0.4, 0.1]])
    c = cmc(scores, np.array([0, 1]), max_rank=3)
    assert c.tolist() == [0.5, 1.0, 1.0]


def test_eer_zero_when_separable_and_half_when_random():
    rng = np.random.default_rng(0)
    perfect = np.eye(50) + rng.random((50, 50)) * 0.1
    assert verification(perfect, np.arange(50))["eer"] == 0
    rand = rng.random((400, 40))
    assert 0.35 < verification(rand, rng.integers(0, 40, 400))["eer"] < 0.65


def test_cosine_templates():
    g = np.array([[1, 0], [1, 0.1], [0, 1], [0.1, 1]], float)
    s = cosine_scores(g, np.array([0, 0, 1, 1]), np.array([[1, 0.05], [0.05, 1]]), np.array([0, 1]))
    assert s.argmax(1).tolist() == [0, 1]


def test_summarize_keys():
    r = summarize(np.eye(10), np.arange(10))
    assert r["rank1"] == 1.0 and r["eer"] == 0 and len(r["cmc"]) == 10


def test_svm_scores_chunked_equals_full():
    from palmprint.evaluate import svm_pipeline, svm_scores

    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(60, 8)), np.repeat(np.arange(6), 10)
    clf = svm_pipeline("linear").fit(X, y)
    assert np.allclose(svm_scores(clf, X, chunk=7), clf.decision_function(X))
