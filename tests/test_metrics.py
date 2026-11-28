import pytest

from neural_lab.metrics import (
    cosine_similarity,
    evaluate_binary_classification,
    min_max_scale,
    z_score_normalize,
)


def test_min_max_scale():
    assert min_max_scale([10.0, 20.0, 30.0]) == [0.0, 0.5, 1.0]
    assert min_max_scale([5.0, 5.0]) == [0.0, 0.0]


def test_z_score_normalize():
    res = z_score_normalize([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    assert abs(sum(res)) < 1e-9


def test_evaluate_binary_classification():
    report = evaluate_binary_classification([1, 0, 1, 1, 0], [1, 0, 0, 1, 1])
    assert report.tp == 2
    assert report.fp == 1
    assert report.tn == 1
    assert report.fn == 1
    assert report.accuracy == 0.6


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
