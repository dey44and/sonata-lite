"""Offline entropy/KL decomposition and bounded raw-feature statistics."""

import json
import math

import pytest
import torch

from scripts.ssl_diagnostics import (
    summarize_distributions,
    summarize_features,
    summarize_raw_scores,
)


def test_uniform_matching_distributions_have_entropy_not_kl():
    prototypes = 7
    scores = torch.zeros(4, prototypes, dtype=torch.float64)
    targets = torch.full_like(scores, 1 / prototypes)
    result = summarize_distributions(scores, targets, .1, torch.tensor([0, 0, 2, 2]), 4)
    assert result["cross_entropy"] == pytest.approx(math.log(prototypes))
    assert result["teacher_entropy"] == pytest.approx(math.log(prototypes))
    assert result["student_entropy"] == pytest.approx(math.log(prototypes))
    assert result["kl_teacher_student"] == pytest.approx(0, abs=1e-14)
    assert result["ce_minus_h_minus_kl"] == pytest.approx(0, abs=1e-14)
    assert result["rows"] == 4 and result["valid_views"] == 2


def test_matching_confident_distributions_allow_exact_zero_target_entries():
    scores = torch.tensor([[1000., -1000.], [-1000., 1000.]])
    targets = torch.tensor([[1., 0.], [0., 1.]])
    result = summarize_distributions(scores, targets, 1, torch.tensor([0, 0]), 1)
    for key in ("cross_entropy", "teacher_entropy", "kl_teacher_student", "student_entropy"):
        assert result[key] == pytest.approx(0, abs=1e-14)
    json.dumps(result, allow_nan=False)


def test_nonconstant_matching_predictions_have_zero_kl_and_nonzero_entropy():
    targets = torch.tensor([[.8, .15, .05], [.1, .3, .6]], dtype=torch.float64)
    scores = targets.log() * .2
    result = summarize_distributions(scores, targets, .2, torch.tensor([0, 1]), 2)
    expected_entropy = float(-(targets * targets.log()).sum(dim=-1).mean())
    assert result["cross_entropy"] == pytest.approx(expected_entropy)
    assert result["teacher_entropy"] == pytest.approx(expected_entropy)
    assert result["kl_teacher_student"] == pytest.approx(0, abs=1e-14)
    raw = summarize_raw_scores(scores, .2)
    assert raw["argmax_unique_count"] == 2
    assert raw["argmax_top1_share"] == .5


def test_unequal_view_counts_use_equal_valid_view_weights():
    scores = torch.tensor([[0., 0.], [0., 0.], [0., 0.], [2., -2.]], dtype=torch.float64)
    targets = torch.tensor([[.5, .5], [.5, .5], [.5, .5], [1., 0.]], dtype=torch.float64)
    result = summarize_distributions(scores, targets, 1, torch.tensor([0, 0, 0, 2]), 4)
    final_ce = float(torch.nn.functional.softplus(torch.tensor(-4., dtype=torch.float64)))
    expected = (math.log(2) + final_ce) / 2
    assert result["cross_entropy"] == pytest.approx(expected)
    assert result["cross_entropy"] != pytest.approx((3 * math.log(2) + final_ce) / 4)
    assert result["teacher_entropy"] == pytest.approx(math.log(2) / 2)
    assert result["kl_teacher_student"] == pytest.approx(final_ce / 2)
    assert result["ce_minus_h_minus_kl"] == pytest.approx(0, abs=1e-14)


def test_raw_uniform_probabilities_keep_entropy_despite_argmax_ties():
    result = summarize_raw_scores(torch.zeros(8, 4), .1)
    assert result["row_entropy_mean"] == pytest.approx(math.log(4))
    assert result["mean_distribution_entropy"] == pytest.approx(math.log(4))
    assert result["argmax_unique_fraction"] == .25
    assert result["argmax_top1_share"] == 1
    assert result["max_probability_mean"] == .25


@pytest.mark.parametrize("prototypes", [3, 4])
def test_confident_balanced_raw_predictions_keep_marginal_entropy(prototypes):
    result = summarize_raw_scores(torch.eye(prototypes) * 1000, 1)
    assert result["row_entropy_mean"] == 0
    assert result["mean_distribution_entropy"] == pytest.approx(math.log(prototypes))
    assert result["argmax_unique_count"] == prototypes
    assert result["argmax_unique_fraction"] == 1
    assert result["argmax_top1_share"] == 1 / prototypes
    assert result["max_probability_mean"] == 1


@pytest.mark.parametrize("zero", [False, True])
def test_constant_features_report_zero_variance_and_rank_without_nan(zero):
    features = torch.zeros(19, 6) if zero else torch.full((19, 6), math.pi, dtype=torch.float64)
    result = summarize_features(features)
    assert result["centered_std_mean"] == 0
    assert result["covariance_rank"] == result["effective_rank"] == 0
    assert result["top1_explained_variance"] == result["top10_explained_variance"] == 0
    assert result["covariance_eigenvalues"] == [0.] * 6
    assert result["zero_norm_fraction"] == int(zero)
    assert result["mean_pairwise_cosine"] == pytest.approx(0 if zero else 1)
    json.dumps(result, allow_nan=False)


def test_orthogonal_features_have_positive_variance_and_covariance_rank():
    result = summarize_features(torch.eye(4))
    assert result["norm_mean"] == 1
    assert result["centered_std_mean"] == pytest.approx(math.sqrt(3) / 4)
    assert result["mean_pairwise_cosine"] == 0
    assert result["effective_rank"] == pytest.approx(3)
    assert result["covariance_rank"] == 3
    assert result["top1_explained_variance"] == pytest.approx(1 / 3)
    assert result["top10_explained_variance"] == pytest.approx(1)
    assert sum(result["covariance_eigenvalues"]) == pytest.approx(1)


def test_zero_vectors_are_safe_in_mixed_features():
    result = summarize_features(torch.tensor([[0., 0.], [1., 0.], [0., 1.]]))
    assert result["zero_norm_fraction"] == pytest.approx(1 / 3)
    assert result["mean_pairwise_cosine"] == 0
    assert result["effective_rank"] > 1
    json.dumps(result, allow_nan=False)


def test_feature_subset_is_deterministic_bounded_and_does_not_consume_rng():
    features = torch.arange(45., dtype=torch.float32).reshape(15, 3)
    before = features.clone()
    state = torch.get_rng_state()
    result = summarize_features(features, max_rows=4)
    expected = summarize_features(features[[0, 4, 9, 14]])
    assert result["rows"] == 15 and result["sampled_rows"] == 4
    for key in expected.keys() - {"rows"}:
        assert result[key] == expected[key]
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(features, before)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_cpu_helpers_accept_training_dtypes_and_return_json_native_values(dtype):
    scores = torch.zeros(2, 3, dtype=dtype)
    targets = torch.full((2, 3), 1 / 3, dtype=torch.float32)
    results = [summarize_distributions(scores, targets, .1, torch.tensor([0, 1]), 2),
               summarize_raw_scores(scores, .1), summarize_features(torch.eye(3, dtype=dtype))]
    for result in results:
        json.dumps(result, allow_nan=False)
        assert all(not isinstance(value, torch.Tensor) for value in result.values())


def test_empty_rows_are_explicit_and_finite():
    scores = torch.empty(0, 3)
    result = summarize_distributions(scores, scores, .1, torch.empty(0, dtype=torch.long), 2)
    assert result["rows"] == result["valid_views"] == 0
    assert result["cross_entropy"] == 0
    raw = summarize_raw_scores(scores, .1)
    assert raw["rows"] == raw["argmax_unique_count"] == 0
    features = summarize_features(torch.empty(0, 3))
    assert features["rows"] == features["sampled_rows"] == features["effective_rank"] == 0
    json.dumps([result, raw, features], allow_nan=False)


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf"), True])
def test_invalid_temperature_is_rejected(temperature):
    with pytest.raises(ValueError, match="temperature"):
        summarize_raw_scores(torch.zeros(2, 3), temperature)


def test_invalid_distribution_shape_targets_and_view_ids_are_rejected():
    scores = torch.zeros(2, 3)
    targets = torch.ones(2, 3) / 3
    with pytest.raises(ValueError, match="identical shapes"):
        summarize_distributions(scores, targets[:, :2], .1, torch.tensor([0, 1]), 2)
    with pytest.raises(ValueError, match="probability distributions"):
        summarize_distributions(scores, torch.zeros_like(targets), .1, torch.tensor([0, 1]), 2)
    with pytest.raises(ValueError, match="view_index"):
        summarize_distributions(scores, targets, .1, torch.tensor([0, 2]), 2)
    with pytest.raises(ValueError, match="integer view ID"):
        summarize_distributions(scores, targets, .1, torch.tensor([0., 1.]), 2)


@pytest.mark.parametrize("max_rows", [0, -1, True, 1.5])
def test_invalid_subset_limit_is_rejected(max_rows):
    with pytest.raises(ValueError, match="max_rows"):
        summarize_features(torch.eye(3), max_rows=max_rows)


def test_nonfinite_scores_and_features_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        summarize_raw_scores(torch.tensor([[float("nan"), 0]]), 1)
    with pytest.raises(ValueError, match="finite"):
        summarize_features(torch.tensor([[float("inf"), 0.]]))
