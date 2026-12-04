"""Memory-efficient Sinkhorn keeps the original dense formula and teacher data."""

import pytest

torch = pytest.importorskip("torch")

from trainer.losses import matched_distillation_loss, sinkhorn_knopp


@torch.no_grad()
def dense_reference(scores, temperature, iterations=3):
    """Original stabilized formula with separately allocated intermediates."""
    values = scores.detach().float() / temperature
    n, k = values.shape
    if not n:
        return values
    tiny = torch.finfo(torch.float32).tiny
    assignment = (values - values.max()).exp().clamp_min_(tiny).t()
    assignment /= assignment.sum()
    for _ in range(iterations):
        assignment = assignment / assignment.sum(dim=1, keepdim=True).clamp_min(tiny) / k
        assignment = assignment / assignment.sum(dim=0, keepdim=True).clamp_min(tiny) / n
    return (assignment * n).t().contiguous()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("temperature,scale,iterations", [(.04, 1., 3), (.7, .1, 20), (.1, 100., 3)])
def test_in_place_working_buffer_matches_dense_formula_without_modifying_logits(dtype, temperature, scale, iterations):
    generator = torch.Generator().manual_seed(71)
    scores = (torch.randn(29, 17, generator=generator) * scale).to(dtype).requires_grad_()
    original = scores.detach().clone()
    expected = dense_reference(scores, temperature, iterations)
    actual = sinkhorn_knopp(scores, temperature, num_iter=iterations)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(scores, original, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    assert not actual.requires_grad
    assert actual.is_contiguous()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.sum(dim=1), torch.ones(len(scores)), rtol=1e-6, atol=1e-6)
    # The result must not alias source logits, including the FP32 input case.
    actual.zero_()
    torch.testing.assert_close(scores, original, rtol=0, atol=0)


def test_noncontiguous_teacher_view_remains_unchanged():
    source = torch.randn(13, 22)
    scores = source[:, ::2]
    assert not scores.is_contiguous()
    original = source.clone()
    actual = sinkhorn_knopp(scores, .07)
    torch.testing.assert_close(actual, dense_reference(scores, .07), rtol=0, atol=0)
    torch.testing.assert_close(source, original, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_empty_input_remains_a_separate_fp32_result(dtype):
    source = torch.empty(0, 7, dtype=dtype, requires_grad=True)
    actual = sinkhorn_knopp(source, .04)
    assert actual.shape == (0, 7)
    assert actual.dtype == torch.float32
    assert not actual.requires_grad


def test_matched_loss_and_student_gradients_match_original_target_formula(monkeypatch):
    import trainer.losses as losses

    generator = torch.Generator().manual_seed(42)
    original_student = torch.randn(7, 11, generator=generator)
    teacher = torch.randn(4, 11, generator=generator, requires_grad=True)
    original_teacher = teacher.detach().clone()
    # Distinct scene/view offsets and repeated teacher matches are intentional.
    teacher_point = {"origin_coord": torch.tensor([[0., 0., 0.], [.2, 0., 0.],
                                                   [10., 0., 0.], [10.2, 0., 0.]]),
                     "offset": torch.tensor([2, 4])}
    student_point = {"origin_coord": torch.tensor([[0., 0., 0.], [.01, 0., 0.], [.2, 0., 0.],
                                                   [10., 0., 0.], [10.01, 0., 0.],
                                                   [10.2, 0., 0.], [100., 0., 0.]]),
                     "offset": torch.tensor([3, 7])}
    actual_student = original_student.clone().requires_grad_()
    actual = matched_distillation_loss(actual_student, teacher, student_point, teacher_point,
                                       [0, 1], teacher_temp=.07)
    actual.loss.backward()
    expected_student = original_student.clone().requires_grad_()
    monkeypatch.setattr(losses, "sinkhorn_knopp", lambda scores, temperature, num_iter=3:
                        dense_reference(scores, temperature, num_iter))
    expected = matched_distillation_loss(expected_student, teacher, student_point, teacher_point,
                                         [0, 1], teacher_temp=.07)
    expected.loss.backward()
    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
    torch.testing.assert_close(actual_student.grad, expected_student.grad, rtol=0, atol=0)
    torch.testing.assert_close(teacher, original_teacher, rtol=0, atol=0)
    assert teacher.grad is None
    assert actual.matched == expected.matched == 6
    assert actual.matched_views == expected.matched_views == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Peak memory comparison requires an allocated CUDA device")
def test_cuda_sinkhorn_uses_less_peak_working_memory_than_dense_formula():
    scores = torch.randn(2048, 1024, device="cuda", dtype=torch.float16)
    original = scores.clone()

    def peak(function):
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = function(scores, .07)
        torch.cuda.synchronize()
        used = torch.cuda.max_memory_allocated() - baseline
        return used, result

    old_peak, expected = peak(dense_reference)
    new_peak, actual = peak(sinkhorn_knopp)
    # CUDA reductions/layout handling can allocate their own workspace, so a
    # fixed fraction of total peak memory is not a portable contract. Require
    # nearly one complete FP32 matrix of savings, allowing small vector/workspace
    # differences. This is about 2.38 GiB at the failing production matrix size.
    matrix_bytes = scores.numel() * torch.empty((), dtype=torch.float32).element_size()
    assert old_peak - new_peak >= .9 * matrix_bytes
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(scores, original, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    assert actual.is_contiguous() and not actual.requires_grad
    actual.zero_()
    torch.testing.assert_close(scores, original, rtol=0, atol=0)
