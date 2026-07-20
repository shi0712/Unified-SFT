import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "verl", "verl", "trainer"))

from unified_objectives import (  # noqa: E402
    REFERENCE_METHODS,
    SUPPORTED_METHODS,
    dft_weights,
    harmo_saft_weights,
    reference_forward_kl,
    scope_e_weights,
    sft_weights,
)


def _toy_logits():
    probabilities = torch.tensor(
        [
            [0.10, 0.60, 0.30],
            [0.70, 0.20, 0.10],
        ],
        dtype=torch.float32,
    )
    return probabilities.log(), torch.tensor([1, 0])


def test_registry_is_the_requested_six_method_cohort():
    assert SUPPORTED_METHODS == {
        "sft",
        "dft",
        "harmo_saft",
        "asft",
        "prift_mass",
        "ours",
    }
    assert REFERENCE_METHODS == {"asft", "prift_mass", "ours"}


def test_sft_dft_and_harmonic_weights_match_closed_forms():
    logits, labels = _toy_logits()
    probability = torch.tensor([0.60, 0.70])
    assert torch.equal(sft_weights(labels), torch.ones(2))
    assert torch.allclose(dft_weights(logits, labels), probability)
    expected_harmonic = 2.0 * probability / (1.0 + probability)
    assert torch.allclose(
        harmo_saft_weights(logits, labels, gamma=0.5),
        expected_harmonic,
    )


def test_harmonic_endpoints_are_sft_and_dft():
    logits, labels = _toy_logits()
    assert torch.allclose(
        harmo_saft_weights(logits, labels, gamma=0.0),
        torch.ones(2),
    )
    assert torch.allclose(
        harmo_saft_weights(logits, labels, gamma=1.0),
        dft_weights(logits, labels),
    )


def test_asft_forward_kl_has_only_student_gradient():
    student = torch.tensor(
        [[[2.0, 0.0, -1.0], [0.0, 1.0, -0.5]]], requires_grad=True
    )
    reference = torch.tensor(
        [[[0.0, 2.0, -1.0], [0.2, 0.1, 1.4]]], requires_grad=True
    )
    kl = reference_forward_kl(student, reference)
    assert kl.shape == (1, 2)
    assert bool((kl > 0).all())
    kl.sum().backward()
    assert student.grad is not None
    assert reference.grad is None
    assert torch.allclose(
        reference_forward_kl(student.detach(), student.detach()),
        torch.zeros((1, 2)),
        atol=1e-6,
    )


def test_scope_e_exactly_conserves_harmonic_target_logit_budget():
    probability = torch.tensor([[0.05, 0.20, 0.55, 0.90]])
    log_probability = probability.log()
    support = torch.tensor([[0.95, 0.80, 0.30, 0.10]])
    mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    weight, stats = scope_e_weights(log_probability, support, mask)

    ce_error = (1.0 - probability) * mask
    harmonic = 2.0 * probability / (1.0 + probability)
    actual = (ce_error * weight).sum()
    target = (ce_error * harmonic * mask).sum()
    assert torch.allclose(actual, target, rtol=1e-5, atol=1e-6)
    assert weight[0, 3] == 0.0
    assert stats["objective/budget_relative_error"] < 1e-5


def test_all_weighting_coefficients_are_detached():
    logits, labels = _toy_logits()
    logits.requires_grad_(True)
    assert not dft_weights(logits, labels).requires_grad
    assert not harmo_saft_weights(logits, labels).requires_grad
