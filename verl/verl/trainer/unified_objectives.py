# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure objectives shared by every method in the unified SFT trainer.

Every weighting coefficient is explicitly stop-gradient.  The functions in
this file do not load models or know about FSDP, so their mathematical
definitions can be tested independently from the training system.

Notation:
    p: online model probability of the gold token
    q: frozen Base-model distribution at the same gold prefix
    s: PriFT cumulative support score under q
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    from .prift_weights import (
        prift_mass_weights,
        reference_mass,
        reference_target_probs,
    )
except ImportError:  # Allows direct CPU-only testing without importing verl/ray.
    from prift_weights import (  # type: ignore
        prift_mass_weights,
        reference_mass,
        reference_target_probs,
    )


SUPPORTED_METHODS = {
    "sft",
    "dft",
    "harmo_saft",
    "asft",
    "prift_mass",
    "ours",
}

REFERENCE_METHODS = {"asft", "prift_mass", "ours"}


def target_log_probabilities(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return fp32 log p(y) for flattened ``[N,V]`` logits."""

    return (
        torch.log_softmax(logits.float(), dim=-1)
        .gather(1, labels.unsqueeze(-1))
        .squeeze(-1)
    )


def sft_weights(labels: torch.Tensor) -> torch.Tensor:
    """Vanilla SFT: every supervised token has coefficient one."""

    return torch.ones_like(labels, dtype=torch.float32)


def dft_weights(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """DFT: ``w = sg(p)``."""

    return target_log_probabilities(logits, labels).exp().detach()


def harmo_saft_weights(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    gamma: float = 0.5,
) -> torch.Tensor:
    """Harmonic-SAFT: ``w = p / (gamma + (1-gamma)p)``.

    ``gamma=1`` is DFT and the registered SAFT setting ``gamma=0.5`` gives
    ``2p/(1+p)``.  ``gamma=0`` is the SFT endpoint.
    """

    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"harmo_gamma must lie in [0,1], got {gamma}")
    probability = target_log_probabilities(logits, labels).exp()
    denominator = gamma + (1.0 - gamma) * probability
    return (probability / denominator.clamp_min(1e-30)).detach()


def reference_forward_kl(
    student_logits: torch.Tensor,
    reference_logits: torch.Tensor,
) -> torch.Tensor:
    """Per-token ``KL(q_base || p_student)`` used by ASFT.

    Gradients flow only through ``student_logits``.  The caller obtains the
    reference logits under ``torch.no_grad`` from the frozen Base checkpoint.
    """

    if student_logits.shape != reference_logits.shape:
        raise ValueError(
            "student and reference logits must have identical shapes, got "
            f"{tuple(student_logits.shape)} and {tuple(reference_logits.shape)}"
        )
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    with torch.no_grad():
        reference_probs = F.softmax(reference_logits.float(), dim=-1)
    return F.kl_div(student_log_probs, reference_probs, reduction="none").sum(dim=-1)


def _allocate_ranked_promotion(
    score: torch.Tensor,
    capacity: torch.Tensor,
    requested_mass: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact fractional-knapsack solution used by the registered SCOPE-E run."""

    valid = valid_mask.bool() & (capacity > 0.0)
    promotion = torch.zeros_like(score, dtype=torch.float32)
    if not bool(valid.any()):
        return promotion

    valid_score = score[valid].float()
    valid_capacity = capacity[valid].float()
    requested = requested_mass.float().reshape(()).clamp(
        min=0.0, max=valid_capacity.sum()
    )
    if bool(requested <= eps):
        return promotion
    if bool(requested >= valid_capacity.sum() - eps):
        promotion[valid] = 1.0
        return promotion

    order = torch.argsort(valid_score, descending=True, stable=True)
    cumulative = valid_capacity[order].cumsum(dim=0)
    boundary = int(torch.searchsorted(cumulative, requested).item())
    threshold = valid_score[order[boundary]]
    above = valid & (score > threshold)
    tied = valid & (score == threshold)
    mass_above = capacity[above].sum()
    mass_tied = capacity[tied].sum().clamp_min(eps)
    tie_fraction = ((requested - mass_above) / mass_tied).clamp(0.0, 1.0)
    promotion[above] = 1.0
    promotion[tied] = tie_fraction
    return promotion


@torch.no_grad()
def scope_e_weights(
    log_target_probability: torch.Tensor,
    reference_support_score: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    gradient_measure_scale: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Registered current ``ours`` objective (SCOPE-E).

    SCOPE-E starts at the DFT coefficient and spends exactly the additional
    target-logit gradient budget of Harmonic-SAFT.  The budget is allocated to
    tokens with largest frozen-support-conditioned DFT erasure

        r_t = s_t (1 - p_t).

    The returned coefficient is ``p_t + (1-p_t) z_t``.  No rollout, teacher,
    reward, or extra trainable parameter is introduced.
    """

    if log_target_probability.shape != reference_support_score.shape:
        raise ValueError("online log-probability and reference support must align")
    if log_target_probability.shape != loss_mask.shape:
        raise ValueError("online log-probability and loss mask must align")

    mask = loss_mask.bool()
    probability = log_target_probability.float().clamp(max=0.0).exp().clamp(eps, 1.0)
    support = reference_support_score.float().clamp(0.0, 1.0)
    ce_error = (1.0 - probability) * mask.to(torch.float32)

    if gradient_measure_scale is None:
        scale = torch.ones_like(probability)
    else:
        try:
            scale = torch.broadcast_to(
                gradient_measure_scale.float(), probability.shape
            )
        except RuntimeError as error:
            raise ValueError("gradient_measure_scale is not broadcastable") from error
        if not bool(torch.isfinite(scale).all()) or bool((scale < 0.0).any()):
            raise ValueError("gradient_measure_scale must be finite and non-negative")

    budget_measure = ce_error * scale
    harmonic_weight = 2.0 * probability / (1.0 + probability)
    promotion_capacity = budget_measure * (1.0 - probability)
    target_promotion = (budget_measure * (harmonic_weight - probability)).sum()
    risk = support * ce_error
    promotion = _allocate_ranked_promotion(
        risk,
        promotion_capacity,
        target_promotion,
        mask,
        eps=eps,
    )
    weight = probability + (1.0 - probability) * promotion
    weight = torch.where(mask, weight.clamp(eps, 1.0), torch.zeros_like(weight)).detach()

    valid_weight = weight[mask]
    valid_probability = probability[mask]
    valid_support = support[mask]
    valid_promotion = promotion[mask]
    actual_promotion = (promotion_capacity * promotion).sum()
    relative_budget_error = (
        (actual_promotion - target_promotion).abs()
        / target_promotion.clamp_min(eps)
    )
    stats = {
        "objective/weight_mean": float(valid_weight.mean().item()),
        "objective/p_target_mean": float(valid_probability.mean().item()),
        "objective/prior_support_mean": float(valid_support.mean().item()),
        "objective/prior_support_above_half": float((valid_support >= 0.5).float().mean().item()),
        "objective/promotion_mean": float(valid_promotion.mean().item()),
        "objective/promotion_full_fraction": float((valid_promotion >= 1.0 - 1e-6).float().mean().item()),
        "objective/budget_relative_error": float(relative_budget_error.item()),
    }
    return weight, stats


__all__ = [
    "REFERENCE_METHODS",
    "SUPPORTED_METHODS",
    "dft_weights",
    "harmo_saft_weights",
    "prift_mass_weights",
    "reference_forward_kl",
    "reference_mass",
    "reference_target_probs",
    "scope_e_weights",
    "sft_weights",
    "target_log_probabilities",
]
