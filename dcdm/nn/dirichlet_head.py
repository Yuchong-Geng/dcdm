"""Stateless Dirichlet concept-head helpers extracted from dcdm.

This module owns no learnable parameters. The buffers and embedding stay on
the model (so existing checkpoints load unchanged); the helpers here take
those tensors as explicit arguments.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass(frozen=True)
class DirichletHeadConfig:
    num_groups: int
    concepts_per_group: int
    tau: float
    activation: str           # "softplus" | "softmax" | "exp"
    kappa: float
    prior_eps: float
    exp_logit_min: float
    exp_logit_max: float
    prior_concentration: float


def reshape_concept_groups(
    concept_logits: torch.Tensor,
    *,
    num_groups: int,
    concepts_per_group: int,
) -> torch.Tensor:
    if concept_logits.dim() == 3:
        return concept_logits
    if (
        concept_logits.dim() == 2
        and concept_logits.size(0) == num_groups
        and concept_logits.size(1) == concepts_per_group
    ):
        return concept_logits.unsqueeze(0)
    if concept_logits.dim() == 1:
        concept_logits = concept_logits.unsqueeze(0)
    return concept_logits.view(
        concept_logits.size(0), num_groups, concepts_per_group
    )


def flatten_concept_groups(y: torch.Tensor) -> torch.Tensor:
    if y.dim() == 3:
        return y.reshape(y.size(0), -1)
    return y


def ensure_grouped_probs(
    y: torch.Tensor,
    *,
    num_groups: int,
    concepts_per_group: int,
) -> torch.Tensor:
    if y.dim() == 3:
        return y
    return reshape_concept_groups(
        y, num_groups=num_groups, concepts_per_group=concepts_per_group
    )


def posterior_alpha(
    group_logits: torch.Tensor, cfg: DirichletHeadConfig
) -> torch.Tensor:
    if not torch.isfinite(group_logits).all():
        raise ValueError(
            "posterior_alpha received non-finite group_logits; "
            f"shape={tuple(group_logits.shape)}, "
            f"nan={torch.isnan(group_logits).any().item()}, "
            f"inf={torch.isinf(group_logits).any().item()}."
        )
    if cfg.activation == "softplus":
        alpha = F.softplus(group_logits) + 1e-4
        alpha = alpha / cfg.tau
    elif cfg.activation == "softmax":
        weights = F.softmax(group_logits / cfg.tau, dim=-1)
        alpha = cfg.prior_eps + cfg.kappa * weights
    elif cfg.activation == "exp":
        safe_logits = torch.nan_to_num(
            group_logits,
            nan=cfg.exp_logit_min,
            posinf=cfg.exp_logit_max,
            neginf=cfg.exp_logit_min,
        )
        clamped_logits = safe_logits.clamp(
            min=cfg.exp_logit_min, max=cfg.exp_logit_max
        )
        alpha = torch.exp(clamped_logits) + cfg.prior_eps
        alpha = alpha / cfg.tau
    else:
        raise ValueError(f"unknown dirichlet activation {cfg.activation!r}")
    return alpha


def sample_grouped_dirichlet(
    group_logits: torch.Tensor, cfg: DirichletHeadConfig
) -> torch.Tensor:
    B, G, S = group_logits.shape
    alpha = posterior_alpha(group_logits, cfg)
    alpha_flat = alpha.reshape(B * G, S)
    dirichlet = torch.distributions.Dirichlet(alpha_flat)
    y_flat = dirichlet.rsample()
    return y_flat.view(B, G, S)


def sample_grouped_dirichlet_prior(
    prior_alpha_buffer: torch.Tensor,
    batch_size: int,
    *,
    num_groups: int,
    concepts_per_group: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    alpha = prior_alpha_buffer
    if device is not None or dtype is not None:
        alpha = alpha.to(
            device=device or alpha.device,
            dtype=dtype or alpha.dtype,
        )
    alpha_flat = alpha.unsqueeze(0).expand(batch_size, -1, -1)
    alpha_flat = alpha_flat.reshape(batch_size * num_groups, concepts_per_group)
    dirichlet = torch.distributions.Dirichlet(alpha_flat)
    y_flat = dirichlet.rsample()
    return y_flat.view(batch_size, num_groups, concepts_per_group)


def grouped_posterior_mean(
    group_logits: torch.Tensor, cfg: DirichletHeadConfig
) -> torch.Tensor:
    alpha = posterior_alpha(group_logits, cfg)
    return alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def build_concept_cond_from_probs(
    group_probs: torch.Tensor,
    concept_embedding: nn.Embedding,
    *,
    num_groups: int,
    concepts_per_group: int,
    embed_dim: int,
) -> torch.Tensor:
    concept_emb = concept_embedding.weight.view(
        num_groups, concepts_per_group, embed_dim
    )
    concept_group_emb = torch.einsum("bgk,gkd->bgd", group_probs, concept_emb)
    return concept_group_emb.reshape(concept_group_emb.shape[0], -1)


def zero_concept_cond(
    batch_size: int,
    *,
    num_groups: int,
    embed_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.zeros(
        (batch_size, num_groups * embed_dim),
        device=device,
        dtype=dtype,
    )


class GroupProbBank:
    """Train-time cache of per-sample group probabilities, used to retrieve
    high-scoring exemplars for concept-conditioned sampling.

    Plain Python object — does not appear in state_dict.
    """

    def __init__(
        self, max_size: int, *, num_groups: int, concepts_per_group: int
    ) -> None:
        self._max_size = max_size
        self._num_groups = num_groups
        self._concepts_per_group = concepts_per_group
        self._cache: deque[torch.Tensor] = deque(maxlen=max_size)

    @torch.no_grad()
    def update(self, group_probs: torch.Tensor) -> None:
        grouped = ensure_grouped_probs(
            group_probs,
            num_groups=self._num_groups,
            concepts_per_group=self._concepts_per_group,
        ).detach().to(device="cpu", dtype=torch.float32)
        for i in range(grouped.size(0)):
            self._cache.append(grouped[i].clone())

    def fetch(
        self,
        device: torch.device,
        fallback: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._cache:
            return torch.stack(list(self._cache), dim=0).to(device)
        if fallback is None:
            raise ValueError(
                "GroupProbBank is empty and no fallback was provided."
            )
        return ensure_grouped_probs(
            fallback,
            num_groups=self._num_groups,
            concepts_per_group=self._concepts_per_group,
        ).to(device).float()

    def __len__(self) -> int:
        return len(self._cache)
