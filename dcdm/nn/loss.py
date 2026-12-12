import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal



class DistillationLoss(nn.Module):
    def __init__(self, model='clip', mode: Literal['concat', 'text_embeds_only', 'image_embeds_only'] = 'concat',
                 cosine_variant='relational'):
        super().__init__()
        self.cosine_variant = cosine_variant
        assert cosine_variant in [
            'simple', 'relational'], f"Unsupported cosine_variant: {cosine_variant}"
        assert mode in [
            'concat', 'text_embeds_only', 'image_embeds_only'
        ], f"Unsupported distillation mode: {mode}"
        self.huber_loss = nn.HuberLoss()
        self.mode = mode

    def _build_target_embeddings(self, batch):
        if self.mode == 'concat':
            if 'image_embedding' not in batch or 'text_embedding' not in batch:
                raise KeyError(
                    "Distillation mode 'concat' requires both `image_embedding` "
                    "and `text_embedding` in the batch."
                )
            return torch.cat(
                (batch['image_embedding'], batch['text_embedding']), dim=1
            )

        if self.mode == 'text_embeds_only':
            if 'text_embedding' not in batch:
                raise KeyError(
                    "Distillation mode 'text_embeds_only' requires "
                    "`text_embedding` in the batch."
                )
            return batch['text_embedding']

        if 'image_embedding' not in batch:
            raise KeyError(
                "Distillation mode 'image_embeds_only' requires "
                "`image_embedding` in the batch."
            )
        return batch['image_embedding']

    def _compute_similarity(self, embeddings):
        if self.cosine_variant == 'simple':
            return self.simple_cosine_sim(embeddings)
        elif self.cosine_variant == 'relational':
            return self.relational_consine_sim(embeddings)

    def forward(self, concept_logits, batch, concept_mean=None):
        embeddings = self._build_target_embeddings(batch)
        target_sim = self._compute_similarity(embeddings)
        concept_sim = self._compute_similarity(concept_logits)
        loss_logits = self.huber_loss(concept_sim, target_sim)
        if concept_mean is None:
            return loss_logits

        concept_mean_sim = self._compute_similarity(concept_mean)
        loss_mean = self.huber_loss(concept_mean_sim, target_sim)
        return loss_logits, loss_mean

    def simple_cosine_sim(self, embeddings):
        normalized = F.normalize(embeddings, p=2, dim=1)
        return normalized @ normalized.T

    def relational_consine_sim(self, embeddings):
        """calculate cos(e^{ij}, e^{kj})

        Args:
            embeddings (torch.Tensor): B, M

        Returns:
            _type_: _description_
        """

        # Compute pairwise differences
        diff = embeddings.unsqueeze(
            1) - embeddings.unsqueeze(0)  # shape (b, b, m)

        # Normalize the difference vectors along dim=-1
        diff_normed = F.normalize(diff, dim=-1, eps=1e-8)  # shape (b, b, m)

        # Compute cosine similarity: <e^{ij}, e^{kj}>
        # We want to compute: cosine_sim[i, k, j] = cos(e^{ij}, e^{kj})
        # So align indices carefully:
        # diff_normed[i, j, :] is e^{ij}
        # diff_normed[k, j, :] is e^{kj}

        # Use einsum for batch-wise dot products:
        cosine_sim = torch.einsum(
            'ijm,kjm->ikj', diff_normed, diff_normed)  # shape (b, b, b)

        return cosine_sim


class InfoMaxLoss(nn.Module):
    """
    Mutual Information loss for Dirichlet-distributed q(y|x) with EMA marginal
    and partial-gradient control.

    Args:
        ema_momentum (float): Momentum for EMA update of the marginal distribution.
        alpha_grad (float): How much gradient to allow through batch marginal (0 = no grad, 1 = full grad).
        num_clusters (int): Number of clusters / concepts.
    """
    def __init__(self, ema_momentum=0.9, alpha_grad=0.05, num_clusters=10, use_dirichlet_entropy=False):
        super().__init__()
        self.ema_momentum = ema_momentum
        self.alpha_grad = alpha_grad
        self.num_clusters = num_clusters
        self.use_dirichlet_entropy = use_dirichlet_entropy

        # Initialize EMA marginal with uniform distribution
        self.register_buffer("ema_marginal", torch.full((num_clusters,), 1.0 / num_clusters))

    def forward(self, alpha, dirichlet_dist):
        """
        Compute InfoMax loss given Dirichlet concentration parameters alpha ∈ R^{B,K}.

        Returns:
            Tensor: scalar loss = - I_hat = H(y|x) - H(y)
        """
        eps = 1e-12
        # === Expected responsibilities ===
        r = alpha / (alpha.sum(dim=-1, keepdim=True) + eps)  # E[y|x], shape [B, K]
        # === Conditional entropy H(y|x) using analytic Dirichlet entropy ===
        H_y_given_x = dirichlet_dist.entropy().mean()  # scalar

        # === Update EMA marginal of responsibilities ===
        batch_marginal = r.mean(dim=0)  # [K]
        with torch.no_grad():
            self.ema_marginal.mul_(self.ema_momentum).add_((1 - self.ema_momentum) * batch_marginal)

        # === Mix EMA marginal with batch marginal for partial gradient flow ===
        marginal_mixed = (1 - self.alpha_grad) * self.ema_marginal.detach() + self.alpha_grad * batch_marginal
        # === Marginal entropy H(y) using categorical entropy of responsibilities ===
        H_y = -(marginal_mixed * (marginal_mixed.clamp_min(eps)).log()).sum()

        # === Mutual Information estimate ===
        I_hat = H_y - H_y_given_x
        loss = -I_hat

        return loss
