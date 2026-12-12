"""TensorBoard image-logging helpers for DCDM and LDCD.

The DCDM/LDCD model classes only contain a thin ``log_images`` method that
delegates here. Everything image-grid / concept-retrieval related lives in
this module so the model files can stay focused on the core algorithm
(training step, loss, sampling math, Lightning hooks).

These functions take the model as their first argument and reach into its
public attributes/methods (``model.concept_classifier``, ``model.q_sample``,
``model.sample_from_concept_logits``, ``model.train_group_bank`` etc.).
That coupling is intentional — the visualization code is genuinely tied to
the model's specific concept structure.
"""
from __future__ import annotations

import numpy as np
import torch
from einops import repeat
from torch.nn import functional as F
from torchvision.utils import make_grid


# ---------------------------------------------------------------------------
# Concept-retrieval helpers
# ---------------------------------------------------------------------------


def resolve_concept_retrieval_width(model, group_prob_bank, samples_per_concept):
    """How many top-K exemplars to retrieve per concept."""
    requested = max(1, int(samples_per_concept))
    if model.force_zero_concept_conditioning:
        return requested
    grouped_bank = model._ensure_grouped_probs(group_prob_bank)
    if grouped_bank.size(0) == 0:
        raise ValueError("group_prob_bank must contain at least one sample.")
    return min(requested, int(grouped_bank.size(0)))


@torch.no_grad()
def build_concept_retrieval_batch(model, group_prob_bank, samples_per_concept=1):
    """For each concept k, gather the top-``samples_per_concept`` training-time
    exemplars whose posterior assigned highest probability to k. Returns the
    full concept-distribution codes plus the matching FiLM concept-cond.
    """
    total = int(model.num_concepts * samples_per_concept)
    grouped_bank = model._ensure_grouped_probs(group_prob_bank).to(model.device).float()
    if grouped_bank.size(0) == 0:
        raise ValueError("group_prob_bank must contain at least one sample.")

    if model.force_zero_concept_conditioning:
        sampled_codes = torch.zeros(
            (total, model.num_concept_groups, model.concepts_per_group),
            device=model.device,
            dtype=grouped_bank.dtype,
        )
        concept_cond = model._zero_concept_cond(
            total, model.device, grouped_bank.dtype
        )
        return sampled_codes, concept_cond

    k = resolve_concept_retrieval_width(model, grouped_bank, samples_per_concept)
    sampled_batches = []
    for global_concept_idx in range(model.num_concepts):
        group_idx = global_concept_idx // model.concepts_per_group
        concept_idx = global_concept_idx % model.concepts_per_group
        target_scores = grouped_bank[:, group_idx, concept_idx]
        topk_idx = torch.topk(target_scores, k=k, dim=0).indices
        sampled_codes = grouped_bank[topk_idx].clone()
        sampled_batches.append(sampled_codes)

    sampled_codes = torch.cat(sampled_batches, dim=0)
    concept_cond = model._build_concept_cond_from_probs(sampled_codes)
    return sampled_codes, concept_cond


@torch.no_grad()
def sample_concept_retrieval(
    model,
    group_prob_bank,
    samples_per_concept=1,
    return_intermediates=False,
    verbose=True,
):
    """Sample one image per concept using training-time retrieval as the
    concept code. Used by ``log_images`` to visualize 'what does the model
    generate for each concept under in-distribution conditioning'.
    """
    sampled_codes, concept_cond = build_concept_retrieval_batch(
        model, group_prob_bank, samples_per_concept=samples_per_concept,
    )
    return model.sample_from_concept_code(
        sampled_codes,
        concept_cond=concept_cond,
        samples_per_code=1,
        return_intermediates=return_intermediates,
        verbose=verbose,
    )


def grid_grouped_samples(samples, samples_per_row):
    """Lay out [B, C, H, W] tensor into a grid with ``samples_per_row`` cols."""
    if not isinstance(samples, torch.Tensor) or samples.dim() != 4:
        return samples
    samples_per_row = max(1, min(int(samples_per_row), samples.size(0)))
    return make_grid(samples, nrow=samples_per_row)


def get_grouped_sample_column(samples, samples_per_row, column_idx=0):
    """Extract every ``samples_per_row``-th sample starting at ``column_idx``."""
    if not isinstance(samples, torch.Tensor) or samples.dim() != 4:
        return samples
    samples_per_row = max(1, min(int(samples_per_row), samples.size(0)))
    column_idx = max(0, min(int(column_idx), samples_per_row - 1))
    return samples[column_idx::samples_per_row]


# ---------------------------------------------------------------------------
# Image-logging entry points (called by DCDM/LDCD.log_images)
# ---------------------------------------------------------------------------


def log_images_dcdm(
    model,
    batch,
    n_row=2,
    sample=True,
    return_keys=None,
    cover_each_concept=True,
    samples_per_concept=4,
    plot_denoise_rows=False,
    plot_sample_w_concept_denoise_row=True,
    sample_w_concept_log_every_t=None,
    **kwargs,
):
    log = dict()
    hard_smooth_lambda = float(kwargs.get("hard_smooth_lambda", 0.5))
    hard_smooth_lambda = max(0.0, min(1.0, hard_smooth_lambda))
    if sample_w_concept_log_every_t is None:
        sample_w_concept_log_every_t = max(1, model.log_every_t // 2)
    x = model.get_input(batch, model.first_stage_key)
    n_row = min(x.shape[0], n_row)

    # Get diffusion row
    diffusion_row = list()
    x_start = x[:n_row]
    # q(y | x_0)
    _, concept_logits = model.concept_classifier(x)
    group_logits_full = model._reshape_concept_groups(concept_logits)
    retrieval_group_probs = model.train_group_bank.fetch(
        model.device,
        fallback=model._grouped_posterior_mean(group_logits_full),
    )
    group_logits = group_logits_full[:n_row]
    group_probs = F.softmax(group_logits, dim=-1)
    concept_dist = model._sample_grouped_dirichlet(group_logits)
    if model.force_zero_concept_conditioning:
        concept_dist = torch.zeros_like(concept_dist)

    for t in range(model.num_timesteps):
        if t % model.log_every_t == 0 or t == model.num_timesteps - 1:
            t = repeat(torch.tensor([t]), '1 -> b',
                       b=n_row).to(model.device).long()
            noise = torch.randn_like(x_start)
            x_noisy = model.q_sample(
                x_start=x_start, y=concept_dist, t=t, noise=noise)
            diffusion_row.append(x_noisy.detach().cpu())

    log["diffusion_row"] = model._get_rows_from_list(diffusion_row)

    # sample according to concept logits from val image
    need_sample_intermediates = (
        plot_denoise_rows
        or (plot_sample_w_concept_denoise_row and not model.force_zero_concept_conditioning)
    )
    with model.ema_scope():
        x_sampled_out = model.sample_from_concept_logits(
            group_logits,
            samples_per_code=samples_per_concept,
            return_intermediates=need_sample_intermediates,
            log_every_t=sample_w_concept_log_every_t,
        )
        if need_sample_intermediates:
            x_sampled, input_denoise_row = x_sampled_out
        else:
            x_sampled, input_denoise_row = x_sampled_out, None
    log['sample'] = grid_grouped_samples(x_sampled, samples_per_concept)
    if plot_denoise_rows and input_denoise_row is not None:
        log['sample_denoise_row'] = model._get_rows_from_list(
            [z.detach().cpu() for z in input_denoise_row])

    if not model.force_zero_concept_conditioning:
        log['sample_w_concept'] = grid_grouped_samples(
            x_sampled, samples_per_concept
        )
        if plot_sample_w_concept_denoise_row and input_denoise_row is not None:
            log['sample_w_concept_denoise_row'] = model._get_rows_from_list([
                get_grouped_sample_column(
                    z.detach().cpu(), samples_per_concept
                )
                for z in input_denoise_row
            ])
        with model.ema_scope():
            group_argmax = group_probs.argmax(dim=-1)
            concept_dist_hard = F.one_hot(group_argmax, num_classes=model.concepts_per_group).float()
            concept_cond_hard = model._build_concept_cond_from_probs(concept_dist_hard)
            log['sample_w_concept_hard'] = model.sample_from_concept_code(
                concept_dist_hard,
                concept_cond=concept_cond_hard,
                samples_per_code=samples_per_concept,
            )
            log['sample_w_concept_hard'] = grid_grouped_samples(
                log['sample_w_concept_hard'], samples_per_concept
            )
            concept_dist_smooth = (
                (1.0 - hard_smooth_lambda) * group_probs + hard_smooth_lambda * concept_dist_hard
            )
            concept_cond_smooth = model._build_concept_cond_from_probs(concept_dist_smooth)
            log['sample_w_concept_hard_smooth'] = model.sample_from_concept_code(
                concept_dist_smooth,
                concept_cond=concept_cond_smooth,
                samples_per_code=samples_per_concept,
            )
            log['sample_w_concept_hard_smooth'] = grid_grouped_samples(
                log['sample_w_concept_hard_smooth'], samples_per_concept
            )

    if (
        not model.force_zero_concept_conditioning
        and model.num_concept_groups > 1
        and group_logits.size(0) >= 2
    ):
        pair_idx_a, pair_idx_b = 0, 1
        a_start = pair_idx_a * samples_per_concept
        b_start = pair_idx_b * samples_per_concept
        a_samples = x_sampled[a_start:a_start + samples_per_concept]
        b_samples = x_sampled[b_start:b_start + samples_per_concept]
        counterfactual_cols = [a_samples]
        # Cumulative swap: at step k, groups [0..k] come from B.
        swapped_logits = group_logits[pair_idx_a:pair_idx_a + 1].clone()
        logits_b = group_logits[pair_idx_b:pair_idx_b + 1]
        cumulative_swapped_logits = []
        for group_idx in range(model.num_concept_groups):
            swapped_logits[:, group_idx] = logits_b[:, group_idx]
            cumulative_swapped_logits.append(swapped_logits.clone())
        cumulative_swapped_logits = torch.cat(cumulative_swapped_logits, dim=0)
        with model.ema_scope():
            cumulative_swapped_samples = model.sample_from_concept_logits(
                cumulative_swapped_logits,
                samples_per_code=samples_per_concept,
                return_intermediates=False,
            )
        for group_idx in range(model.num_concept_groups):
            start = group_idx * samples_per_concept
            end = start + samples_per_concept
            counterfactual_cols.append(cumulative_swapped_samples[start:end])
        counterfactual_cols.append(b_samples)
        log['counterfactual_group_swap_a_from_b'] = model._get_rows_from_list(
            counterfactual_cols
        )
        counterfactual_single_cols = [a_samples]
        # One-group-at-a-time swap: only group g comes from B.
        single_swapped_logits = []
        for group_idx in range(model.num_concept_groups):
            single_swapped = group_logits[pair_idx_a:pair_idx_a + 1].clone()
            single_swapped[:, group_idx] = logits_b[:, group_idx]
            single_swapped_logits.append(single_swapped)
        single_swapped_logits = torch.cat(single_swapped_logits, dim=0)
        with model.ema_scope():
            single_swapped_samples = model.sample_from_concept_logits(
                single_swapped_logits,
                samples_per_code=samples_per_concept,
                return_intermediates=False,
            )
        for group_idx in range(model.num_concept_groups):
            start = group_idx * samples_per_concept
            end = start + samples_per_concept
            counterfactual_single_cols.append(single_swapped_samples[start:end])
        counterfactual_single_cols.append(b_samples)
        log['counterfactual_group_swap_single_a_from_b'] = model._get_rows_from_list(
            counterfactual_single_cols
        )

    log["inputs"] = x_start

    if sample:
        with model.ema_scope():
            concept_samples = model.sample(
                return_intermediates=False,
                cover_each_concept=cover_each_concept,
                samples_per_concept=samples_per_concept,
            )
            retrieval_samples = None
            retrieval_samples_per_concept = samples_per_concept
            if cover_each_concept:
                retrieval_samples_per_concept = resolve_concept_retrieval_width(
                    model,
                    retrieval_group_probs,
                    samples_per_concept,
                )
                retrieval_samples = sample_concept_retrieval(
                    model,
                    retrieval_group_probs,
                    samples_per_concept=samples_per_concept,
                    return_intermediates=False,
                )

        log['concept_samples'] = grid_grouped_samples(
            concept_samples, samples_per_concept
        )

        if cover_each_concept:
            log['concept_samples_retrieval'] = grid_grouped_samples(
                retrieval_samples, retrieval_samples_per_concept
            )

    if return_keys:
        if np.intersect1d(list(log.keys()), return_keys).shape[0] == 0:
            return log
        return {key: log[key] for key in return_keys}
    return log


@torch.no_grad()
def log_images_ldcd(
    model,
    batch,
    n_row=4,
    sample=True,
    return_keys=None,
    cover_each_concept=True,
    inpaint=True,
    plot_denoise_rows=False,
    plot_sample_w_concept_denoise_row=True,
    sample_w_concept_log_every_t=None,
    plot_progressive_rows=True,
    plot_diffusion_rows=True,
    samples_per_concept=4,
    **kwargs,
):
    log = dict()
    hard_smooth_lambda = float(kwargs.get("hard_smooth_lambda", 0.5))
    hard_smooth_lambda = max(0.0, min(1.0, hard_smooth_lambda))
    if sample_w_concept_log_every_t is None:
        sample_w_concept_log_every_t = max(1, model.log_every_t // 2)
    z, x, xrec = model.get_input(
        batch, model.first_stage_key, return_first_stage_outputs=True,
    )
    _, concept_logits = model.concept_classifier(x)
    group_logits_full = model._reshape_concept_groups(concept_logits)
    retrieval_group_probs = model.train_group_bank.fetch(
        model.device,
        fallback=model._grouped_posterior_mean(group_logits_full),
    )
    n_row = min(x.shape[0], n_row)
    N = n_row
    z_start = z[:N]
    x = x[:N]
    xrec = xrec[:N]

    log["inputs"] = x
    log["reconstruction"] = xrec

    # q(y | x_0)
    group_logits = group_logits_full[:N]
    group_probs = F.softmax(group_logits, dim=-1)
    concept_dist = model._sample_grouped_dirichlet(group_logits)
    if model.force_zero_concept_conditioning:
        concept_dist = torch.zeros_like(concept_dist)

    if plot_diffusion_rows:
        diffusion_row = list()
        for t in range(model.num_timesteps):
            if t % model.log_every_t == 0 or t == model.num_timesteps - 1:
                t = repeat(torch.tensor([t]), '1 -> b',
                           b=n_row).to(model.device).long()
                noise = torch.randn_like(z_start)
                z_noisy = model.q_sample(
                    x_start=z_start, y=concept_dist, t=t, noise=noise)
                diffusion_row.append(model.decode_first_stage(z_noisy).detach().cpu())
        log["diffusion_row"] = model._get_rows_from_list(diffusion_row)

    if not model.force_zero_concept_conditioning:
        with model.ema_scope():
            sample_w_concept_out = model.sample_from_concept_logits(
                group_logits,
                samples_per_code=samples_per_concept,
                return_intermediates=plot_sample_w_concept_denoise_row,
                log_every_t=sample_w_concept_log_every_t,
            )
            if plot_sample_w_concept_denoise_row:
                sample_w_concept, z_sample_w_concept_denoise_row = sample_w_concept_out
            else:
                sample_w_concept, z_sample_w_concept_denoise_row = (
                    sample_w_concept_out,
                    None,
                )
            log['sample_w_concept'] = grid_grouped_samples(
                sample_w_concept, samples_per_concept
            )
            if plot_sample_w_concept_denoise_row and z_sample_w_concept_denoise_row is not None:
                log['sample_w_concept_denoise_row'] = model._get_denoise_row_from_list([
                    get_grouped_sample_column(
                        z.detach().cpu(), samples_per_concept
                    )
                    for z in z_sample_w_concept_denoise_row
                ])
            group_argmax = group_probs.argmax(dim=-1)
            concept_dist_hard = F.one_hot(group_argmax, num_classes=model.concepts_per_group).float()
            concept_cond_hard = model._build_concept_cond_from_probs(concept_dist_hard)
            log['sample_w_concept_hard'] = model.sample_from_concept_code(
                concept_dist_hard,
                concept_cond=concept_cond_hard,
                samples_per_code=samples_per_concept,
            )
            log['sample_w_concept_hard'] = grid_grouped_samples(
                log['sample_w_concept_hard'], samples_per_concept
            )
            concept_dist_smooth = (
                (1.0 - hard_smooth_lambda) * group_probs + hard_smooth_lambda * concept_dist_hard
            )
            concept_cond_smooth = model._build_concept_cond_from_probs(concept_dist_smooth)
            log['sample_w_concept_hard_smooth'] = model.sample_from_concept_code(
                concept_dist_smooth,
                concept_cond=concept_cond_smooth,
                samples_per_code=samples_per_concept,
            )
            log['sample_w_concept_hard_smooth'] = grid_grouped_samples(
                log['sample_w_concept_hard_smooth'], samples_per_concept
            )
            if model.num_concept_groups > 1 and group_logits.size(0) >= 2:
                pair_idx_a, pair_idx_b = 0, 1
                a_start = pair_idx_a * samples_per_concept
                b_start = pair_idx_b * samples_per_concept
                a_samples = sample_w_concept[a_start:a_start + samples_per_concept]
                b_samples = sample_w_concept[b_start:b_start + samples_per_concept]
                counterfactual_cols = [a_samples]
                swapped_logits = group_logits[pair_idx_a:pair_idx_a + 1].clone()
                logits_b = group_logits[pair_idx_b:pair_idx_b + 1]
                cumulative_swapped_logits = []
                for group_idx in range(model.num_concept_groups):
                    swapped_logits[:, group_idx] = logits_b[:, group_idx]
                    cumulative_swapped_logits.append(swapped_logits.clone())
                cumulative_swapped_logits = torch.cat(cumulative_swapped_logits, dim=0)
                cumulative_swapped_samples = model.sample_from_concept_logits(
                    cumulative_swapped_logits,
                    samples_per_code=samples_per_concept,
                )
                for group_idx in range(model.num_concept_groups):
                    start = group_idx * samples_per_concept
                    end = start + samples_per_concept
                    counterfactual_cols.append(cumulative_swapped_samples[start:end])
                counterfactual_cols.append(b_samples)
                log['counterfactual_group_swap_a_from_b'] = model._get_rows_from_list(
                    counterfactual_cols
                )
                counterfactual_single_cols = [a_samples]
                single_swapped_logits = []
                for group_idx in range(model.num_concept_groups):
                    single_swapped = group_logits[pair_idx_a:pair_idx_a + 1].clone()
                    single_swapped[:, group_idx] = logits_b[:, group_idx]
                    single_swapped_logits.append(single_swapped)
                single_swapped_logits = torch.cat(single_swapped_logits, dim=0)
                single_swapped_samples = model.sample_from_concept_logits(
                    single_swapped_logits,
                    samples_per_code=samples_per_concept,
                )
                for group_idx in range(model.num_concept_groups):
                    start = group_idx * samples_per_concept
                    end = start + samples_per_concept
                    counterfactual_single_cols.append(single_swapped_samples[start:end])
                counterfactual_single_cols.append(b_samples)
                log['counterfactual_group_swap_single_a_from_b'] = model._get_rows_from_list(
                    counterfactual_single_cols
                )

    if sample:
        with model.ema_scope():
            samples_out = model.sample(
                return_intermediates=plot_denoise_rows,
                cover_each_concept=cover_each_concept,
                samples_per_concept=samples_per_concept,
            )
            retrieval_samples = None
            retrieval_samples_per_concept = samples_per_concept
            if cover_each_concept:
                retrieval_samples_per_concept = resolve_concept_retrieval_width(
                    model,
                    retrieval_group_probs,
                    samples_per_concept,
                )
                retrieval_samples = sample_concept_retrieval(
                    model,
                    retrieval_group_probs,
                    samples_per_concept=samples_per_concept,
                    return_intermediates=False,
                )
            if plot_denoise_rows:
                samples, z_denoise_row = samples_out
            else:
                samples, z_denoise_row = samples_out, None

        if cover_each_concept:
            log["samples"] = grid_grouped_samples(samples, samples_per_concept)
        else:
            log["samples"] = samples
        if plot_denoise_rows and z_denoise_row is not None:
            denoise_grid = model._get_denoise_row_from_list(
                [z.detach().cpu() for z in z_denoise_row])
            log["denoise_row"] = denoise_grid

        if cover_each_concept:
            log['concept_samples_retrieval'] = grid_grouped_samples(
                retrieval_samples, retrieval_samples_per_concept
            )

    if return_keys:
        if np.intersect1d(list(log.keys()), return_keys).shape[0] == 0:
            return log
        return {key: log[key] for key in return_keys}
    return log
