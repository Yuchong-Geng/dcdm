"""Checkpoint-loading and parameter-freezing helpers for DCDM-family models.

These functions take the LightningModule as their first argument and operate
on its existing attributes — no parameter or buffer registrations move.
"""
from __future__ import annotations

from typing import Iterable

import torch


# Mapping from pre-rename state-dict key suffixes to current names. Used by
# the load-state-dict pre-hook on DCDM so existing checkpoints still load
# after the cluster->concept rename.
LEGACY_STATE_DICT_KEYS = {
    "cluster_centers": "concept_centers",
    "_cluster_prior_logits": "_concept_prior_logits",
    "posterior_cluster_coef": "posterior_concept_coef",
}


def translate_legacy_state_dict_keys(
    state_dict: dict, prefix: str, *_args, **_kwargs
) -> None:
    """Rename pre-rename keys in-place.

    Designed for use as a ``Module._register_load_state_dict_pre_hook``
    callback: it receives the state_dict, the module's prefix in the parent
    state_dict (e.g. ``""`` for the top-level LightningModule), and PyTorch's
    bookkeeping args we don't need.

    Old ckpts have keys like ``cluster_centers`` at the top level (prefix ``""``)
    or ``_cluster_prior_logits``. Rewrite to the post-rename names.
    """
    for old_suffix, new_suffix in LEGACY_STATE_DICT_KEYS.items():
        old_key = prefix + old_suffix
        new_key = prefix + new_suffix
        if old_key in state_dict and new_key not in state_dict:
            state_dict[new_key] = state_dict.pop(old_key)


def load_unet_from_ckpt(
    model, path: str, ignore_keys: Iterable[str] | None = None
) -> None:
    """Load a UNet state dict into ``model.model.diffusion_model`` from a
    Lightning ckpt at ``path``.

    Strips the "model.diffusion_model." or "diffusion_model." prefix, drops
    any keys whose stripped name starts with an entry in ``ignore_keys``,
    and skips keys whose ckpt shape doesn't match the current model shape.
    """
    ignore_keys = list(ignore_keys or [])
    sd = torch.load(path, map_location="cpu")
    if "state_dict" in sd:
        sd = sd["state_dict"]
    unet_sd = {}
    current_sd = model.model.diffusion_model.state_dict()
    skipped_mismatch = []
    for k, v in sd.items():
        if k.startswith("model.diffusion_model."):
            new_k = k.replace("model.diffusion_model.", "", 1)
        elif k.startswith("diffusion_model."):
            new_k = k.replace("diffusion_model.", "", 1)
        else:
            continue
        if any(new_k.startswith(ik) for ik in ignore_keys):
            continue
        if new_k in current_sd and current_sd[new_k].shape != v.shape:
            skipped_mismatch.append(
                (new_k, tuple(v.shape), tuple(current_sd[new_k].shape))
            )
            continue
        unet_sd[new_k] = v
    missing, unexpected = model.model.diffusion_model.load_state_dict(
        unet_sd, strict=False
    )
    print(
        f"Restored UNet from {path} with {len(missing)} missing and "
        f"{len(unexpected)} unexpected keys"
    )
    if skipped_mismatch:
        print(f"Skipped {len(skipped_mismatch)} keys due to shape mismatch")
        if len(skipped_mismatch) <= 20:
            for key, ckpt_shape, model_shape in skipped_mismatch:
                print(
                    f"Shape mismatch for {key}: ckpt {ckpt_shape} vs "
                    f"model {model_shape}"
                )
    if len(missing) > 0:
        print(f"Missing Keys: {missing}")
    if len(unexpected) > 0:
        print(f"Unexpected Keys: {unexpected}")


def freeze_concept_conditioning_params(model) -> None:
    if model.use_group_specific_basis:
        model.group_center_coeffs.requires_grad = False
    else:
        model.concept_centers.requires_grad = False
    for param in model.concept_classifier.parameters():
        param.requires_grad = False
    if model.concept_embedding is not None:
        model.concept_embedding.weight.requires_grad = False


def freeze_unet_backbone_except_film(model) -> None:
    trainable_names = []
    for name, param in model.model.diffusion_model.named_parameters():
        keep_trainable = "concept_film" in name
        param.requires_grad = keep_trainable
        if keep_trainable:
            trainable_names.append(name)
    print(
        f"Freezing UNet backbone; keeping {len(trainable_names)} "
        "FiLM parameter tensors trainable."
    )
