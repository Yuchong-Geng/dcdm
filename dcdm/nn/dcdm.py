import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.distributions.kl import kl_divergence
import numpy as np
from tqdm import tqdm
import torch.distributed as dist

from . import dirichlet_head, dcdm_ckpt, dcdm_logging
from .dirichlet_head import DirichletHeadConfig, GroupProbBank
from .ddpm import DDPM
from ..ldm_modules.diffusionmodules.util import (
    extract_into_tensor,
    make_ddim_sampling_parameters,
    make_ddim_timesteps,
    noise_like,
)
from .networks import ResNetClassifier, LinearAttributeScheduler
from .loss import DistillationLoss
from ..utils import *


class DCDM(DDPM):
    def __init__(self,
                 unet_config,
                 unet_concept_conditioned=False,
                 batch_size=12,
                 learning_rate=1.0e-6,
                 lr_scheduler_config=None,
                 num_concepts=10,
                 num_classes=256,
                 classifier_dropout=0,
                 loss_kl_weight=1.0,
                 kl_schedule_config=None,
                 loss_simple_weight=1.0,
                 loss_concept_distill_weight=0,
                 weight_decay=1e-4,
                 distill_cosine_variant='relational',
                 distill_embed_mode='concat',
                 num_concept_groups=1,
                 use_group_specific_basis=False,
                 group_basis_rank=None,
                 concept_output_type="logits",
                 dirichlet_tau=1.0,
                 dirichlet_alpha_activation="softplus",
                 dirichlet_kappa=4.0,
                 dirichlet_exp_logit_min=-10.0,
                 dirichlet_exp_logit_max=10.0,
                 dirichlet_prior_concentration=1.0,
                 dirichlet_prior_eps=1e-4,
                 conditioning_key=None,
                 concept_embed_dim=64,
                 enable_concept_film=False,
                 force_zero_concept_conditioning=False,
                 use_concept_drift=True,
                 use_denoiser_concept_conditioning=True,
                 freeze_unet_backbone=False,
                 save_unet_only=False,
                 unet_ckpt_path=None,
                 unet_ckpt_ignore_keys=None,
                 *args, **kwargs):
        """
        Dirichlet Concept Diffusion Model (DCDM) — pixel-space variant.

        """
        # Drop hyperparameters that earlier versions of this code accepted but
        # no longer exist. Older configs and checkpoint hparams may still carry
        # them, and DDPM.__init__ does not accept **kwargs.
        _LEGACY_KWARGS = (
            "loss_cluster_dispersion_weight",
            "backward_aggregate_every_t",
            "enable_cluster_metrics",
            "debug_cluster_diagnostics",
        )
        _dropped = [k for k in _LEGACY_KWARGS if k in kwargs]
        for k in _dropped:
            kwargs.pop(k, None)
        if _dropped:
            import warnings as _warnings
            _warnings.warn(
                f"DCDM ignoring removed legacy hyperparameter(s): "
                f"{', '.join(_dropped)}",
                DeprecationWarning,
                stacklevel=2,
            )

        # Accept the earlier "cluster" names of these arguments so older
        # configs and checkpoint hparams still load.
        _LEGACY_KWARG_RENAMES = {
            "num_init_clusters": "num_concepts",
            "unet_cluster_conditioned": "unet_concept_conditioned",
            "force_zero_cluster_conditioning": "force_zero_concept_conditioning",
            "samples_per_cluster": "samples_per_concept",
            "cover_each_cluster": "cover_each_concept",
        }
        _renamed = []
        for old_name, new_name in _LEGACY_KWARG_RENAMES.items():
            if old_name in kwargs:
                value = kwargs.pop(old_name)
                # samples_per_concept and cover_each_concept are sampling
                # arguments, not __init__ arguments; they are listed for completeness.
                if new_name == "num_concepts":
                    num_concepts = value
                elif new_name == "unet_concept_conditioned":
                    unet_concept_conditioned = value
                elif new_name == "force_zero_concept_conditioning":
                    force_zero_concept_conditioning = value
                _renamed.append((old_name, new_name))
        if _renamed:
            import warnings as _warnings
            _warnings.warn(
                "DCDM translating legacy kwarg name(s): "
                + ", ".join(f"{old} -> {new}" for old, new in _renamed),
                DeprecationWarning,
                stacklevel=2,
            )

        self.num_concepts = num_concepts
        self.num_classes = num_classes
        self.num_concept_groups = num_concept_groups
        self.use_group_specific_basis = use_group_specific_basis
        self.group_basis_rank = group_basis_rank
        self.concept_output_type = concept_output_type
        self.dirichlet_tau = float(dirichlet_tau)
        if self.dirichlet_tau <= 0:
            raise ValueError(
                f"dirichlet_tau must be > 0, got {self.dirichlet_tau}."
            )
        self.dirichlet_alpha_activation = str(dirichlet_alpha_activation).lower()
        if self.dirichlet_alpha_activation not in ("softplus", "exp", "softmax"):
            raise ValueError(
                "dirichlet_alpha_activation must be 'softplus', 'exp', or 'softmax', "
                f"got {self.dirichlet_alpha_activation}."
            )
        self.dirichlet_kappa = float(dirichlet_kappa)
        if self.dirichlet_kappa <= 0:
            raise ValueError(
                f"dirichlet_kappa must be > 0, got {self.dirichlet_kappa}."
            )
        self.dirichlet_exp_logit_min = float(dirichlet_exp_logit_min)
        self.dirichlet_exp_logit_max = float(dirichlet_exp_logit_max)
        if self.dirichlet_exp_logit_min > self.dirichlet_exp_logit_max:
            raise ValueError(
                "dirichlet_exp_logit_min must be <= dirichlet_exp_logit_max, "
                f"got {self.dirichlet_exp_logit_min} and {self.dirichlet_exp_logit_max}."
            )
        self.dirichlet_prior_concentration = float(dirichlet_prior_concentration)
        if self.dirichlet_prior_concentration <= 0:
            raise ValueError(
                "dirichlet_prior_concentration must be > 0, "
                f"got {self.dirichlet_prior_concentration}."
            )
        self.dirichlet_prior_eps = float(dirichlet_prior_eps)
        if self.dirichlet_prior_eps < 0:
            raise ValueError(
                "dirichlet_prior_eps must be >= 0, "
                f"got {self.dirichlet_prior_eps}."
            )
        if self.num_concepts % self.num_concept_groups != 0:
            raise ValueError(
                "num_concepts must be divisible by num_concept_groups. "
                f"Got {self.num_concepts} and {self.num_concept_groups}."
            )
        self.concepts_per_group = self.num_concepts // self.num_concept_groups

        if conditioning_key not in (None, 'crossattn'):
            raise Exception(f'only crossattn has been implemented, got {conditioning_key}')
        use_crossattn = conditioning_key == 'crossattn'
        if use_crossattn:
            print(f"Conditioning mode is set up {conditioning_key}")
            unet_config['params']['context_dim'] = concept_embed_dim
            unet_config['params']['use_spatial_transformer'] = True

        if enable_concept_film:
            unet_config['params']['enable_concept_film'] = True
            unet_config['params']['concept_cond_dim'] = self.num_concept_groups * concept_embed_dim

        super().__init__(unet_config, *args, **kwargs)  # Pass all arguments to DDPM

        # Checkpoints saved with the earlier "cluster" names (cluster_centers,
        # _cluster_prior_logits, posterior_cluster_coef) are renamed before loading.
        self._register_load_state_dict_pre_hook(
            dcdm_ckpt.translate_legacy_state_dict_keys
        )

        self.register_buffer(
            "_dirichlet_prior_alpha",
            torch.full(
                (self.num_concept_groups, self.concepts_per_group),
                fill_value=self.dirichlet_prior_concentration,
                dtype=torch.float32,
            ),
        )
        self.concept_embedding = None
        if use_crossattn or enable_concept_film:
            self.concept_embedding = nn.Embedding(self.num_concepts, concept_embed_dim)
        self.enable_concept_film = enable_concept_film
        self.concept_embed_dim = concept_embed_dim
        self.dirichlet_cfg = DirichletHeadConfig(
            num_groups=self.num_concept_groups,
            concepts_per_group=self.concepts_per_group,
            tau=self.dirichlet_tau,
            activation=self.dirichlet_alpha_activation,
            kappa=self.dirichlet_kappa,
            prior_eps=self.dirichlet_prior_eps,
            exp_logit_min=self.dirichlet_exp_logit_min,
            exp_logit_max=self.dirichlet_exp_logit_max,
            prior_concentration=self.dirichlet_prior_concentration,
        )
        self.train_retrieval_cache_max_size = 20000
        self.train_group_bank = GroupProbBank(
            max_size=self.train_retrieval_cache_max_size,
            num_groups=self.num_concept_groups,
            concepts_per_group=self.concepts_per_group,
        )

        self.unet_concept_conditioned = unet_concept_conditioned
        self.force_zero_concept_conditioning = force_zero_concept_conditioning
        self.use_concept_drift = use_concept_drift
        self.use_denoiser_concept_conditioning = use_denoiser_concept_conditioning
        self.freeze_unet_backbone = freeze_unet_backbone
        self.save_unet_only = save_unet_only
        self.unet_ckpt_path = unet_ckpt_path
        if self.unet_concept_conditioned:
            print("UNet taking input concatenated with concept centers. Input dim is {}".format(
                unet_config['params']['in_channels']))
        self.save_hyperparameters()
        if self.unet_ckpt_path is not None:
            self._load_unet_from_ckpt(self.unet_ckpt_path, unet_ckpt_ignore_keys or [])
        if self.freeze_unet_backbone:
            self._freeze_unet_backbone_except_film()
            if self.use_ema:
                self.model_ema = type(self.model_ema)(self.model)
                print(f"Keeping EMAs of {len(list(self.model_ema.buffers()))}.")

        # Initialize concept centers
        self.init_concepts()


        # q(y|x_0)
        self.concept_classifier = ResNetClassifier(num_classes=self.num_classes,
                                                   num_concepts=self.num_concepts,
                                                   dropout=classifier_dropout)
        self.distill_loss = DistillationLoss(
            cosine_variant=distill_cosine_variant, mode=distill_embed_mode)

        # Weight for Dirichlet KL regularizer.
        self.loss_kl_weight = loss_kl_weight
        self.loss_simple_weight = loss_simple_weight
        self.loss_concept_distill_weight = loss_concept_distill_weight
        self.weight_decay = weight_decay
        
        if kl_schedule_config is not None:
            self.kl_scheduler = LinearAttributeScheduler(self, **kl_schedule_config)
        else:
            self.kl_scheduler = None
        
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.lr_scheduler_config = lr_scheduler_config
        self.validation_step_outputs = []
        self.automatic_optimization = True

        self._first_val_epoch_finished = False

        named_params = dict(self.named_parameters())
        named_buffers = dict(self.named_buffers())
        if self.use_group_specific_basis:
            assert 'group_basis' in named_buffers and 'group_center_coeffs' in named_params
        else:
            assert 'concept_centers' in named_params

        # concept prior p(y); assume flat prior
        self._concept_prior_logits = nn.Parameter(
            torch.zeros((self.num_concepts,), dtype=torch.float32))

        if self.force_zero_concept_conditioning:
            self._freeze_concept_conditioning_params()

    def _freeze_concept_conditioning_params(self):
        return dcdm_ckpt.freeze_concept_conditioning_params(self)

    def _freeze_unet_backbone_except_film(self):
        return dcdm_ckpt.freeze_unet_backbone_except_film(self)

    @property
    def concept_prior(self):
        return F.softmax(self._concept_prior_logits, dim=0)

    def register_schedule(self, *args, **kwargs):
        super().register_schedule(*args, **kwargs)

        alphas = 1 - self.betas  # alphas are not stored as a buffer

        # Compute additional concept-conditional coefficients
        self.register_buffer('etas', 1 - torch.sqrt(alphas))
        # Coefficient for concept center contribution
        # K_t = 1 - sqrt(alphas_cumprod)
        self.register_buffer('K_t', 1 - self.sqrt_alphas_cumprod)
        self.register_buffer('recip_sqrt_alphas_cumprod_minus_one',
                             1 / self.sqrt_alphas_cumprod - 1)

        # q(x_{t-1} | x_t, x_0, y)
        posterior_concept_coef = 1 + \
            (self.sqrt_alphas_cumprod - 1) * (self.sqrt_alphas_cumprod + alphas) / \
            (torch.sqrt(alphas) * (1 - self.alphas_cumprod))
        self.register_buffer('posterior_concept_coef', posterior_concept_coef)

    def init_concepts(self):
        """Randomly initialize concept centers."""
        D = self.channels * self.image_size * self.image_size
        if self.use_group_specific_basis:
            G = self.num_concept_groups
            R = self.group_basis_rank
            if R is None:
                R = max(1, D // G)
            else:
                R = int(R)
            if R < 1:
                raise ValueError(f"group_basis_rank must be >= 1, got {R}.")
            if G * R > D:
                raise ValueError(
                    "Group-specific basis requires num_concept_groups * group_basis_rank <= "
                    f"channels * image_size * image_size, got {G} * {R} > {D}."
                )

            full_basis = torch.empty(D, G * R)
            nn.init.orthogonal_(full_basis)
            group_basis = full_basis.view(D, G, R).permute(1, 0, 2).contiguous()

            group_center_coeffs = torch.empty(G, self.concepts_per_group, R)
            nn.init.normal_(group_center_coeffs, mean=0.0, std=0.02)

            self.group_basis_rank = R
            self.register_buffer('group_basis', group_basis)
            self.group_center_coeffs = nn.Parameter(group_center_coeffs)
            return

        mu_flat = torch.empty(self.num_concepts, D)
        nn.init.orthogonal_(mu_flat)  # each row is approximately orthogonal
        concept_centers = mu_flat.view(self.num_concepts, self.channels,
                                       self.image_size, self.image_size,).clamp(-1., 1.)
        self.concept_centers = nn.Parameter(concept_centers)

    def _materialize_concept_centers(self):
        if not self.use_group_specific_basis:
            return self.concept_centers

        centers_flat = torch.einsum(
            'gdr,gkr->gkd', self.group_basis, self.group_center_coeffs
        )
        concept_centers = centers_flat.reshape(
            self.num_concepts,
            self.channels,
            self.image_size,
            self.image_size,
        )
        if self.__class__.__name__ != "LDCD":
            concept_centers = concept_centers.clamp(-1., 1.)
        return concept_centers

    def _get_concept_center_params(self):
        if self.use_group_specific_basis:
            return [self.group_center_coeffs] if self.group_center_coeffs.requires_grad else []
        if self.concept_centers.requires_grad:
            return [self.concept_centers]
        return []

    def _load_unet_from_ckpt(self, path, ignore_keys=None):
        return dcdm_ckpt.load_unet_from_ckpt(self, path, ignore_keys)

    def _reshape_concept_groups(self, concept_logits):
        return dirichlet_head.reshape_concept_groups(
            concept_logits,
            num_groups=self.num_concept_groups,
            concepts_per_group=self.concepts_per_group,
        )

    def _flatten_concept_groups(self, y):
        return dirichlet_head.flatten_concept_groups(y)

    def _posterior_alpha(self, group_logits):
        return dirichlet_head.posterior_alpha(group_logits, self.dirichlet_cfg)

    def _sample_grouped_dirichlet(self, group_logits):
        return dirichlet_head.sample_grouped_dirichlet(
            group_logits, self.dirichlet_cfg
        )

    def _sample_grouped_dirichlet_prior(self, batch_size, device=None, dtype=None):
        return dirichlet_head.sample_grouped_dirichlet_prior(
            self._dirichlet_prior_alpha,
            batch_size,
            num_groups=self.num_concept_groups,
            concepts_per_group=self.concepts_per_group,
            device=device,
            dtype=dtype,
        )

    def _build_concept_cond_from_probs(self, group_probs):
        if not self.enable_concept_film:
            return None
        return dirichlet_head.build_concept_cond_from_probs(
            group_probs,
            self.concept_embedding,
            num_groups=self.num_concept_groups,
            concepts_per_group=self.concepts_per_group,
            embed_dim=self.concept_embed_dim,
        )

    def _zero_concept_cond(self, batch_size, device, dtype):
        return dirichlet_head.zero_concept_cond(
            batch_size,
            num_groups=self.num_concept_groups,
            embed_dim=self.concept_embed_dim,
            device=device,
            dtype=dtype,
        )

    def _get_diffusion_concept_centers(self, y):
        concept_centers = self.get_concept_centers(y)
        if not self.use_concept_drift:
            return torch.zeros_like(concept_centers)
        return concept_centers

    def _ensure_grouped_probs(self, y):
        return dirichlet_head.ensure_grouped_probs(
            y,
            num_groups=self.num_concept_groups,
            concepts_per_group=self.concepts_per_group,
        )

    def _grouped_posterior_mean(self, group_logits):
        return dirichlet_head.grouped_posterior_mean(
            group_logits, self.dirichlet_cfg
        )

    @torch.no_grad()
    def sample_from_concept_code(
        self,
        concept_code,
        concept_cond=None,
        samples_per_code=1,
        return_intermediates=False,
        log_every_t=None,
        verbose=True,
        use_ddim=False,
        num_ddim_steps=50,
        ddim_eta=0.0,
    ):
        if concept_code.dim() == 1:
            concept_code = concept_code.unsqueeze(0)
        elif concept_code.dim() == 2:
            if (concept_code.size(0) == self.num_concept_groups
                    and concept_code.size(1) == self.concepts_per_group):
                concept_code = concept_code.unsqueeze(0)
        concept_code = concept_code.to(self.device).float()
        if samples_per_code > 1:
            concept_code = concept_code.repeat_interleave(samples_per_code, dim=0)
            if concept_cond is not None:
                concept_cond = concept_cond.repeat_interleave(samples_per_code, dim=0)
        if self.force_zero_concept_conditioning:
            concept_code = torch.zeros_like(concept_code)
        if concept_cond is not None:
            concept_cond = concept_cond.to(self.device)
        shape = (concept_code.size(0), self.channels, self.image_size, self.image_size)
        noise = torch.randn(shape, device=self.device)
        x_noisy = noise + self._get_diffusion_concept_centers(concept_code)
        if use_ddim:
            samples_out = self.ddim_sample_loop(
                x_noisy,
                concept_code,
                concept_cond=concept_cond,
                num_ddim_steps=num_ddim_steps,
                eta=ddim_eta,
                return_intermediates=return_intermediates,
                log_every_t=log_every_t,
                verbose=verbose,
            )
        else:
            samples_out = self.p_sample_loop_w_inputs(
                x_noisy,
                concept_code,
                concept_cond=concept_cond,
                return_intermediates=return_intermediates,
                log_every_t=log_every_t,
                verbose=verbose,
            )
        return samples_out

    @torch.no_grad()
    def sample_from_concept_logits(
        self,
        concept_logits,
        samples_per_code=1,
        return_intermediates=False,
        log_every_t=None,
        verbose=True,
        use_ddim=False,
        num_ddim_steps=50,
        ddim_eta=0.0,
    ):
        concept_logits = self._reshape_concept_groups(concept_logits)
        concept_logits = concept_logits.to(self.device).float()
        if samples_per_code > 1:
            concept_logits = concept_logits.repeat_interleave(samples_per_code, dim=0)

        concept_dist = self._sample_grouped_dirichlet(concept_logits)
        if self.force_zero_concept_conditioning:
            concept_dist = torch.zeros_like(concept_dist)
            concept_cond = self._zero_concept_cond(
                concept_dist.size(0), concept_dist.device, concept_dist.dtype
            )
        else:
            concept_cond = self._build_concept_cond_from_probs(concept_dist)

        return self.sample_from_concept_code(
            concept_dist,
            concept_cond=concept_cond,
            samples_per_code=1,
            return_intermediates=return_intermediates,
            log_every_t=log_every_t,
            verbose=verbose,
            use_ddim=use_ddim,
            num_ddim_steps=num_ddim_steps,
            ddim_eta=ddim_eta,
        )

    def _report_nonfinite(self, **named_tensors):
        bad = []
        for name, tensor in named_tensors.items():
            if tensor is None:
                continue
            if not torch.isfinite(tensor).all():
                bad.append(name)
        if bad:
            print(f"Non-finite tensors at step {self.global_step}: {', '.join(bad)}")

    def q_mean_variance(self, x_start, y, t):
        """
        Compute mean of q(x_t | x_0, y) under the per-concept forward process.

        Args:
            x_start (Tensor): Clean image [B, C, H, W]
            y (Tensor): Concept assignment [B, K]
            t (Tensor): Diffusion timestep indices [B]

        Returns:
            Tensor: Mean of q(x_t | x_0, y), shape [B, C, H, W]
        """
        # Select concept centers
        selected_concept_centers = self._get_diffusion_concept_centers(y)

        # Compute mean
        mean = extract_into_tensor(
            self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        mean += extract_into_tensor(self.K_t, t,
                                    selected_concept_centers.shape) * selected_concept_centers
        assert mean.shape == x_start.shape

        variance = extract_into_tensor(
            1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = extract_into_tensor(
            self.log_one_minus_alphas_cumprod, t, x_start.shape)

        return mean, variance, log_variance

    def predict_start_from_noise(self, x_t, t, noise, y=None):
        """q(x_0, | x_t, y)
        derived from q(x_t | x_0, y) = 
        sqrt(alpha_cumpord) * x_t + K_t * mu_theta(y) + sqrt(1 - alpha_cumprod) * error
        """
        if y is not None:
            assert len(noise.shape) == 4
            concept_centers = self._get_diffusion_concept_centers(y)  # [B, C, H, W]
        else:
            raise Exception("dirichlet version expects y as input")

        sqrt_recip_alpha = extract_into_tensor(
            self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        recip_sqrt_alphas_cumprod_minus_one = extract_into_tensor(
            self.recip_sqrt_alphas_cumprod_minus_one, t, concept_centers.shape)
        sqrt_recipm1_alpha = extract_into_tensor(
            self.sqrt_recipm1_alphas_cumprod, t, noise.shape)

        x0_pred = sqrt_recip_alpha * x_t - recip_sqrt_alphas_cumprod_minus_one * \
            concept_centers - sqrt_recipm1_alpha * noise 

        return x0_pred

    def q_posterior(self, x_start, x_t, t, y=None):
        """q(x_{t-1} | x_t, x_0, y); reverse process
        posterior variance needs to be handled later (each concept has its own noise)
        """
        if y is not None:
            assert len(x_start.shape) == 4
            # [B, C, H, W]
            concept_centers = self._get_diffusion_concept_centers(y)
        else:
            raise Exception("dirichlet version expects y as input")

        # Coefficients
        # coef1&2 are for x_start/x_t;
        coef1 = extract_into_tensor(
            self.posterior_mean_coef1, t, x_start.shape)
        coef2 = extract_into_tensor(
            self.posterior_mean_coef2, t, x_start.shape)
        # coefk is for concept centers;
        coef_k = extract_into_tensor(
            self.posterior_concept_coef, t, concept_centers.shape)

        # Compute posterior means
        posterior_mean = coef1 * x_start + coef2 * \
            x_t + coef_k * concept_centers  # [B, C, H, W]

        posterior_variance = extract_into_tensor(
            self.posterior_variance, t, x_start.shape)
        posterior_log_variance_clipped = extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_start.shape)

        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, clip_denoised: bool, y=None, concept_cond=None):
        """p(x_{t-1} | x_t, y) parameterized by the mu_{\theta}

        Args:
            x (torch.Tensor): noised image at time step t; x_t: [B, C, H, W]
            t (torch.Tensor): time step
            clip_denoised (bool):
        """

        model_out = self.shared_denoise_step(x, t, y=y, concept_cond=concept_cond)
        if self.parameterization == "eps":
            x_recon = self.predict_start_from_noise(
                x, t=t, noise=model_out, y=y)
        elif self.parameterization == "x0":
            x_recon = model_out
        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, y=y, t=t)

        return model_mean, posterior_variance, posterior_log_variance

    def p_sample(self, x, y, t, clip_denoised=True, repeat_noise=False, concept_cond=None):
        B, C, H, W = x.shape
        
        noise = torch.randn_like(x)
        y_input = y
        if self.force_zero_concept_conditioning:
            y_input = torch.zeros_like(y)

        model_mean, _, model_log_variance = self.p_mean_variance(
            x=x, t=t, clip_denoised=clip_denoised, y=y_input, concept_cond=concept_cond)

        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(B,
                                                      *((1,) * (len(model_mean.shape) - 1)))
        p_sampled = model_mean + nonzero_mask * \
            (0.5 * model_log_variance).exp() * noise

        return p_sampled

    @torch.no_grad()
    def p_sample_loop(self, shape, cover_each_concept=False, samples_per_concept=1,
                      return_intermediates=False, verbose=True, concept_cond=None):
        b = shape[0]
        if cover_each_concept:
            b = int(self.num_concepts * samples_per_concept)
            ind = torch.arange(self.num_concepts, device=self.device).repeat_interleave(
                samples_per_concept)
            y_one_hot = F.one_hot(ind, num_classes=self.num_concepts)
        else:
            # sample concepts from concept prior
            dist = torch.distributions.Categorical(self.concept_prior)
            y_sampled = dist.sample((b,))
            y_one_hot = F.one_hot(
                y_sampled, num_classes=self.num_concepts)

        if self.force_zero_concept_conditioning:
            y_one_hot = torch.zeros_like(y_one_hot)

        # sample images (x_T) according to sampled concepts
        # P(x_T | y) = \mu(y) + N(0, I)
        y_one_hot = y_one_hot.type(torch.float32)
        if self.force_zero_concept_conditioning:
            concept_cond = self._zero_concept_cond(
                y_one_hot.size(0), y_one_hot.device, y_one_hot.dtype
            )
        elif concept_cond is None:
            concept_cond = self._build_concept_cond_from_probs(
                self._reshape_concept_groups(y_one_hot)
            )
        return self.sample_from_concept_code(
            y_one_hot,
            concept_cond=concept_cond,
            samples_per_code=1,
            return_intermediates=return_intermediates,
            verbose=verbose,
        )

    @torch.no_grad()
    def p_sample_loop_w_inputs(self, x_noisy, y_soft, concept_cond=None,
                               return_intermediates=False, log_every_t=None, verbose=True):
        b = x_noisy.shape[0]
        img = x_noisy
        intermediates = [img]
        log_every_t = self.log_every_t if log_every_t is None else max(1, int(log_every_t))
        sampling_desc = f"Sampling t (bs={b})"
        for i in tqdm(reversed(range(0, self.num_timesteps)), desc=sampling_desc,
                      total=self.num_timesteps, disable=self.global_rank != 0 or not verbose, leave=False):
            img = self.p_sample(img, y_soft, torch.full((b,), i, device=self.device, dtype=torch.long),
                                concept_cond=concept_cond,
                                clip_denoised=self.clip_denoised)
            if i % log_every_t == 0 or i == self.num_timesteps - 1:
                intermediates.append(img)
        if return_intermediates:
            return img, intermediates
        return img

    @torch.no_grad()
    def ddim_sample_loop(self, x_noisy, y_soft, concept_cond=None,
                         num_ddim_steps=50, eta=0.0,
                         return_intermediates=False, log_every_t=None, verbose=True):
        # Concept-conditioned DDIM with the same inputs and outputs as p_sample_loop_w_inputs.
        # Uses the vendored DDIM timestep and sigma schedule; a plain linspace over
        # [0, T-1] was unstable for latent-space checkpoints.
        if self.parameterization != "eps":
            raise NotImplementedError(
                f"ddim_sample_loop currently supports only eps parameterization, got {self.parameterization}."
            )

        b = x_noisy.shape[0]
        device = x_noisy.device

        n_steps = max(1, min(int(num_ddim_steps), self.num_timesteps))
        ddim_timesteps = np.asarray(
            make_ddim_timesteps("uniform", n_steps, self.num_timesteps, verbose=False),
            dtype=np.int64,
        )
        ddim_timesteps = np.clip(ddim_timesteps, 0, self.num_timesteps - 1)
        ddim_timesteps = np.unique(ddim_timesteps)
        alphacums = self.alphas_cumprod.detach().cpu().numpy()
        sigmas, alphas, alphas_prev = make_ddim_sampling_parameters(
            alphacums, ddim_timesteps, eta, verbose=False
        )
        rev_timesteps = np.flip(ddim_timesteps)
        rev_alphas = np.flip(alphas)
        rev_alphas_prev = np.flip(alphas_prev)
        rev_sigmas = np.flip(sigmas)

        y_input = torch.zeros_like(y_soft) if self.force_zero_concept_conditioning else y_soft
        mu_y = self._get_diffusion_concept_centers(y_input)

        img = x_noisy
        intermediates = [img]
        log_every_t = self.log_every_t if log_every_t is None else max(1, int(log_every_t))
        sampling_desc = f"DDIM sampling (bs={b}, steps={len(rev_timesteps)})"
        pbar = tqdm(zip(rev_timesteps, rev_alphas, rev_alphas_prev, rev_sigmas),
                    desc=sampling_desc, total=len(rev_timesteps),
                    disable=self.global_rank != 0 or not verbose, leave=False)
        for t_int, alpha_t, alpha_prev, sigma_t in pbar:
            t = torch.full((b,), int(t_int), device=device, dtype=torch.long)
            a_t = torch.full((b, 1, 1, 1), float(alpha_t), device=device, dtype=img.dtype)
            a_prev = torch.full((b, 1, 1, 1), float(alpha_prev), device=device, dtype=img.dtype)
            sigma_t = torch.full((b, 1, 1, 1), float(sigma_t), device=device, dtype=img.dtype)
            sqrt_a_t = a_t.sqrt()
            sqrt_a_prev = a_prev.sqrt()
            sqrt_one_minus_a_t = (1.0 - a_t).clamp_min(0.0).sqrt()

            eps = self.shared_denoise_step(img, t, y=y_input, concept_cond=concept_cond)

            x0_pred = (img - (1.0 - sqrt_a_t) * mu_y - sqrt_one_minus_a_t * eps) / sqrt_a_t
            if self.clip_denoised:
                x0_pred = x0_pred.clamp(-1.0, 1.0)

            dir_xt = (1.0 - a_prev - sigma_t.square()).clamp_min(0.0).sqrt() * eps
            img = sqrt_a_prev * x0_pred + (1.0 - sqrt_a_prev) * mu_y + dir_xt
            if eta > 0:
                img = img + sigma_t * torch.randn_like(img)

            if int(t_int) % log_every_t == 0 or int(t_int) == int(rev_timesteps[-1]):
                intermediates.append(img)

        if return_intermediates:
            return img, intermediates
        return img

    @torch.no_grad()
    def sample(self, batch_size=16, cover_each_concept=False,
               samples_per_concept=1, return_intermediates=False, verbose=True):
        image_size = self.image_size
        channels = self.channels
        return self.p_sample_loop((batch_size, channels, image_size, image_size),
                                  cover_each_concept=cover_each_concept,
                                  samples_per_concept=samples_per_concept,
                                  return_intermediates=return_intermediates,
                                  verbose=verbose)

    def q_sample(self, x_start, y, t, noise=None):
        """q(x_t | x_0) = sum over y q(y | x_0) * q(x_t | x_0, y)
        return q(x_t | x_0, y) over concepts

        Args:
            x_start (torch.Tensor): _description_
            y (torch.Tensor): _description_
            t (torch.Tensor): _description_
            noise (torch.Tensor, optional): _description_. Defaults to None.

        Returns:
            q_sampled_per_concept: q(x_t | x_0, y) over concepts [B, K, C, H, W]
        """

        B, C, H, W = x_start.shape
        concept_centers = self._get_diffusion_concept_centers(y) # [B, C, H, W]

        sqrt_alpha = extract_into_tensor(
            self.sqrt_alphas_cumprod, t, x_start.shape)
        K_t = extract_into_tensor(self.K_t, t, x_start.shape)

        mean = sqrt_alpha * x_start + K_t * concept_centers  # [B, C, H, W]

        noise = default(noise, lambda: torch.randn_like(concept_centers))
        assert noise.shape == (
            B, C, H, W), "noise dimension mismatch."
        noise_scale = extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, t, noise.shape)
        q_sampled = mean + noise_scale * noise

        return q_sampled

    def shared_denoise_step(self, x, t, y=None, concept_cond=None, return_features=False):
        """iterate through concepts

        Args:
            x (torch.Tensor): B, C, H, W
            t (torch.Tensor): B
            y (torch.Tensor): B, K

        Returns:
            torch.Tensor: unreduced predicated noise or x_start [B, K, C, H, W]/[B, C, H, W]
        """

        if y is not None:
            y_grouped = self._ensure_grouped_probs(y)
            concept_centers = self.get_concept_centers(y_grouped)
            if self.unet_concept_conditioned:
                denoiser_centers = concept_centers
                if not self.use_denoiser_concept_conditioning:
                    denoiser_centers = torch.zeros_like(concept_centers)
                x = torch.cat((x, denoiser_centers), dim=1)
            concept_tokens = None
            if (self.use_denoiser_concept_conditioning
                    and self.concept_embedding is not None):
                concept_probs = self._flatten_concept_groups(y_grouped)
                concept_ids = torch.arange(self.num_concepts, device=x.device)
                concept_tokens = self.concept_embedding(concept_ids)
                concept_tokens = concept_tokens.unsqueeze(0).expand(concept_probs.size(0), -1, -1)
                concept_tokens = concept_tokens * concept_probs.unsqueeze(-1)
            if (self.force_zero_concept_conditioning
                    or not self.use_denoiser_concept_conditioning):
                concept_cond = self._zero_concept_cond(
                    y_grouped.size(0), y_grouped.device, y_grouped.dtype
                )
            elif concept_cond is None:
                concept_cond = self._build_concept_cond_from_probs(y_grouped)
            c_crossattn = None
            if hasattr(self, "conditioning_key") and self.conditioning_key == "crossattn":
                if concept_tokens is None:
                    concept_tokens = torch.zeros(
                        y_grouped.size(0),
                        self.num_concepts,
                        self.concept_embed_dim,
                        device=x.device,
                        dtype=x.dtype,
                    )
                c_crossattn = [concept_tokens]
            model_out = self.model(
                x, t,
                c_crossattn=c_crossattn,
                concept_cond=concept_cond,
                return_features=return_features)
        else:
            raise Exception("expects y as input")

        return model_out
    
    def p_losses(self, x_start, classification_target, t, batch, noise=None):
        """concept centers and classifier fc need to be expanded before the call
        if samples contain poorly represented samples.
        """

        loss_dict = {}
        log_prefix = 'train' if self.training else 'val'

        # q(y | x_0)
        x_input = batch[self.first_stage_key].permute([0, 3, 1, 2])
        _, concept_logits = self.concept_classifier(x_input)

        group_logits = self._reshape_concept_groups(concept_logits)
        group_probs = F.softmax(group_logits, dim=-1)
        concept_dist = self._sample_grouped_dirichlet(group_logits)
        concept_cond = self._build_concept_cond_from_probs(concept_dist)
        loss_dict[f"{log_prefix}/logit_softmax_max"] = group_probs.max(dim=-1).values.mean()
        loss_dict[f"{log_prefix}/dirichlet_sample_max"] = concept_dist.max(dim=-1).values.mean()
        alpha_post = self._posterior_alpha(group_logits)
        loss_dict[f"{log_prefix}/dirichlet_alpha_sum_scaled"] = alpha_post.sum(dim=-1).mean()
        loss_dict[f"{log_prefix}/dirichlet_prior_alpha_sum"] = (
            self._dirichlet_prior_alpha.sum(dim=-1).mean()
        )
        dirichlet_mean = alpha_post / alpha_post.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        if self.training:
            self.train_group_bank.update(dirichlet_mean)
        if dirichlet_mean.shape != concept_logits.shape:
            dirichlet_mean = self._flatten_concept_groups(dirichlet_mean)
        
        # Log concept-distribution diagnostics every 500 steps.
        if self.global_step % 500 == 0:
            concept_dist_flat = self._flatten_concept_groups(concept_dist)
            self.logger.experiment.add_histogram("concept_dist", concept_dist_flat, global_step=self.global_step)
            samples_to_log = concept_dist_flat[:5].detach().cpu().numpy()
            def format_row(row):
                return "[" + ", ".join(f"{x:.4f}" for x in row.tolist()) + "]"
            lines = "\n".join([f"Sample {i}: {format_row(row)}" for i, row in enumerate(samples_to_log)])
            self.logger.experiment.add_text("concept_dist_samples", lines, self.global_step)
            concept_avg_responsibility = concept_dist_flat.detach().cpu().numpy().sum(axis=0) / concept_dist_flat.shape[0]
            self.logger.experiment.add_text("concept_avg_responsibility", f"{format_row(concept_avg_responsibility)}", self.global_step)
                
        
        # Dirichlet simplex code: KL(q(y | x_0) || p(y)) ELBO regularizer.
        alpha_prior = self._dirichlet_prior_alpha.to(
            device=alpha_post.device, dtype=alpha_post.dtype
        ).unsqueeze(0).expand_as(alpha_post)
        q_dist = torch.distributions.Dirichlet(alpha_post)
        p_dist = torch.distributions.Dirichlet(alpha_prior)
        kl_bg = kl_divergence(q_dist, p_dist)
        loss_kl_per_sample = kl_bg.sum(dim=-1)
        loss_kl = loss_kl_per_sample.mean()
        loss_dict.update({f'{log_prefix}/loss_kl': loss_kl})
        
        # Distillation targets are optional when the loss weight is disabled.
        if "image_embedding" in batch or "text_embedding" in batch:
            loss_distill, loss_distill_dirichlet_mean = self.distill_loss(
                concept_logits, batch, concept_mean=dirichlet_mean.detach()
            )
        elif self.loss_concept_distill_weight > 0:
            raise ValueError(
                "Concept distillation is enabled, but the batch is missing "
                "`image_embedding` / `text_embedding` targets."
            )
        else:
            loss_distill = concept_logits.new_zeros(())
            loss_distill_dirichlet_mean = concept_logits.new_zeros(())
        # Logging-only post-activation proxy; do not include this in optimization.
        loss_dict.update(
            {f'{log_prefix}/loss_distill_dirichlet_mean': loss_distill_dirichlet_mean}
        )
        loss_dict.update({f'{log_prefix}/loss_distill': loss_distill})
        
        B, C, H, W = x_start.shape
        noise = default(noise, lambda: torch.randn_like(x_start))
        conditioning_y = concept_dist
        if self.force_zero_concept_conditioning:
            conditioning_y = torch.zeros_like(concept_dist)
            concept_cond = self._zero_concept_cond(
                concept_dist.size(0), concept_dist.device, concept_dist.dtype
            )
        x_noisy = self.q_sample(
            x_start=x_start, y=conditioning_y, t=t, noise=noise)

        model_out = self.shared_denoise_step(
            x_noisy, t, y=conditioning_y, concept_cond=concept_cond)
        eps_pred_std = model_out.float().std()
        eps_true_std = noise.float().std()
        eps_pred_mean = model_out.float().mean()
        eps_true_mean = noise.float().mean()
        loss_dict.update({
            f"{log_prefix}/eps_pred_std": eps_pred_std,
            f"{log_prefix}/eps_true_std": eps_true_std,
            f"{log_prefix}/eps_pred_mean": eps_pred_mean,
            f"{log_prefix}/eps_true_mean": eps_true_mean,
        })

        if self.parameterization == "eps":
            target = noise
        elif self.parameterization == "x0":
            target = x_start
        else:
            raise NotImplementedError(
                f"Paramterization {self.parameterization} not yet supported")

        # [B]
        loss_diffusion = self.get_loss(
            model_out, target, mean=False).mean(dim=[1, 2, 3])

        loss_dict.update({f'{log_prefix}/loss_simple': loss_diffusion.mean()})
        loss_simple = loss_diffusion.mean() * self.l_simple_weight

        loss_vlb = (self.lvlb_weights[t] * loss_diffusion).mean()

        loss_diffusion = self.loss_simple_weight * loss_simple + self.original_elbo_weight * loss_vlb + \
            self.loss_kl_weight * loss_kl + \
                        self.loss_concept_distill_weight * loss_distill
        if not torch.isfinite(loss_diffusion).all():
            print(f"Non-finite loss at step {self.global_step}, skipping update.")
            if self.logger is not None and hasattr(self.logger, "experiment"):
                try:
                    self.logger.experiment.add_text(
                        "nan_guard", f"Non-finite loss at step {self.global_step}", self.global_step
                    )
                except Exception:
                    pass
            self._report_nonfinite(
                loss_simple=loss_simple,
                loss_vlb=loss_vlb,
                loss_kl=loss_kl,
                loss_distill=loss_distill,
                loss_total=loss_diffusion,
            )
            return None, loss_dict
        loss_dict.update({f'{log_prefix}/loss': loss_diffusion})
            

        return loss_diffusion, loss_dict

    def get_concept_centers(self, y):
        """mu_y from (q(y | x_0));
        return concept centers according to y sampled from q(y | x_0)

        Args:
            y (torch.Tensor): B * num_concepts;
            one-hot vector if using hard concept assignment

        Returns:
            selected concept centers: B * num_channel * img_height * img_width
        """
        concept_centers = self._materialize_concept_centers()
        if y.dim() == 3:
            concept_centers = concept_centers.view(
                self.num_concept_groups,
                self.concepts_per_group,
                self.channels,
                self.image_size,
                self.image_size
            )
            per_group = torch.einsum('bgs,gschw->bgchw', y.float(), concept_centers)
            return per_group.sum(dim=1)
        return torch.einsum('bk,kchw->bchw', y.float(), concept_centers)

    def configure_optimizers(self):
        lr = self.learning_rate
        print(f"Setting learning rate to {self.learning_rate:.2e}")
        params = [param for param in self.model.parameters() if param.requires_grad]
        if not self.force_zero_concept_conditioning:
            params += self._get_concept_center_params()
            params += [param for param in self.concept_classifier.parameters() if param.requires_grad]
            if self.concept_embedding is not None:
                params += [param for param in self.concept_embedding.parameters() if param.requires_grad]
        if self.learn_logvar:
            params += [self.logvar]
        opt_diffusion = torch.optim.AdamW(
            params, lr=lr, weight_decay=self.weight_decay)

        if self.lr_scheduler_config is not None:
            scheduler_config = self.lr_scheduler_config  # Assuming this is a dict
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt_diffusion,
                mode=scheduler_config.get("mode", "min"),
                factor=scheduler_config.get("factor", 0.1),
                patience=scheduler_config.get("patience", 5),
                threshold=scheduler_config.get("threshold", 1e-4),
            )
        else:
            scheduler = None

        if scheduler:
            return [opt_diffusion], [scheduler]
        else:
            return [opt_diffusion]

    def shared_step(self, batch):
        x = self.get_input(batch, self.first_stage_key)
        classification_target = batch['target']
        t = torch.randint(0, self.num_timesteps,
                          (x.shape[0],), device=self.device).long()
        return self.p_losses(x, classification_target, t, batch)


    def training_step(self, batch, batch_idx):
        loss_diffusion, loss_dict = self.shared_step(batch)
        if loss_diffusion is None:
            return torch.zeros((), device=self.device, requires_grad=True)

        self.log("global_step", float(self.global_step),
                 prog_bar=True, logger=False, on_step=True, on_epoch=False)
        self.log_dict(loss_dict, prog_bar=False,
                      logger=True, on_step=True, on_epoch=True, sync_dist=False)
        loss_dict = {k.split("/", 1)[-1]: v for k, v in loss_dict.items() if "grad" not in k and "weight" not in k}
        self.log_dict(loss_dict, prog_bar=True,
                      logger=False, on_step=True, on_epoch=False, sync_dist=False)

        return loss_diffusion

    def on_before_optimizer_step(self, optimizer, optimizer_idx=0):
        if self.kl_scheduler is not None:
            self.kl_scheduler.step()
            self.log("train/loss_kl_weight",
                     self.loss_kl_weight, on_step=True)

        if self.concept_embedding is not None:
            grad = self.concept_embedding.weight.grad
            if grad is not None:
                grad_norm = grad.norm(p=2)
                self.log("train/concept_embedding_grad_norm",
                         grad_norm, on_step=True, on_epoch=False,
                         prog_bar=True, logger=True)

        if self.use_group_specific_basis:
            group_center_coeffs_grad = self.group_center_coeffs.grad
            if group_center_coeffs_grad is not None:
                group_center_coeffs_grad_norm = group_center_coeffs_grad.norm(p=2)
                self.log("train/group_center_coeffs_grad_norm",
                         group_center_coeffs_grad_norm, on_step=True, on_epoch=False,
                         prog_bar=True, logger=True)
        else:
            concept_centers_grad = self.concept_centers.grad
            if concept_centers_grad is not None:
                concept_centers_grad_norm = concept_centers_grad.norm(p=2)
                self.log("train/concept_centers_grad_norm",
                         concept_centers_grad_norm, on_step=True, on_epoch=False,
                         prog_bar=True, logger=True)

        unet_conv = getattr(self.model.diffusion_model.input_blocks[0][0], "weight", None)
        if unet_conv is not None and unet_conv.grad is not None:
            unet_conv_grad_norm = unet_conv.grad.norm(p=2)
            self.log("train/unet_input_conv_grad_norm",
                     unet_conv_grad_norm, on_step=True, on_epoch=False,
                     prog_bar=True, logger=True)

        classifier_conv = getattr(getattr(self.concept_classifier, "resnet", None), "conv1", None)
        classifier_weight = getattr(classifier_conv, "weight", None) if classifier_conv is not None else None
        if classifier_weight is not None and classifier_weight.grad is not None:
            classifier_grad_norm = classifier_weight.grad.norm(p=2)
            self.log("train/classifier_conv1_grad_norm",
                     classifier_grad_norm, on_step=True, on_epoch=False,
                     prog_bar=True, logger=True)

    def on_train_batch_end(self, *args, **kwargs):
        super().on_train_batch_end(*args, **kwargs)
        with torch.no_grad():
            if self.__class__.__name__ != "LDCD" and not self.use_group_specific_basis:
                self.concept_centers.clamp_(-1., 1.)

    def on_save_checkpoint(self, checkpoint):
        if not self.save_unet_only:
            return
        state = checkpoint.get("state_dict", {})
        unet_prefix = "model.diffusion_model."
        filtered = {k: v for k, v in state.items() if k.startswith(unet_prefix)}
        checkpoint["state_dict"] = filtered

    def calculate_prior_from_count(self, concept_count):
        prior = concept_count / concept_count.sum()
        return prior


    @torch.no_grad()
    def validation_step(self, batch, batch_idx):

        loss_diffusion, loss_dict_no_ema = self.shared_step(batch)
        if loss_diffusion is None:
            return

        if self.use_ema_in_validation:
            with self.ema_scope():
                loss_diffusion_ema, loss_dict_ema = self.shared_step(batch)
                if loss_diffusion_ema is None:
                    return
                loss_dict_ema = {
                    key + '_ema': loss_dict_ema[key] for key in loss_dict_ema}
        self.log_dict(loss_dict_no_ema, prog_bar=False,
                      logger=True, on_step=False, on_epoch=True, sync_dist=True)
        if self.use_ema_in_validation:
            self.log_dict(loss_dict_ema, prog_bar=False,
                          logger=True, on_step=False, on_epoch=True, sync_dist=True)

        if self.lr_scheduler_config is not None:
            monitor = self.lr_scheduler_config.get(
                "monitor", "val/loss_simple")
            metric = loss_dict_no_ema[monitor]
            self.validation_step_outputs.append(metric)


    def on_validation_epoch_end(self):
        if self.lr_scheduler_config is None:
            return
        metric = torch.stack(self.validation_step_outputs).mean()
        if self.trainer is not None and self.trainer.num_devices > 1:
            dist.all_reduce(metric, op=torch.distributed.ReduceOp.AVG)
        lr_scheduler = self.lr_schedulers()
        lr_scheduler.step(metric)
        self.validation_step_outputs.clear()

    @torch.no_grad()
    def log_images(self, batch, **kwargs):
        return dcdm_logging.log_images_dcdm(self, batch, **kwargs)
