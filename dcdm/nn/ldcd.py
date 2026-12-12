from einops import rearrange
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.utils import make_grid

from dcdm.ldm_modules.distributions.distributions import DiagonalGaussianDistribution
from dcdm.nn import dcdm_logging
from dcdm.nn.dcdm import DCDM
from dcdm.utils import average_across_device, instantiate_from_config


class LDCD(DCDM):
    """main class"""

    def __init__(self,
                 first_stage_config,
                 scale_factor=1.0,
                 scale_by_std=True,
                 *args, **kwargs):

        self.scale_by_std = scale_by_std
        ckpt_path = kwargs.pop("ckpt_path", None)
        ignore_keys = kwargs.pop("ignore_keys", [])
        super().__init__(*args, **kwargs)

        try:
            self.num_downs = len(
                first_stage_config.params.ddconfig.ch_mult) - 1
        except:
            self.num_downs = 0

        if not scale_by_std:
            self.scale_factor = scale_factor
        else:
            self.register_buffer('scale_factor', torch.tensor(scale_factor))

        self.instantiate_first_stage(first_stage_config)

        self.clip_denoised = False
        self.bbox_tokenizer = None

        self.restarted_from_ckpt = False
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys)
            self.restarted_from_ckpt = True

    @torch.no_grad()
    def on_train_batch_start(self, batch, batch_idx):
        # only for very first batch
        if self.scale_by_std and self.current_epoch == 0 and self.global_step == 0 and batch_idx == 0 and not self.restarted_from_ckpt:
            assert self.scale_factor == 1., 'rather not use custom rescaling and std-rescaling simultaneously'
            # set rescale weight to 1./std of encodings
            print("### USING STD-RESCALING ###")
            x = super().get_input(batch, self.first_stage_key)
            x = x.to(self.device)
            encoder_posterior = self.encode_first_stage(x)
            z = self.get_first_stage_encoding(encoder_posterior).detach()
            del self.scale_factor

            scale_factor = 1. / z.flatten().std()
            scale_factor = average_across_device(self.trainer, scale_factor)
            self.register_buffer('scale_factor', scale_factor)
            print(f"setting self.scale_factor to {self.scale_factor}")
            print("### USING STD-RESCALING ###")

    def register_schedule(self,
                          given_betas=None, beta_schedule="linear", timesteps=1000,
                          linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
        super().register_schedule(given_betas, beta_schedule,
                                  timesteps, linear_start, linear_end, cosine_s)

    def instantiate_first_stage(self, config):

        def disabled_train(self, mode=True):
            """Overwrite model.train with this function to make sure train/eval mode
            does not change anymore."""
            return self

        model = instantiate_from_config(config)
        self.first_stage_model = model.eval()
        self.first_stage_model.train = disabled_train
        for param in self.first_stage_model.parameters():
            param.requires_grad = False

    def _get_denoise_row_from_list(self, samples, desc='', force_no_decoder_quantization=False):
        denoise_row = []
        for zd in tqdm(samples, desc=desc, disable=self.global_rank != 0, leave=False):
            denoise_row.append(self.decode_first_stage(zd.to(self.device),
                                                       force_not_quantize=force_no_decoder_quantization))
        n_imgs_per_row = len(denoise_row)
        denoise_row = torch.stack(denoise_row)  # n_log_step, n_row, C, H, W
        denoise_grid = rearrange(denoise_row, 'n b c h w -> b n c h w')
        denoise_grid = rearrange(denoise_grid, 'b n c h w -> (b n) c h w')
        denoise_grid = make_grid(denoise_grid, nrow=n_imgs_per_row)
        return denoise_grid

    def get_first_stage_encoding(self, encoder_posterior):
        if isinstance(encoder_posterior, DiagonalGaussianDistribution):
            z = encoder_posterior.sample()
        elif isinstance(encoder_posterior, torch.Tensor):
            z = encoder_posterior
        else:
            raise NotImplementedError(
                f"encoder_posterior of type '{type(encoder_posterior)}' not yet implemented"
            )
        return self.scale_factor * z

    @torch.no_grad()
    def get_input(self, batch, k, return_first_stage_outputs=False):
        x = super().get_input(batch, k)

        encoder_posterior = self.encode_first_stage(x)
        z = self.get_first_stage_encoding(encoder_posterior).detach()
        out = [z]

        if return_first_stage_outputs:
            xrec = self.decode_first_stage(z)
            out.extend([x, xrec])

        return out

    @torch.no_grad()
    def decode_first_stage(self, z, predict_cids=False, force_not_quantize=False):
        z = 1. / self.scale_factor * z
        return self.first_stage_model.decode(z)

    # same as above but without decorator
    def differentiable_decode_first_stage(self, z, predict_cids=False, force_not_quantize=False):

        z = 1. / self.scale_factor * z
        return self.first_stage_model.decode(z)

    @torch.no_grad()
    def encode_first_stage(self, x):
        return self.first_stage_model.encode(x)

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
        samples_out = super().sample_from_concept_code(
            concept_code,
            concept_cond=concept_cond,
            samples_per_code=samples_per_code,
            return_intermediates=return_intermediates,
            log_every_t=log_every_t,
            verbose=verbose,
            use_ddim=use_ddim,
            num_ddim_steps=num_ddim_steps,
            ddim_eta=ddim_eta,
        )
        if return_intermediates:
            samples, intermediates = samples_out
            return self.decode_first_stage(samples), intermediates
        return self.decode_first_stage(samples_out)

    def shared_step(self, batch):
        x = self.get_input(batch, self.first_stage_key)[0]
        classification_target = batch['target']
        t = torch.randint(0, self.num_timesteps,
                          (x.shape[0],), device=self.device).long()
        return self.p_losses(x, classification_target, t, batch)

    def apply_model(self, x_noisy, t):
        x_recon = self.model(x_noisy, t)
        return x_recon

    @torch.no_grad()
    def progressive_denoising(self, shape, mask=None, x0=None, samples_per_concept=1,):

        timesteps = self.num_timesteps

        b = shape[0]
        b = int(self.num_concepts * samples_per_concept)
        shape = list(shape)
        shape[0] = b  # update batch size
        shape = tuple(shape)
        ind = torch.arange(self.num_concepts, device=self.device).repeat_interleave(
            samples_per_concept)
        y_one_hot = F.one_hot(ind, num_classes=self.num_concepts)

        # sample images (x_T) according to sampled concepts
        # P(x_T | y) = \mu(y) + N(0, I)
        y_one_hot = y_one_hot.type(torch.float32)
        concept_centers = self._get_diffusion_concept_centers(y_one_hot)
        img = torch.randn(shape, device=self.device)
        img += concept_centers
        intermediates = [img]

        iterator = tqdm(reversed(range(0, timesteps)), desc='Progressive Generation',
                        total=timesteps, disable=self.global_rank != 0, leave=False)

        for i in iterator:
            ts = torch.full((b,), i, device=self.device, dtype=torch.long)

            img = self.p_sample(
                img, y_one_hot, ts, clip_denoised=self.clip_denoised)
            x0_partial = self.predict_start_from_noise(img, ts, )

            if i % self.log_every_t == 0 or i == self.num_timesteps - 1:
                intermediates.append(x0_partial)

        return img, intermediates

    @torch.no_grad()
    def log_images(self, batch, **kwargs):
        return dcdm_logging.log_images_ldcd(self, batch, **kwargs)
