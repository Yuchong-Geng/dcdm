# Dirichlet Concept Diffusion Models

Code for *Unsupervised Concept Discovery with Dirichlet Concept Diffusion Models* (Yuchong Geng and Ao Tang, [NeurIPS 2026](https://openreview.net/forum?id=ahE8Fplb25), [arXiv:2612.20190](https://arxiv.org/abs/2612.20190)). The Python package is `dcdm`. `DCDM` trains in pixel space; `LDCD` uses a frozen first-stage autoencoder and trains diffusion in latent space.

## Setup

Run commands from the repository root. The supplied environment targets Python 3.10 and CUDA training:

```bash
conda env create -f environment.yml
conda activate dcdm
```

The environment installs this repository in editable mode. Datasets are not included. Trained weights are on Hugging Face; see [Pretrained weights](#pretrained-weights). Paths in the YAML configs are relative to the repository root unless they are absolute.

## Run a pixel-space example

The FashionMNIST DCDM config learns 10 concepts in one group and trains from scratch:

```bash
python scripts/prepare_fashionmnist.py
python scripts/main.py fit --config configs/dcdm/fashionmnist.yaml
```

The default config trains on one GPU. Change its `trainer` settings for your hardware. For a quick configuration check without starting training:

```bash
python scripts/main.py fit --config configs/dcdm/fashionmnist.yaml --print_config
```

## Pretrained weights

The weights of the paper's five models are on Hugging Face at [`yg534/dcdm`](https://huggingface.co/yg534/dcdm). Download them into the repository root; each file lands at the path its config expects:

```bash
hf download yg534/dcdm --include "models/*" --local-dir .
```

| Model | Config | Checkpoint |
|---|---|---|
| FashionMNIST, DCDM, 10 concepts | `configs/dcdm/fashionmnist.yaml` | `models/dcdm/fashionmnist_10c1g.ckpt` |
| CIFAR-10, LDCD, 16 concepts | `configs/ldcd/cifar10_no_distill_16c1g.yaml` | `models/ldcd/cifar10_16c1g.ckpt` |
| CelebA, LDCD, 24 concepts in 4 groups | `configs/ldcd/celeba_no_distill_24c4g.yaml` | `models/ldcd/celeba_24c4g.ckpt` |
| LSUN Bedroom, LDCD, 24 concepts | `configs/ldcd/lsun_bedroom_no_distill_24c1g.yaml` | `models/ldcd/lsun_bedroom_24c1g.ckpt` |
| LSUN Church, LDCD, 24 concepts | `configs/ldcd/lsun_church_no_distill_24c1g.yaml` | `models/ldcd/lsun_church_24c1g.ckpt` |

The download also contains each dataset's first-stage autoencoder under `models/first_state_models/`, which the LDCD configs load, and the CIFAR-10 zero-cluster UNet that the CIFAR-10 configs start from. The checkpoints hold only model weights (`state_dict`, including the EMA weights used for sampling). They load with `torch.load(..., weights_only=True)` but cannot resume training.

To generate samples from each FashionMNIST concept, as in the paper's uncurated FashionMNIST grid:

```bash
python -m scripts.eval.eval_conditional_concept_generation --config configs/dcdm/fashionmnist.yaml \
  --ckpt models/dcdm/fashionmnist_10c1g.ckpt --outdir outputs/fashionmnist_concepts --split train --device cuda \
  --batch_size 64 --num_workers 4 --num_samples_per_concept 1 --num_representative_samples 1 \
  --num_top_source_distributions_per_concept 10 --topk_gallery_size 10 --num_generated_samples_per_topk_code 1 \
  --skip_global_artifacts --seed 0
```

The other models work the same way with their own `--config` and `--ckpt`. Evaluation loads the weights directly and ignores the `unet_ckpt_path` initialization named in the config.

## Reproduce the CIFAR-10 latent-space run

The main-table CIFAR-10 model uses 16 concepts in one group: `configs/ldcd/cifar10_no_distill_16c1g.yaml`. `configs/ldcd/cifar10_no_distill_24c1g.yaml` is the 24-concept variant from the capacity ablation. Both configs require:

- The processed Hugging Face dataset at `data/cifar10_clip_instrcutblip_vision`, including image, target, caption, image embedding, and text embedding fields.
- The first-stage autoencoder checkpoint at `models/first_state_models/autoencoderCIFAR10/latent_4x8x8/last-v2.ckpt` (in the pretrained weights).
- The UNet initialization checkpoint at `models/ldcd/CIFAR10LDCDZeroCluster/post_300k/step=400000-train_loss_simple=0.1995.ckpt` (in the pretrained weights).

Set the corresponding `root`, `first_stage_config.params.ckpt_path`, and `unet_ckpt_path` entries in the config if your files are elsewhere. Then run:

```bash
python scripts/main.py fit --config configs/ldcd/cifar10_no_distill_16c1g.yaml
```

Each config continues training from a UNet trained without concept conditioning (the zero-cluster stage). `configs/autoencoder/cifar10_autoencoder.yaml` provides the first-stage training settings.

## Included configurations

The repository includes FashionMNIST pixel-space DCDM, the CIFAR-10 first-stage autoencoder, and the 16- and 24-concept CIFAR-10 latent-space LDCD runs. It also includes the LDCD configs for CelebA, LSUN Bedroom, and LSUN Church: each dataset's zero-cluster stage (no concept conditioning) and the concept-conditioned run that starts from it, plus the four-group CelebA variant. These configs require dataset-specific first-stage autoencoder checkpoints, which are in the pretrained weights. The concept-conditioned runs may also require the zero-cluster UNet checkpoints named in their YAML files; train those with the matching zero-cluster config.

## Checks and layout

The small CPU test suite uses `unittest` and runs inside the `dcdm` environment:

```bash
python -m unittest discover -s tests -v
```

`dcdm/nn/` contains the diffusion models; `dcdm/datasets/` contains data modules for MNIST, FashionMNIST, CIFAR-10, CelebA, and LSUN; `configs/` contains experiment settings; and `scripts/eval/` contains evaluation tools. The evaluation scripts have their own CLI arguments and generally require a trained checkpoint and the matching config. The concept metrics embed images with DINOv2 (`facebook/dinov2-base`) and CLIP (`openai/clip-vit-base-patch32`) loaded from the local Hugging Face cache. Pass `--allow_encoder_downloads` to download them on first use.

## Citation

If you use this code or the pretrained weights, please cite:

```bibtex
@inproceedings{geng2026dcdm,
  title     = {Unsupervised Concept Discovery with Dirichlet Concept Diffusion Models},
  author    = {Geng, Yuchong and Tang, Ao},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=ahE8Fplb25}
}
```

## License

The code is released under the MIT License (see `LICENSE`). Parts are adapted from MIT-licensed projects listed in `THIRD_PARTY_NOTICES.md`. The pretrained weights are released separately for non-commercial research use only; see the license in the Hugging Face repository.
