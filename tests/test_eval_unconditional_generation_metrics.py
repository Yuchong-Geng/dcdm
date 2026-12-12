import unittest
from argparse import Namespace
from pathlib import Path

import torch

from scripts.eval.eval_unconditional_generation_metrics import (
    build_summary,
    sample_unconditional_images,
)


class DummyUnconditionalLatentDiffusion:
    def __init__(self):
        self.device = torch.device("cpu")
        self.use_ema = False
        self.calls = []

    def sample_log(self, cond, batch_size, ddim, ddim_steps, **kwargs):
        self.calls.append(
            {
                "cond": cond,
                "batch_size": batch_size,
                "ddim": ddim,
                "ddim_steps": ddim_steps,
                "kwargs": kwargs,
            }
        )
        return torch.full((batch_size, 4, 8, 8), 0.25), {}

    def decode_first_stage(self, latents):
        return latents[:, :3]


class UnconditionalGenerationMetricsTests(unittest.TestCase):
    def test_unconditional_sampling_uses_null_conditioning(self):
        model = DummyUnconditionalLatentDiffusion()

        images = sample_unconditional_images(
            model,
            batch_size=7,
            use_ddim=False,
            num_ddim_steps=100,
            ddim_eta=0.0,
        )

        self.assertEqual(tuple(images.shape), (7, 3, 8, 8))
        self.assertEqual(len(model.calls), 1)
        self.assertIsNone(model.calls[0]["cond"])
        self.assertEqual(model.calls[0]["batch_size"], 7)
        self.assertFalse(model.calls[0]["ddim"])
        self.assertEqual(model.calls[0]["ddim_steps"], 100)

    def test_summary_keeps_grouped_metrics_empty_for_plain_baseline(self):
        args = Namespace(
            checkpoint=Path("model.ckpt"),
            config=Path("config.yaml"),
            output_dir=Path("out"),
            split="train",
            sampler="ddim",
            num_ddim_steps=100,
            ddim_eta=0.0,
            num_gen=50000,
            batch_size=256,
            feature_batch_size=128,
            max_samples=0,
            subset_seed=0,
            seed=2,
        )
        global_metrics = {
            "fid": 1.0,
            "kid_mean": 0.1,
            "kid_std": 0.01,
            "precision": 0.7,
            "recall": 0.6,
            "is_mean": 8.0,
            "is_std": 0.2,
            "feature_avg_pairwise_distance": 3.0,
            "feature_mean_variance": 0.4,
            "lpips_mean": 0.22,
            "lpips_std": 0.03,
            "ms_ssim_mean": 0.31,
            "ms_ssim_std": 0.04,
        }

        summary = build_summary(
            args,
            global_metrics,
            generated_bank_path=Path("generated.pt"),
            real_bank_path=Path("real.pt"),
            generated_images_tensor_path=Path("generated_uint8.pt"),
        )

        self.assertEqual(summary["num_gen"], 50000)
        self.assertEqual(summary["seed"], 2)
        self.assertEqual(summary["fid"], 1.0)
        self.assertIsNone(summary["label_grouped_fid_mean"])
        self.assertIsNone(summary["label_grouped_precision_mean"])
        self.assertIsNone(summary["label_grouped_recall_mean"])
        self.assertIsNone(summary["cluster_grouped_fid_mean"])


if __name__ == "__main__":
    unittest.main()
