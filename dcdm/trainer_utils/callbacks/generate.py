import os
import random
import torch
import torchvision
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from lightning.pytorch.callbacks.callback import Callback


class GenerateCallback(Callback):
    def __init__(self, bar_graph_every_n_steps=None,
                 every_n_epochs=1, sanity_check_log_images=True,
                 validation_batch_idx=None, log_images_args=None,
                 nrow=2, image_save_dir="image_log", class_names=None):
        super().__init__()
        self.bar_graph_every_n_steps = bar_graph_every_n_steps
        self.every_n_epochs = every_n_epochs
        self.log_images_args = log_images_args
        self.validation_batch_idx = validation_batch_idx
        self.nrow = nrow
        self.sanity_check_log_images = sanity_check_log_images
        self.image_save_dir = image_save_dir  # Directory to save images
        self.class_names = class_names
        os.makedirs(self.image_save_dir, exist_ok=True)

    def on_validation_epoch_start(self, trainer, pl_module):
        if self.validation_batch_idx is None:
            self.validation_batch_idx = random.randint(
                0, len(trainer.val_dataloaders) - 1
            )

    def on_validation_epoch_end(self, trainer, pl_module):
        self.validation_batch_idx = None

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if batch_idx == self.validation_batch_idx:  # only store images from a certain batch
            if self.log_images_args is not None:
                log = pl_module.log_images(
                    batch, n_row=self.nrow, **self.log_images_args)
            else:
                log = pl_module.log_images(batch, n_row=self.nrow)
            self.log_images_to_tensorboard(trainer, log, split="val")

    def _get_log_step(self, trainer):
        pl_module = trainer.lightning_module
        if pl_module is not None and hasattr(pl_module, "get_log_step"):
            return pl_module.get_log_step()
        return trainer.global_step

    def log_images_to_tensorboard(self, trainer, log, split="train"):
        """Logs images to TensorBoard and saves them to disk."""
        log_step = self._get_log_step(trainer)
        for k, v in log.items():
            grid = torchvision.utils.make_grid(
                v, nrow=self.nrow, normalize=True, value_range=(-1, 1)
            )

            # Log to TensorBoard
            trainer.logger.experiment.add_image(
                "{}/{}".format(split, k), grid, global_step=log_step
            )

    @torch.no_grad()
    def on_sanity_check_end(self, trainer, pl_module):
        if self.sanity_check_log_images:
            batch = next(iter(trainer.val_dataloaders))
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(pl_module.device)
            if self.log_images_args is not None:
                log = pl_module.log_images(batch, **self.log_images_args)
            else:
                log = pl_module.log_images(batch)
            self.log_images_to_tensorboard(trainer, log, split='val')

    def plot_bar_graph(self, trainer, pl_module, split='train'):
        if not hasattr(pl_module, "concept_prior"):
            return
        fig, ax = plt.subplots()
        concept_prior = pl_module.concept_prior[:pl_module.num_concepts]
        ax.bar(range(pl_module.num_concepts),
               concept_prior.numpy(force=True),
               tick_label=[str(i) for i in range(pl_module.num_concepts)])
        ax.set_xlabel("Concept ID")
        ax.set_title("Concept Prior")

        trainer.logger.experiment.add_figure(
            "{}/concept_prior".format(split), fig, global_step=self._get_log_step(trainer))

        plt.close(fig)

    def plot_concept_weight(self, trainer, pl_module, split='train'):
        # Extract weights
        if not hasattr(pl_module, "gm_cluster_classifier"):
            return
        if not self.class_names:
            return
        weights = pl_module.gm_cluster_classifier.fc.weight.detach().cpu().numpy()

        # Create the matplotlib figure
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(weights, cmap='coolwarm', center=0,
                    yticklabels=self.class_names, ax=ax)
        ax.set_xlabel("Input Features")
        ax.set_ylabel("Classes")
        ax.set_title("Linear Layer Weight Heatmap")
        plt.tight_layout()

        # Log figure to TensorBoard
        trainer.logger.experiment.add_figure(
            "{}/concept weight heatmap".format(split), fig, global_step=self._get_log_step(trainer))

        plt.close(fig)

        return
