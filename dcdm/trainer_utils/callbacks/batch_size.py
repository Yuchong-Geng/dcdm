from lightning.pytorch.callbacks import BatchSizeFinder
from lightning.pytorch.utilities.rank_zero import rank_zero_info
from math import ceil


class EffectiveBatchSizeFinder(BatchSizeFinder):
    def __init__(
        self,
        mode="power",
        steps_per_trial=3,
        init_val=2,
        max_trials=25,
        batch_arg_name="batch_size",
        margin=0.05,
        max_val=8192,
        target_effective_batch_size=128,
        base_learning_rate=None,
        base_effective_batch_size=None,
        scale_learning_rate=True,
        max_learning_rate=None,
        use_gradient_accumulation=True,
        scale_max_steps=False,
        base_max_steps=None,
    ):
        super().__init__(
            mode=mode,
            steps_per_trial=steps_per_trial,
            init_val=init_val,
            max_trials=max_trials,
            batch_arg_name=batch_arg_name,
            margin=margin,
            max_val=max_val,
        )
        self.target_effective_batch_size = int(target_effective_batch_size)
        self.base_learning_rate = base_learning_rate
        self.base_effective_batch_size = (
            int(base_effective_batch_size)
            if base_effective_batch_size is not None
            else self.target_effective_batch_size
        )
        self.scale_learning_rate = scale_learning_rate
        self.max_learning_rate = max_learning_rate
        self.use_gradient_accumulation = use_gradient_accumulation
        self.scale_max_steps = scale_max_steps
        self.base_max_steps = base_max_steps

    def scale_batch_size(self, trainer, pl_module):
        super().scale_batch_size(trainer, pl_module)
        if self.optimal_batch_size is None:
            return

        batch_size = int(self.optimal_batch_size)
        if self.use_gradient_accumulation:
            accumulate = max(
                1,
                int(round(self.target_effective_batch_size / batch_size)),
            )
        else:
            accumulate = 1
        effective_batch_size = batch_size * accumulate
        trainer.accumulate_grad_batches = accumulate

        message = (
            f"Using batch_size={batch_size}, accumulate_grad_batches={accumulate}, "
            f"effective_batch_size={effective_batch_size}."
        )

        if self.scale_learning_rate:
            base_lr = self.base_learning_rate
            if base_lr is None:
                base_lr = getattr(pl_module, "learning_rate", None)
            if base_lr is not None:
                lr = float(base_lr) * effective_batch_size / self.base_effective_batch_size
                if self.max_learning_rate is not None:
                    lr = min(lr, float(self.max_learning_rate))
                self._set_learning_rate(trainer, pl_module, lr)
                message += f" Scaled learning_rate to {lr:.2e}."

        if self.scale_max_steps:
            base_max_steps = self.base_max_steps
            if base_max_steps is None:
                base_max_steps = getattr(trainer, "max_steps", None)
            if base_max_steps is not None and int(base_max_steps) > 0:
                max_steps = max(
                    1,
                    int(ceil(int(base_max_steps) * self.base_effective_batch_size / effective_batch_size)),
                )
                self._set_max_steps(trainer, max_steps)
                message += f" Scaled max_steps to {max_steps}."

        rank_zero_info(message)

    @staticmethod
    def _set_learning_rate(trainer, pl_module, learning_rate):
        if hasattr(pl_module, "learning_rate"):
            pl_module.learning_rate = learning_rate
        if hasattr(pl_module, "hparams") and "learning_rate" in pl_module.hparams:
            pl_module.hparams["learning_rate"] = learning_rate
        for optimizer in getattr(trainer, "optimizers", []) or []:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

    @staticmethod
    def _set_max_steps(trainer, max_steps):
        trainer.fit_loop.epoch_loop.max_steps = max_steps
