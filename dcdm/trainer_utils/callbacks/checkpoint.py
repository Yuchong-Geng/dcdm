import torch
from lightning.pytorch.callbacks import ModelCheckpoint


class BatchStepCheckpoint(ModelCheckpoint):
    def _monitor_candidates(self, trainer):
        monitor_candidates = super()._monitor_candidates(trainer)
        pl_module = trainer.lightning_module
        if pl_module is not None and hasattr(pl_module, "get_log_step"):
            monitor_candidates["step"] = torch.tensor(pl_module.get_log_step(), dtype=torch.long)
        return monitor_candidates
