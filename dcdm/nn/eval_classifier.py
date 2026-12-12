import lightning as L
import torch
import torch.nn as nn
import torchvision.models as models
from torch.optim.lr_scheduler import LambdaLR

from dcdm.utils import instantiate_from_config

from .networks import ResNetClassifier


def _resolve_resnet18_weights(weights):
    if weights is None:
        return None
    if isinstance(weights, models.ResNet18_Weights):
        return weights
    if isinstance(weights, str):
        normalized = weights.upper()
        if normalized == "NONE":
            return None
        if hasattr(models.ResNet18_Weights, normalized):
            return getattr(models.ResNet18_Weights, normalized)
    raise ValueError(
        "weights must be None, a torchvision.models.ResNet18_Weights value, "
        f"or a valid enum name string. Got {weights!r}."
    )


class EvalClassifier(L.LightningModule):
    def __init__(
        self,
        num_classes,
        learning_rate=1.0e-4,
        weight_decay=1.0e-4,
        image_key="image",
        label_key="target",
        weights="DEFAULT",
        crop_size=224,
        dropout=0.0,
        freeze_backbone=False,
        label_smoothing=0.0,
        lr_scheduler_config=None,
        *args,
        **kwargs,
    ):
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}.")

        self.save_hyperparameters()

        self.num_classes = int(num_classes)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.image_key = image_key
        self.label_key = label_key
        self.lr_scheduler_config = lr_scheduler_config
        self.freeze_backbone = bool(freeze_backbone)

        # Reuse the existing ResNetClassifier backbone, but treat its output head as class logits.
        self.classifier = ResNetClassifier(
            num_concepts=self.num_classes,
            num_classes=self.num_classes,
            weights=None,
            crop_size=crop_size,
            dropout=dropout,
        )
        self._load_pretrained_backbone(weights)

        if self.freeze_backbone:
            for param in self.classifier.resnet.parameters():
                param.requires_grad = False
            self.classifier.resnet.eval()

        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def init_from_ckpt(self, path, ignore_keys=None):
        state_dict = torch.load(path, map_location="cpu")
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        ignore_keys = [] if ignore_keys is None else list(ignore_keys)
        keys = list(state_dict.keys())
        for key in keys:
            for ignore_key in ignore_keys:
                if key.startswith(ignore_key):
                    del state_dict[key]
                    break

        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        print(f"Restored EvalClassifier from {path}")
        if missing:
            print(f"Missing Keys: {missing}")
        if unexpected:
            print(f"Unexpected Keys: {unexpected}")

    def _load_pretrained_backbone(self, weights):
        resolved_weights = _resolve_resnet18_weights(weights)
        if resolved_weights is None:
            return

        pretrained_resnet = models.resnet18(weights=resolved_weights)
        backbone_state_dict = {
            key: value
            for key, value in pretrained_resnet.state_dict().items()
            if not key.startswith("fc.")
        }
        self.classifier.resnet.load_state_dict(backbone_state_dict, strict=False)

    def _get_input(self, batch):
        x = batch[self.image_key]
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.ndim != 4:
            raise ValueError(
                f"Expected `{self.image_key}` to be a 4D tensor, got shape {tuple(x.shape)}."
            )
        if x.shape[1] not in (1, 3) and x.shape[-1] in (1, 3):
            x = x.permute(0, 3, 1, 2)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if x.shape[1] != 3:
            raise ValueError(
                f"Expected 1 or 3 input channels for ResNet, got {x.shape[1]}."
            )
        return x.to(memory_format=torch.contiguous_format).float()

    def _get_target(self, batch):
        target = batch[self.label_key]
        if not torch.is_tensor(target):
            target = torch.as_tensor(target)
        return target.long().view(-1)

    def forward(self, x):
        _, logits = self.classifier(x)
        return logits

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.classifier.resnet.eval()
        return self

    def _shared_step(self, batch, stage):
        x = self._get_input(batch)
        target = self._get_target(batch)
        logits = self(x)
        loss = self.loss_fn(logits, target)
        accuracy = (logits.argmax(dim=-1) == target).float().mean()

        sync_dist = stage != "train"
        self.log(
            f"{stage}/loss",
            loss,
            prog_bar=(stage != "test"),
            on_step=(stage == "train"),
            on_epoch=True,
            sync_dist=sync_dist,
            batch_size=x.shape[0],
        )
        self.log(
            f"{stage}/acc",
            accuracy,
            prog_bar=(stage != "test"),
            on_step=(stage == "train"),
            on_epoch=True,
            sync_dist=sync_dist,
            batch_size=x.shape[0],
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, stage="train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, stage="val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, stage="test")

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x = self._get_input(batch)
        logits = self(x)
        probs = torch.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)
        output = {
            "logits": logits,
            "probs": probs,
            "preds": preds,
        }
        if self.label_key in batch:
            output["target"] = self._get_target(batch)
        return output

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        if self.lr_scheduler_config is None:
            return optimizer

        scheduler = instantiate_from_config(self.lr_scheduler_config)
        if not hasattr(scheduler, "schedule"):
            raise ValueError(
                "lr_scheduler_config must instantiate an object with a `schedule` method."
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": LambdaLR(optimizer, lr_lambda=scheduler.schedule),
                "interval": "step",
                "frequency": 1,
            },
        }
