import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class ResNetClassifier(nn.Module):
    def __init__(self, num_concepts=10, num_classes=10,
                 weights='IMAGENET1K_V1', crop_size=224, dropout=0, **kwargs):
        """
        ResNet-based concept classifier.

        Args:
            num_concepts (int): Number of concepts (one logit per concept).
            num_classes (int): Number of class labels (kept for compat with
                the original ResNet-classifier signature).
            weights (str): pretrained weights selector.
            crop_size (int): Crop size for input images.
            dropout (float): Dropout probability before the concept layer.
        """
        super(ResNetClassifier, self).__init__()

        self.resnet = models.resnet18()
        in_features = self.resnet.fc.in_features

        self.resnet.fc = nn.Identity()

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)

        self.concept_layer = nn.Linear(
            in_features, num_concepts)
        self.num_concepts = num_concepts
        self.num_classes = num_classes

        self.softmax = nn.Softmax(dim=1)

        self.transform = transforms.Compose([
            # Scale from [-1,1] → [0,1]
            transforms.Lambda(lambda x: (x + 1.0) / 2.0),
            transforms.Resize(256),
            transforms.CenterCrop(crop_size),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[
                                 0.229, 0.224, 0.225])
        ])

    def forward(self, x, **kwargs):
        """
        Forward pass through ResNet and softmax.

        Args:
            x (Tensor): Input image tensor (preprocessed ImageNet format).

        Returns:
            log_prob (Tensor): Softmax probabilities of concept assignments.
            concept_logits (Tensor): Raw logits of concept assignments.
        """
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = self.transform(x)
        features = self.resnet(x)
        features = self.dropout(features)
        
        concept_logits = self.concept_layer(features)
        log_prob = self.softmax(concept_logits)
        return log_prob, concept_logits


######################################################################
# Schedulers

class BaseScheduler:
    def __init__(self, model, **kwargs):
        """
        Base class for schedulers.
        Args:
            model: The model instance to bind.
        """
        self.model = model
        self.last_step = 0

    def step(self):
        """
        Perform a step of the scheduler.
        Must be implemented in child classes.
        """
        raise NotImplementedError("step() must be implemented in child classes.")

    def state_dict(self):
        return {'last_step': self.last_step}

    def load_state_dict(self, state_dict):
        self.last_step = state_dict.get('last_step', 0)


class LinearAttributeScheduler(BaseScheduler):
    def __init__(self, model, attr_name='', start_value=0, end_value=1, total_steps=50000):
        super().__init__(model)
        self.start_value = start_value
        self.end_value = end_value
        self.total_steps = total_steps
        self.attr_name = attr_name
        if not self.attr_name:
            raise ValueError("attr_name must be set for LinearAttributeScheduler")
        # Initialize model's scheduled attribute
        self._set_attr_value(self.start_value)

    def step(self):
        self.last_step += 1
        progress = min(self.last_step / self.total_steps, 1.0)
        new_value = self.start_value + (self.end_value - self.start_value) * progress
        self._set_attr_value(new_value)

    def _set_attr_value(self, value):
        obj, attr = self._resolve_attr(self.model, self.attr_name)
        setattr(obj, attr, value)

    @staticmethod
    def _resolve_attr(obj, attr_path):
        parts = attr_path.split(".")
        for part in parts[:-1]:
            obj = getattr(obj, part)
        return obj, parts[-1]

