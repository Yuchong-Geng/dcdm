import torch
import torch.nn.functional as F
import lightning as L
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import FashionMNIST, MNIST


_MNIST_CLASS_NAMES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)

_FASHION_MNIST_CLASS_NAMES = (
    "t-shirt/top",
    "trouser",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle boot",
)


class MNISTDataModule(L.LightningDataModule):
    def __init__(
        self,
        root="data/mnist",
        batch_size=128,
        num_workers=4,
        image_size=32,
        include_metadata=False,
    ):
        super().__init__()
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.include_metadata = include_metadata

        self.classes = list(_MNIST_CLASS_NAMES)
        self.class_names = list(self.classes)
        self.class_name = list(self.classes)
        self.num_classes = len(self.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}

    def prepare_data(self):
        MNIST(root=self.root, train=True, download=True)
        MNIST(root=self.root, train=False, download=True)

    def setup(self, stage=None):
        if stage in (None, "fit"):
            self.train_dataset = MNISTDataset(
                root=self.root,
                train=True,
                image_size=self.image_size,
                include_metadata=self.include_metadata,
            )
            self.val_dataset = MNISTDataset(
                root=self.root,
                train=False,
                image_size=self.image_size,
                include_metadata=self.include_metadata,
            )

        if stage in (None, "test"):
            self.test_dataset = MNISTDataset(
                root=self.root,
                train=False,
                image_size=self.image_size,
                include_metadata=self.include_metadata,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )


class MNISTDataset(Dataset):
    def __init__(
        self,
        root="data/mnist",
        train=True,
        image_size=32,
        include_metadata=False,
    ):
        dataset = MNIST(root=root, train=train, download=False)
        self.include_metadata = include_metadata
        self.image_size = int(image_size)
        self.classes = list(_MNIST_CLASS_NAMES)
        self.class_names = list(self.classes)
        self.class_name = list(self.classes)
        self.num_classes = len(self.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}

        images = dataset.data.unsqueeze(1).float()
        if self.image_size == 32:
            images = F.pad(images, (2, 2, 2, 2), value=0.0)
        elif self.image_size != 28:
            images = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        images = images.div(127.5).sub_(1.0)
        self.images = images.permute(0, 2, 3, 1).contiguous()
        self.targets = dataset.targets.to(torch.long).contiguous()

    def __len__(self):
        return self.targets.shape[0]

    def __getitem__(self, index):
        target = int(self.targets[index])
        output = {
            "image": self.images[index],
            "target": target,
        }
        if self.include_metadata:
            output["index"] = int(index)
            output["caption"] = f"handwritten digit {_MNIST_CLASS_NAMES[target]}"
        return output


class FashionMNISTDataModule(L.LightningDataModule):
    def __init__(
        self,
        root="data/fashionmnist",
        batch_size=128,
        num_workers=4,
        image_size=32,
        include_metadata=False,
    ):
        super().__init__()
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.include_metadata = include_metadata

        self.classes = list(_FASHION_MNIST_CLASS_NAMES)
        self.class_names = list(self.classes)
        self.class_name = list(self.classes)
        self.num_classes = len(self.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}

    def prepare_data(self):
        FashionMNIST(root=self.root, train=True, download=True)
        FashionMNIST(root=self.root, train=False, download=True)

    def setup(self, stage=None):
        if stage in (None, "fit"):
            self.train_dataset = FashionMNISTDataset(
                root=self.root,
                train=True,
                image_size=self.image_size,
                include_metadata=self.include_metadata,
            )
            self.val_dataset = FashionMNISTDataset(
                root=self.root,
                train=False,
                image_size=self.image_size,
                include_metadata=self.include_metadata,
            )

        if stage in (None, "test"):
            self.test_dataset = FashionMNISTDataset(
                root=self.root,
                train=False,
                image_size=self.image_size,
                include_metadata=self.include_metadata,
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )


class FashionMNISTDataset(Dataset):
    def __init__(
        self,
        root="data/fashionmnist",
        train=True,
        image_size=32,
        include_metadata=False,
    ):
        dataset = FashionMNIST(root=root, train=train, download=False)
        self.include_metadata = include_metadata
        self.image_size = int(image_size)
        self.classes = list(_FASHION_MNIST_CLASS_NAMES)
        self.class_names = list(self.classes)
        self.class_name = list(self.classes)
        self.num_classes = len(self.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}

        images = dataset.data.unsqueeze(1).float()
        if self.image_size == 32:
            images = F.pad(images, (2, 2, 2, 2), value=0.0)
        elif self.image_size != 28:
            images = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        images = images.div(127.5).sub_(1.0)
        self.images = images.permute(0, 2, 3, 1).contiguous()
        self.targets = dataset.targets.to(torch.long).contiguous()

    def __len__(self):
        return self.targets.shape[0]

    def __getitem__(self, index):
        target = int(self.targets[index])
        output = {
            "image": self.images[index],
            "target": target,
        }
        if self.include_metadata:
            output["index"] = int(index)
            output["caption"] = f"fashion item {_FASHION_MNIST_CLASS_NAMES[target]}"
        return output
