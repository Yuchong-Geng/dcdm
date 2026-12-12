from pathlib import Path

import lightning as L
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.datasets import LSUN


def _validate_spatial_size(size, field_name):
    if size is None:
        return None

    if isinstance(size, int):
        if size <= 0:
            raise ValueError(f"{field_name} must be positive, got {size}.")
        return size

    if isinstance(size, (list, tuple)) and len(size) == 2:
        normalized = tuple(int(value) for value in size)
        if any(value <= 0 for value in normalized):
            raise ValueError(f"{field_name} entries must be positive, got {size}.")
        return normalized

    raise ValueError(
        f"{field_name} must be an int, a length-2 sequence, or None, got {size}."
    )


def _normalize_split(split):
    normalized = split.lower()
    if normalized in {"val", "validation"}:
        return "val"
    if normalized not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    return normalized


def _resolve_lsun_root(root):
    root_path = Path(root).expanduser()
    candidates = (
        root_path,
        root_path / "lsun_church",
        root_path / "lsun_church_outdoor",
        root_path / "lsun",
    )

    for candidate in candidates:
        if (candidate / "church_outdoor_train_lmdb").exists() or (
            candidate / "church_outdoor_val_lmdb"
        ).exists():
            return str(candidate)

    return str(root_path)


def _build_transform(image_size, resize_size=None, random_crop=True):
    transform_ops = []
    normalized_image_size = _validate_spatial_size(image_size, "image_size")
    normalized_resize_size = _validate_spatial_size(
        image_size if resize_size is None else resize_size,
        "resize_size",
    )

    if normalized_resize_size is not None:
        transform_ops.append(transforms.Resize(normalized_resize_size))
    if normalized_image_size is not None:
        if random_crop:
            transform_ops.append(transforms.RandomCrop(normalized_image_size))
        else:
            transform_ops.append(transforms.CenterCrop(normalized_image_size))
    transform_ops.append(transforms.ToTensor())
    return transforms.Compose(transform_ops)


def _classes_for_split(split):
    if split == "train":
        return ["church_outdoor_train"]
    return ["church_outdoor_val"]


class LSUNChurchDataModule(L.LightningDataModule):
    def __init__(
        self,
        root="data/lsun_church",
        batch_size=32,
        num_workers=4,
        val_num_workers=None,
        test_num_workers=None,
        image_size=64,
        resize_size=None,
        random_crop=True,
        include_metadata=False,
    ):
        super().__init__()
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_num_workers = num_workers if val_num_workers is None else val_num_workers
        self.test_num_workers = self.val_num_workers if test_num_workers is None else test_num_workers
        self.image_size = image_size
        self.resize_size = resize_size
        self.random_crop = random_crop
        self.include_metadata = include_metadata

        self.classes = ["church_outdoor"]
        self.class_names = list(self.classes)
        self.class_name = list(self.classes)
        self.num_classes = len(self.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}

    def setup(self, stage=None):
        train_transform = _build_transform(
            image_size=self.image_size,
            resize_size=self.resize_size,
            random_crop=self.random_crop,
        )
        eval_transform = _build_transform(
            image_size=self.image_size,
            resize_size=self.resize_size,
            random_crop=False,
        )

        if stage in (None, "fit", "validate"):
            self.train_dataset = LSUNChurchDataset(
                root=self.root,
                split="train",
                transform=train_transform,
                include_metadata=self.include_metadata,
            )
            self.val_dataset = LSUNChurchDataset(
                root=self.root,
                split="val",
                transform=eval_transform,
                include_metadata=self.include_metadata,
            )

        if stage in (None, "test"):
            self.test_dataset = LSUNChurchDataset(
                root=self.root,
                split="test",
                transform=eval_transform,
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
            num_workers=self.val_num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=self.val_num_workers > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.test_num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=self.test_num_workers > 0,
        )


class LSUNChurchDataset(Dataset):
    def __init__(
        self,
        root="data/lsun_church",
        split="train",
        transform=None,
        include_metadata=False,
    ):
        self.root = root
        self.split = _normalize_split(split)
        self.transform = transform if transform is not None else _build_transform(
            image_size=64,
            resize_size=None,
            random_crop=self.split == "train",
        )
        self.include_metadata = include_metadata
        self.dataset = LSUN(
            root=_resolve_lsun_root(root),
            classes=_classes_for_split(self.split),
            transform=self.transform,
        )

        self.classes = ["church_outdoor"]
        self.class_names = list(self.classes)
        self.class_name = list(self.classes)
        self.num_classes = len(self.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}

    def __len__(self):
        return len(self.dataset)

    def _prepare_image(self, image):
        if not torch.is_tensor(image):
            image = transforms.ToTensor()(image)

        if image.ndim == 2:
            image = image.unsqueeze(0)
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)

        image = image.float().mul_(2.0).sub_(1.0)
        return image.permute(1, 2, 0)

    def __getitem__(self, index):
        image, target = self.dataset[index]
        output = {
            "image": self._prepare_image(image),
            "target": int(target),
        }
        if not self.include_metadata:
            return output

        output.update(
            {
                "index": int(index),
                "split": self.split,
            }
        )
        return output
