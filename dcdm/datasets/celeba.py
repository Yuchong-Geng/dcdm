from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.datasets import CelebA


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
        return "valid"
    if normalized not in {"train", "valid", "test", "all"}:
        raise ValueError(f"Unsupported split: {split}")
    return normalized


def _resolve_torchvision_root(root):
    root_path = Path(root).expanduser()
    direct_celeba_root = root_path if root_path.name.lower() == "celeba" else root_path / "celeba"
    nested_celeba_root = root_path / "celeba"

    if (
        (direct_celeba_root / "img_align_celeba").is_dir()
        or (direct_celeba_root / "list_eval_partition.txt").is_file()
    ):
        return str(direct_celeba_root.parent)

    if (
        (nested_celeba_root / "img_align_celeba").is_dir()
        or (nested_celeba_root / "list_eval_partition.txt").is_file()
    ):
        return str(root_path)

    if root_path.name.lower() == "celeba":
        return str(root_path.parent)

    return str(root_path)


def _humanize_attribute_name(name):
    return name.replace("_", " ").replace("5 o Clock", "5 o'clock").lower()


def _build_binary_classes(target_key):
    humanized = _humanize_attribute_name(target_key)
    return [f"not {humanized}", humanized]


def _build_transform(image_size, resize_size=None):
    transform_ops = []
    normalized_image_size = _validate_spatial_size(image_size, "image_size")
    normalized_resize_size = _validate_spatial_size(
        image_size if resize_size is None else resize_size,
        "resize_size",
    )

    if normalized_resize_size is not None:
        transform_ops.append(transforms.Resize(normalized_resize_size))
    if normalized_image_size is not None:
        transform_ops.append(transforms.CenterCrop(normalized_image_size))
    transform_ops.append(transforms.ToTensor())
    return transforms.Compose(transform_ops)


class CelebADataModule(L.LightningDataModule):
    def __init__(
        self,
        root="data/celeba",
        batch_size=32,
        num_workers=4,
        val_num_workers=None,
        test_num_workers=None,
        target_key="Smiling",
        image_size=64,
        resize_size=None,
        include_metadata=True,
        download=False,
    ):
        super().__init__()
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_num_workers = num_workers if val_num_workers is None else val_num_workers
        self.test_num_workers = self.val_num_workers if test_num_workers is None else test_num_workers
        self.target_key = target_key
        self.image_size = image_size
        self.resize_size = resize_size
        self.include_metadata = include_metadata
        self.download = download

        self.classes = _build_binary_classes(target_key)
        self.class_names = list(self.classes)
        self.class_name = list(self.classes)
        self.num_classes = len(self.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}

        self.transform = _build_transform(
            image_size=self.image_size,
            resize_size=self.resize_size,
        )

    def prepare_data(self):
        CelebA(
            root=_resolve_torchvision_root(self.root),
            split="train",
            target_type="attr",
            download=self.download,
        )

    def setup(self, stage=None):
        if stage in (None, "fit", "validate"):
            self.train_dataset = CelebADataset(
                root=self.root,
                split="train",
                target_key=self.target_key,
                transform=self.transform,
                include_metadata=self.include_metadata,
                download=False,
            )
            self.val_dataset = CelebADataset(
                root=self.root,
                split="valid",
                target_key=self.target_key,
                transform=self.transform,
                include_metadata=self.include_metadata,
                download=False,
            )

        if stage in (None, "test"):
            self.test_dataset = CelebADataset(
                root=self.root,
                split="test",
                target_key=self.target_key,
                transform=self.transform,
                include_metadata=self.include_metadata,
                download=False,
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


class CelebADataset(Dataset):
    def __init__(
        self,
        root="data/celeba",
        split="train",
        target_key="Smiling",
        transform=None,
        include_metadata=True,
        download=False,
    ):
        self.root = root
        self.split = _normalize_split(split)
        self.target_key = target_key
        self.transform = transform if transform is not None else _build_transform(
            image_size=64,
        )
        self.include_metadata = include_metadata

        self.dataset = CelebA(
            root=_resolve_torchvision_root(root),
            split=self.split,
            target_type=["attr", "identity", "bbox", "landmarks"],
            transform=self.transform,
            download=download,
        )

        self.attr_names = list(self.dataset.attr_names)
        if self.target_key not in self.attr_names:
            raise ValueError(
                f"Unsupported target_key: {self.target_key}. "
                f"Expected one of {self.attr_names}."
            )
        self.target_attr_idx = self.attr_names.index(self.target_key)

        self.classes = _build_binary_classes(target_key)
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

        image = image.float().mul_(2.0).sub_(1.0)
        return image.permute(1, 2, 0)

    def __getitem__(self, index):
        image, target_tuple = self.dataset[index]
        attr, identity, bbox, landmarks = target_tuple

        target = int(attr[self.target_attr_idx])
        output = {
            "image": self._prepare_image(image),
            "target": target,
        }
        if not self.include_metadata:
            return output

        attr = np.asarray(attr, dtype=np.int64)
        bbox = np.asarray(bbox, dtype=np.int64)
        landmarks = np.asarray(landmarks, dtype=np.int64)

        output.update(
            {
                "index": int(index),
                "attr": attr,
                "identity": int(identity),
                "bbox": bbox,
                "landmarks": landmarks,
            }
        )

        for attr_name, attr_value in zip(self.attr_names, attr.tolist()):
            output[attr_name] = int(attr_value)

        return output
