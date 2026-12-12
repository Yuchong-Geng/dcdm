import os
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import lightning as L
from torchvision.datasets import CIFAR10
import multiprocessing as mp
import ctypes
from transformers import FlavaProcessor, CLIPProcessor
from datasets import load_from_disk


class CIFAR10DataModule(L.LightningDataModule):
    def __init__(self, root='data/cifar10', batch_size=32, num_workers=4):
        """
        Lightning DataModule for CIFAR-10.

        :param root: Path to CIFAR-10 dataset
        :param batch_size: Batch size for DataLoader
        :param num_workers: Number of workers for DataLoader
        """
        super().__init__()
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.classes = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck',
        ]
        self.num_classes = len(self.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(
                0.5, 0.5, 0.5))  # Scale to [-1,1]
        ])

    def prepare_data(self):
        """Download CIFAR-10 dataset if needed."""
        load_from_disk(self.root)

    def setup(self, stage: str):
        """Setup datasets for different stages."""
        if stage == "fit":
            self.train_dataset = CIFAR10Dataset(
                self.root, train=True, transform=self.transform)
            self.val_dataset = CIFAR10Dataset(
                self.root, train=False, transform=self.transform)
        if stage == "test":
            self.test_dataset = CIFAR10Dataset(
                self.root, train=False, transform=self.transform)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=True,
                          pin_memory=True, persistent_workers=self.num_workers > 0)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=False,
                          pin_memory=True, persistent_workers=self.num_workers > 0)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=False,
                          pin_memory=True, persistent_workers=self.num_workers > 0)


class CIFAR10Dataset(Dataset):
    def __init__(self, root='data/cifar10', train=True, transform=None):
        """
        CIFAR-10 Dataset with preprocessing.

        :param root: Path to CIFAR-10 dataset
        :param train: Whether to load training or validation set
        :param transform: Transformations to apply
        """
        split = "train" if train else "test"
        self.dataset = load_from_disk(root)[split]
        self.transform = transform if transform is not None else transforms.ToTensor()
        self.classes = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck',
        ]
        self.num_classes = len(self.classes)
        self.class_names = list(self.classes)
        self.class_name = list(self.classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.classes)}


    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        item = self.dataset[i]

        if self.transform:
            image = self.transform(item['image'])

        image = image.permute((1, 2, 0))

        output = {"image": image,
                  "target": item['target'],
                  "caption": item['caption']}

        output['image_embedding'] = np.array(
            item['image_embedding'], dtype=np.float32)
        output['text_embedding'] = np.array(
            item['text_embedding'], dtype=np.float32)

        return output
