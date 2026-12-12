import warnings

import torch
from lightning.pytorch.cli import LightningCLI

import dcdm.nn  # noqa: F401
import dcdm.datasets  # noqa: F401


warnings.filterwarnings("ignore", category=UserWarning, module="PIL.TiffImagePlugin")


def main():
    torch.set_float32_matmul_precision("high")
    LightningCLI()


if __name__ == "__main__":
    main()
