import argparse

from torchvision.datasets import FashionMNIST


def main():
    parser = argparse.ArgumentParser(description="Download and verify the FashionMNIST dataset.")
    parser.add_argument("--root", default="data/fashionmnist", help="Target dataset root directory.")
    args = parser.parse_args()

    train_dataset = FashionMNIST(root=args.root, train=True, download=True)
    test_dataset = FashionMNIST(root=args.root, train=False, download=True)

    print(f"FashionMNIST train samples: {len(train_dataset)}")
    print(f"FashionMNIST test samples: {len(test_dataset)}")
    print(f"Train image shape: {tuple(train_dataset.data.shape)}")
    print(f"Test image shape: {tuple(test_dataset.data.shape)}")


if __name__ == "__main__":
    main()
