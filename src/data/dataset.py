import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGES_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "train" / "images"
DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "train"


class CaptchaDataset(Dataset):
    def __init__(self, csv_path: Path, images_dir: Path = IMAGES_DIR, transform=None, img_height=50, img_width=200, cache=True):
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.samples = []

        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                relpath = row.get("relpath") or row.get("filename")
                self.samples.append((relpath, row["text"]))

        if cache:
            n = len(self.samples)
            print(f"  Pre-caching {n} images into RAM …", flush=True)
            self.images = torch.empty((n, 1, img_height, img_width), dtype=torch.uint8)
            for i, (relpath, _) in enumerate(self.samples):
                img = Image.open(images_dir / relpath)
                self.images[i] = self.transform(img) if self.transform else torch.zeros(1, img_height, img_width, dtype=torch.uint8)
                if (i + 1) % 10000 == 0:
                    print(f"    {i+1}/{n} cached …", flush=True)
            print(f"  Cache ready — {self.images.nbytes / 1e9:.2f} GB in RAM", flush=True)
        else:
            self.images = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        if self.images is not None:
            return self.images[idx], self.samples[idx][1]
        relpath, label = self.samples[idx]
        img = Image.open(self.images_dir / relpath)
        image = self.transform(img) if self.transform else img
        return image, label


def get_datasets(
    data_dir: Path | None = DATA_DIR,
    images_dir: Path | None = None,
    train_transform=None,
    val_transform=None,
    img_height=50,
    img_width=200,
    cache_train=True,
    cache_val=True,
):
    data_dir = Path(data_dir or DATA_DIR)
    images_dir = Path(images_dir or data_dir / "images")

    print("Loading train dataset ...")
    train_ds = CaptchaDataset(data_dir / "train.csv", images_dir, transform=train_transform, img_height=img_height, img_width=img_width, cache=cache_train)
    print(f"  Train samples: {len(train_ds)}")

    print("Loading val dataset ...")
    val_ds = CaptchaDataset(data_dir / "val.csv", images_dir, transform=val_transform, img_height=img_height, img_width=img_width, cache=cache_val)
    print(f"  Val samples  : {len(val_ds)}")

    return train_ds, val_ds
