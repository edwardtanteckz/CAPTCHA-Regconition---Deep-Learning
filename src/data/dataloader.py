import os
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import transforms

from .dataset import get_datasets
from .preprocess import Vocabulary


def _default_num_workers() -> int:
    """Fallback worker count when callers do not pass a per-process value.

    DDP launchers should pass a split count, such as the GPU sbatch
    SLURM_CPUS_PER_TASK / 2 - 1 value.
    """
    if torch.backends.mps.is_available():
        return 0

    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus is None:
        return 0

    try:
        cpus = int(slurm_cpus)
    except ValueError:
        return 0

    return max(0, cpus - 1)


def get_eval_loader(
    vocab: Vocabulary,
    split: str,
    batch_size: int,
    img_height: int,
    img_width: int,
    data_dir: Path | None = None,
    images_dir: Path | None = None,
    num_workers: int | None = None,
) -> DataLoader:
    """Return a single DataLoader for `split` ('val' or 'test'), without loading the train set."""
    from .dataset import CaptchaDataset, DATA_DIR as _DATA_DIR

    data_dir = Path(data_dir or _DATA_DIR)
    images_dir = Path(images_dir or data_dir / "images")

    csv_path = data_dir / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. "
            f"Run split_data.py with --test-split > 0 to generate test.csv."
        )

    image_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_height, img_width)),
        transforms.PILToTensor(),
    ])

    print(f"Loading {split} dataset ...")
    ds = CaptchaDataset(csv_path, images_dir, transform=image_transform, img_height=img_height, img_width=img_width, cache=False)
    print(f"  {split.capitalize()} samples: {len(ds)}")

    if num_workers is None:
        num_workers = _default_num_workers()
    pin_memory = torch.cuda.is_available() and not torch.backends.mps.is_available()

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate_batch, vocab=vocab),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def get_dataloaders(
    vocab: Vocabulary,
    batch_size: int,
    img_height: int,
    img_width: int,
    data_dir: Path | None = None,
    images_dir: Path | None = None,
    num_workers: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    cache_train: bool = True,
    cache_val: bool = True,
) -> tuple[DataLoader, DataLoader, DistributedSampler | None]:
    print("Building data pipeline ...")

    image_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_height, img_width)),
        transforms.PILToTensor(),
    ])

    train_ds, val_ds = get_datasets(
        data_dir=data_dir,
        images_dir=images_dir,
        train_transform=image_transform,
        val_transform=image_transform,
        img_height=img_height,
        img_width=img_width,
        cache_train=cache_train,
        cache_val=cache_val,
    )

    if num_workers is None:
        num_workers = _default_num_workers()
    pin_memory = torch.cuda.is_available() and not torch.backends.mps.is_available()
    persistent = num_workers > 0

    is_ddp = world_size > 1
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if is_ddp else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=partial(collate_batch, vocab=vocab),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate_batch, vocab=vocab),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    if rank == 0:
        print(f"  Train batches : {len(train_loader)}")
        print(f"  Val batches   : {len(val_loader)}")
        print(f"  Data workers  : {num_workers}")
        print("--> Data pipeline is built!")

    return train_loader, val_loader, train_sampler


def collate_batch(batch, vocab: Vocabulary):
    images, labels = zip(*batch)
    images = torch.stack(images).float().div(127.5).sub(1.0)
    encoded = [torch.tensor(vocab.encode(label)) for label in labels]
    label_lengths = torch.tensor([len(label) for label in encoded])
    labels_padded = torch.nn.utils.rnn.pad_sequence(
        encoded,
        batch_first=True,
        padding_value=vocab.blank_idx,
    )
    return images, labels_padded, label_lengths
