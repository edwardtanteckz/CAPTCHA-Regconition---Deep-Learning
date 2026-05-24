import argparse
import os
from pathlib import Path

import torch.distributed as dist

from src.config import Config
from src.data.dataloader import get_dataloaders
from src.data.preprocess import Vocabulary
from src.models import build_model
from src.training.trainer import train

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "train"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


def env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


def env_int(name: str) -> int | None:
    value = os.environ.get(name)
    return int(value) if value else None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=env_path("CAPTCHA_DATA_DIR", DATA_DIR),
        help="Directory containing train.csv, val.csv, and images/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=env_path("CAPTCHA_OUTPUT_DIR", EXPERIMENTS_DIR),
        help="Directory where experiment checkpoints are written.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=env_int("CAPTCHA_NUM_WORKERS"),
        help=(
            "DataLoader workers per process. GPU sbatch passes "
            "SLURM_CPUS_PER_TASK / 2 - 1 via CAPTCHA_NUM_WORKERS; if unset, "
            "the loader uses SLURM_CPUS_PER_TASK - 1 on Slurm."
        ),
    )
    parser.add_argument("--val-split", type=float, default=0.05, help="Validation fraction used when splitting data (for W&B tracking only).")
    parser.add_argument("--test-split", type=float, default=0.0, help="Test fraction used when splitting data (for W&B tracking only).")
    parser.add_argument("--run-name", type=str, default=None, help="Override config train.run_name (useful for Phase 2 W&B tracking).")
    return parser.parse_args()


def build_and_train(config, data_dir: Path, output_dir: Path, num_workers=None, val_split: float = 0.05, test_split: float = 0.0):
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    vocab = Vocabulary.from_csv(data_dir / "train.csv")
    train_loader, val_loader, train_sampler = get_dataloaders(
        vocab,
        batch_size=config.data.batch_size,
        img_height=config.data.img_height,
        img_width=config.data.img_width,
        data_dir=data_dir,
        num_workers=num_workers,
        rank=rank,
        world_size=world_size,
    )

    model = build_model(config, vocab_size=len(vocab))
    return train(
        model,
        train_loader,
        val_loader,
        run_name=config.train.run_name,
        epochs=config.train.epochs,
        patience=config.train.patience,
        lr=getattr(config.train, "lr", 0.001),
        output_dir=output_dir,
        train_sampler=train_sampler,
        config=config,
        val_split=val_split,
        test_split=test_split,
        vocab=vocab,
    )


if __name__ == "__main__":
    args = parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_ddp = local_rank != -1
    if is_ddp:
        dist.init_process_group(backend="nccl")

    config = Config.from_yaml(args.config)
    if args.run_name:
        config.override({"train.run_name": args.run_name})
    build_and_train(
        config,
        args.data_dir.expanduser(),
        args.output_dir.expanduser(),
        num_workers=args.num_workers,
        val_split=args.val_split,
        test_split=args.test_split,
    )

    if is_ddp:
        dist.destroy_process_group()
