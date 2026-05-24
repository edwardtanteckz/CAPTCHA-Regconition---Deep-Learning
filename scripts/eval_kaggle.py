import argparse
import os
from pathlib import Path

import torch
import wandb

from src.config import Config
from src.data.dataset import CaptchaDataset
from src.data.dataloader import collate_batch
from src.data.preprocess import Vocabulary
from src.evaluation.evaluate import evaluate
from src.models import build_model
from torch.utils.data import DataLoader
from torchvision import transforms
from functools import partial

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


def env_int(name: str) -> int | None:
    value = os.environ.get(name)
    return int(value) if value else None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model on the Kaggle cross-domain CAPTCHA dataset."
    )
    parser.add_argument("--config", required=True, help="Path to model config YAML")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--run-name", type=str, default=None, help="W&B run name to log Kaggle results under. Defaults to config train.run_name.")
    parser.add_argument(
        "--kaggle-data-dir",
        type=Path,
        required=True,
        help="Path to downloaded Kaggle split dir containing labels.csv and images/ (e.g. data/raw/kaggle/test).",
    )
    parser.add_argument(
        "--hf-data-dir",
        type=Path,
        default=env_path("CAPTCHA_DATA_DIR", PROJECT_ROOT / "data" / "raw" / "train"),
        help="HuggingFace data dir containing train.csv — used to build the vocabulary.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=env_int("CAPTCHA_NUM_WORKERS"),
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override config batch size.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = Config.from_yaml(args.config)
    if args.run_name:
        config.override({"train.run_name": args.run_name})

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    hf_data_dir    = args.hf_data_dir.expanduser()
    kaggle_data_dir = args.kaggle_data_dir.expanduser()

    # Vocab from HF training data — must match what the model was trained on
    vocab = Vocabulary.from_csv(hf_data_dir / "train.csv")

    img_height = config.data.img_height
    img_width  = config.data.img_width
    batch_size = args.batch_size or config.data.batch_size

    image_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_height, img_width)),
        transforms.PILToTensor(),
    ])

    labels_csv  = kaggle_data_dir / "labels.csv"
    images_dir  = kaggle_data_dir / "images"

    print(f"Loading Kaggle eval set from {kaggle_data_dir} ...")
    ds = CaptchaDataset(labels_csv, images_dir, transform=image_transform,
                        img_height=img_height, img_width=img_width, cache=False)
    print(f"  Kaggle samples: {len(ds)}")

    num_workers = args.num_workers if args.num_workers is not None else 0
    pin_memory  = torch.cuda.is_available() and not torch.backends.mps.is_available()

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate_batch, vocab=vocab),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    checkpoint = args.checkpoint.expanduser()
    model = build_model(config, vocab_size=len(vocab))
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model.to(device)
    print(f"Loaded checkpoint: {checkpoint}")

    print(f"\nEvaluating on Kaggle cross-domain set ({len(ds)} samples) ...")
    metrics = evaluate(model, loader, vocab, device)

    print(f"\nKaggle cross-domain results:")
    print(f"  Char accuracy : {metrics['char_accuracy']:.2%}")
    print(f"  Seq accuracy  : {metrics['seq_accuracy']:.2%}")

    if os.environ.get("WANDB_API_KEY"):
        wandb.init(project="captcha-recognition", name=config.train.run_name, resume="allow")
        wandb.summary["kaggle_char_accuracy"] = metrics["char_accuracy"]
        wandb.summary["kaggle_seq_accuracy"]  = metrics["seq_accuracy"]
        wandb.finish()
        print(f"Logged to W&B run: {config.train.run_name}")
