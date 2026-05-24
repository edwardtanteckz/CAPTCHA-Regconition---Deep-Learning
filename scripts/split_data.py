import argparse
import csv
import os
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "train"
VAL_SPLIT = 0.05
SEED = 42


def env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


def parse_args():
    parser = argparse.ArgumentParser(description="Split CAPTCHA image files into train/val/test CSVs")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=env_path("CAPTCHA_DATA_DIR", DATA_DIR),
        help="Directory containing images/ and receiving train.csv/val.csv (and test.csv if --test-split > 0).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Directory of label subfolders. Defaults to data-dir/images.",
    )
    parser.add_argument("--val-split", type=float, default=VAL_SPLIT, help="Validation fraction.")
    parser.add_argument("--test-split", type=float, default=0.0, help="Test fraction. 0 skips test.csv (default).")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    return parser.parse_args()


def collect_samples(images_dir: Path) -> list[tuple[str, str]]:
    samples = []
    for label_dir in sorted(images_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        for img_path in label_dir.iterdir():
            if img_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                samples.append((f"{label}/{img_path.name}", label))
    return samples


def write_csv(path: Path, samples: list[tuple[str, str]]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["relpath", "text"])
        writer.writeheader()
        for relpath, label in samples:
            writer.writerow({"relpath": relpath, "text": label})


def main():
    args = parse_args()
    data_dir = args.data_dir.expanduser()
    images_dir = args.images_dir.expanduser() if args.images_dir else data_dir / "images"

    if not (0 < args.val_split < 1):
        raise ValueError("--val-split must be between 0 and 1")
    if not (0 <= args.test_split < 1):
        raise ValueError("--test-split must be between 0 and 1")
    if args.val_split + args.test_split >= 1:
        raise ValueError("--val-split + --test-split must be less than 1")

    train_split = 1.0 - args.val_split - args.test_split
    print("\n" + "="*45)
    if args.test_split > 0:
        print(f"Dataset Split Mode : 3-way (Train/Val/Test)")
        print(f"Split Ratios       : Train ({train_split:.2f}) | Val ({args.val_split:.2f}) | Test ({args.test_split:.2f})")
    else:
        print(f"Dataset Split Mode : 2-way (Train/Val)")
        print(f"Split Ratios       : Train ({train_split:.2f}) | Val ({args.val_split:.2f})")
    print("="*45 + "\n")

    print("Collecting samples ...")
    samples = collect_samples(images_dir)
    print(f"  {len(samples)} total samples found.")

    rng = random.Random(args.seed)
    rng.shuffle(samples)

    n = len(samples)
    n_val = int(n * args.val_split)
    n_test = int(n * args.test_split)
    n_train = n - n_val - n_test

    train_samples = samples[:n_train]
    val_samples = samples[n_train:n_train + n_val]
    test_samples = samples[n_train + n_val:]

    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Writing train.csv ({len(train_samples)} samples) ...")
    write_csv(data_dir / "train.csv", train_samples)

    print(f"Writing val.csv ({len(val_samples)} samples) ...")
    write_csv(data_dir / "val.csv", val_samples)

    if test_samples:
        print(f"Writing test.csv ({len(test_samples)} samples) ...")
        write_csv(data_dir / "test.csv", test_samples)
        print(f"\nDone. Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}")
    else:
        print(f"\nDone. Train: {len(train_samples)}, Val: {len(val_samples)}")


if __name__ == "__main__":
    main()
