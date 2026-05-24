"""
NOTE:
- Requires Kaggle API auth to first be configured:
1. Obtain API token from Kaggle.com -> Account -> Create New API Token 
2. Run $env:KAGGLE_API_TOKEN="your_token" in Powershell or export KAGGLE_API_TOKEN="your_token" in Bash
3. You need to re-run the command line everytime powershell or bash is restarted, or add it to your profile script for persistence.

Kaggle dataset that we are using (username/datasetname): redzapdos123/huge-captcha-dataset 

Download a CAPTCHA dataset from Kaggle and store it in a standardized format
similar to the existing Hugging Face downloader.

Expected Kaggle zip structure:
    train/*.png or *.jpg
    val/*.png or *.jpg
    test/*.png or *.jpg

Ground truth text is inferred from each image filename stem (.png or .jpg):
    train/abc123.png  -> text = "abc123"
    train/abc123.jpg  -> text = "abc123"

Outputs:
    files mode:
        data/raw/train/images/    -- extracted CAPTCHA images
        data/raw/train/labels.csv -- metadata CSV
        data/raw/val/images/
        data/raw/val/labels.csv
        data/raw/test/images/
        data/raw/test/labels.csv

    webdataset mode:
        data/raw/train/shards/    -- .tar shard files
        data/raw/train/labels.csv
        data/raw/val/shards/
        data/raw/val/labels.csv
        data/raw/test/shards/
        data/raw/test/labels.csv

Usage:
    python scripts/download_kaggle_data.py --kaggle-dataset username/datasetname
    python scripts/download_kaggle_data.py --kaggle-dataset username/datasetname --output-format webdataset
    python scripts/download_kaggle_data.py --kaggle-dataset username/datasetname --sample-pct 10
    python scripts/download_kaggle_data.py --kaggle-dataset username/datasetname --split train val

Notes:
- Assumes the downloaded archive contains train/, val/, and test/ folders
  with .png or .jpg files directly inside or in nested subfolders.
"""

import argparse
import csv
import io
import json
import random
import re
import tarfile
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

VALID_SPLITS = ("train", "val", "test")

def parse_args():
    parser = argparse.ArgumentParser(
        description="Download a Kaggle CAPTCHA dataset and store it as files or WebDataset shards"
    )
    parser.add_argument(
        "--kaggle-dataset",
        required=True,
        help="Kaggle dataset identifier, e.g. username/datasetname",
    )
    parser.add_argument(
        "--output-format",
        choices=("files", "webdataset"),
        default="webdataset",
        help="How to store the dataset locally (default: webdataset)",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=5000,
        help="Number of samples per .tar shard in webdataset mode (default: 5000)",
    )
    parser.add_argument(
        "--sample-pct",
        type=float,
        default=100.0,
        help="Percentage of each split to keep (default: 100.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42)",
    )
    parser.add_argument(
        "--split",
        nargs="+",
        choices=VALID_SPLITS,
        default=list(VALID_SPLITS),
        help="Which splits to process (default: train val test)",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=None,
        help="Directory for the downloaded Kaggle zip. Defaults to data-root.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded Kaggle zip after processing",
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "raw" / "kaggle",
        help="Root directory where train/ val/ test folders will be written.",
    )
    return parser.parse_args()


def sanitize_name(text: str) -> str:
    """
    Make a shard-safe key component.
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    cleaned = cleaned.strip("._-")
    return cleaned or "sample"


def sample_key_for_member(split: str, member_path: str) -> str:
    """
    Generate a unique shard-safe sample key from split + relative file path.
    """
    rel = Path(member_path)
    stem = rel.stem
    parent_parts = [sanitize_name(p) for p in rel.parent.parts if p not in ("", ".")]
    prefix = "_".join(parent_parts) if parent_parts else split
    return f"{sanitize_name(prefix)}_{sanitize_name(stem)}"


def infer_text_from_filename(member_path: str) -> str:
    """
    Use the PNG filename stem as the captcha ground truth.
    """
    return Path(member_path).stem


def is_image_in_split(zip_member: str, split: str) -> bool:
    p = Path(zip_member)
    if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        return False

    parts = [part.lower() for part in p.parts]
    return split in parts


def relative_path_within_split(zip_member: str) -> Path:
    p = Path(zip_member)
    parts = list(p.parts)
    lower_parts = [part.lower() for part in parts]

    for split_name in ("train", "val", "test"):
        if split_name in lower_parts:
            idx = lower_parts.index(split_name)
            return Path(*parts[idx + 1:])

    raise ValueError(f"Could not locate split folder in path: {zip_member}")


def collect_split_metadata(zf: zipfile.ZipFile, split: str):
    metadata = []
    for member in zf.namelist():
        if not is_image_in_split(member, split):
            continue

        rel_path = relative_path_within_split(member)
        text = infer_text_from_filename(member)

        metadata.append(
            {
                "zip_member": member,
                "split": split,
                "filename": rel_path.as_posix(),
                "text": text,
                "source_filename": Path(member).name,
                "sample_key": sample_key_for_member(split, member),
            }
        )
    return metadata


def maybe_sample(metadata, sample_pct: float, seed: int):
    if not metadata:
        return metadata
    if not (0 < sample_pct <= 100):
        raise ValueError("--sample-pct must be between 0 and 100")

    if sample_pct == 100.0:
        return metadata

    rng = random.Random(seed)
    sample_size = max(1, int(len(metadata) * sample_pct / 100.0))
    return rng.sample(metadata, sample_size)


def write_labels_csv(rows, labels_path: Path):
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "text", "split", "source_filename", "sample_key"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "filename": row["filename"],
                    "text": row["text"],
                    "split": row["split"],
                    "source_filename": row["source_filename"],
                    "sample_key": row["sample_key"],
                }
            )


def process_as_files(zf: zipfile.ZipFile, rows, images_dir: Path) -> int:
    images_dir.mkdir(parents=True, exist_ok=True)
    processed = 0

    for row in rows:
        dest_path = images_dir / row["filename"]
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        with zf.open(row["zip_member"]) as src, open(dest_path, "wb") as dst:
            dst.write(src.read())

        processed += 1

    return processed


def _add_bytes_to_tar(tf: tarfile.TarFile, name: str, payload: bytes):
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))


def process_as_webdataset(zf: zipfile.ZipFile, rows, shards_dir: Path, samples_per_shard: int) -> int:
    if samples_per_shard <= 0:
        raise ValueError("--samples-per-shard must be a positive integer")

    shards_dir.mkdir(parents=True, exist_ok=True)
    processed = 0
    current_shard_idx = -1
    current_tar = None

    def open_new_shard(shard_idx: int):
        shard_path = shards_dir / f"captcha-{shard_idx:05d}.tar"
        return tarfile.open(shard_path, "w")

    try:
        for i, row in enumerate(rows):
            if i % samples_per_shard == 0:
                if current_tar is not None:
                    current_tar.close()
                current_shard_idx += 1
                current_tar = open_new_shard(current_shard_idx)

            with zf.open(row["zip_member"]) as src:
                image_bytes = src.read()

            sample_key = row["sample_key"]

            # image
            suffix = Path(row["source_filename"]).suffix.lower() or ".png"
            _add_bytes_to_tar(current_tar, f"{sample_key}{suffix}", image_bytes)

            # text label
            _add_bytes_to_tar(current_tar, f"{sample_key}.txt", row["text"].encode("utf-8"))

            # metadata
            sample_meta = {
                "zip_member": row["zip_member"],
                "filename": row["filename"],
                "split": row["split"],
                "text": row["text"],
                "source_filename": row["source_filename"],
                "sample_key": row["sample_key"],
            }
            _add_bytes_to_tar(
                current_tar,
                f"{sample_key}.json",
                json.dumps(sample_meta, ensure_ascii=False).encode("utf-8"),
            )

            processed += 1
    finally:
        if current_tar is not None:
            current_tar.close()

    return processed


def download_kaggle_zip(dataset: str, download_dir: Path) -> Path:
    download_dir.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()

    before = {p.name for p in download_dir.glob("*.zip")}
    api.dataset_download_files(dataset=dataset, path=str(download_dir), unzip=False, quiet=False)
    after = list(download_dir.glob("*.zip"))

    new_files = [p for p in after if p.name not in before]
    if len(new_files) == 1:
        return new_files[0]
    if len(after) == 1:
        return after[0]

    # Fall back to most recently modified zip.
    if not after:
        raise FileNotFoundError("No zip file was downloaded by Kaggle API.")
    return max(after, key=lambda p: p.stat().st_mtime)


def main():
    args = parse_args()

    data_root = args.data_root.expanduser()
    data_root.mkdir(parents=True, exist_ok=True)

    download_dir = args.download_dir.expanduser() if args.download_dir else data_root

    print(f"Downloading Kaggle dataset: {args.kaggle_dataset}")
    zip_path = download_kaggle_zip(args.kaggle_dataset, download_dir)

    random.seed(args.seed)

    with zipfile.ZipFile(zip_path, "r") as zf:
        available_members = zf.namelist()
        print(f"Archive contains {len(available_members)} total members.")

        for split in args.split:
            split_rows = collect_split_metadata(zf, split)
            print(f"\n[{split}] Found {len(split_rows)} PNG files.")

            if not split_rows:
                print(f"[{split}] No matching files found, skipping.")
                continue

            split_rows = maybe_sample(split_rows, args.sample_pct, args.seed)
            print(f"[{split}] Keeping {len(split_rows)} samples after sampling.")

            split_dir = data_root / split
            labels_path = split_dir / "labels.csv"

            if args.output_format == "files":
                images_dir = split_dir / "images"
                processed = process_as_files(zf, split_rows, images_dir)
                print(f"[{split}] Extracted {processed} images to {images_dir}")
            else:
                shards_dir = split_dir / "shards"
                processed = process_as_webdataset(
                    zf, split_rows, shards_dir, args.samples_per_shard
                )
                print(f"[{split}] Wrote {processed} samples into shards at {shards_dir}")

            write_labels_csv(split_rows, labels_path)
            print(f"[{split}] Wrote labels CSV to {labels_path}")

    if not args.keep_zip:
        print(f"\nDeleting downloaded zip: {zip_path}")
        zip_path.unlink(missing_ok=True)

    print("\nDone.")


if __name__ == "__main__":
    main()