"""
Download a random subset of the HuggingFace CAPTCHA training dataset.

Dataset: szili2011/captcha-ocr-dataset

Outputs:
    files mode:
        data/raw/train/images/    -- extracted CAPTCHA images
        data/raw/train/labels.csv -- cleaned metadata CSV

    webdataset mode:
        data/raw/train/shards/    -- .tar shard files
        data/raw/train/labels.csv -- cleaned metadata CSV

Usage:
    uv run python scripts/download_hf_data.py [--token YOUR_HF_TOKEN]
    uv run python scripts/download_hf_data.py --sample-pct 10
    uv run python scripts/download_hf_data.py --data-dir "$CAPTCHA_DATA_DIR"
    uv run python scripts/download_hf_data.py --output-format webdataset --samples-per-shard 5000

Notes:
- The source dataset stores all images inside a single samples.zip file, so the full zip
  must still be downloaded first.
- In webdataset mode, the script writes .tar shards directly from the zip archive without
  exploding the dataset into many tiny files on disk.
"""
import argparse
import csv
import io
import json
import os
import random
import tarfile
import zipfile
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download, login

DATASET_REPO = "szili2011/captcha-ocr-dataset"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "train"

COLUMNS_TO_DROP = {"width", "height", "cycle", "complexity", "generation_mode", "sample_number"}


def parse_args():
    parser = argparse.ArgumentParser(description="Download a random subset of the HuggingFace CAPTCHA dataset")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="HuggingFace API token")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("CAPTCHA_DATA_DIR", DATA_DIR)),
        help="Output directory for labels.csv and images/ or shards/.",
    )
    parser.add_argument(
        "--sample-pct",
        type=float,
        default=10.0,
        help="Percentage of the dataset to download/process locally (default: 10.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42)",
    )
    parser.add_argument(
        "--output-format",
        choices=("files", "webdataset"),
        default="files",
        help="How to store the sampled dataset locally (default: files)",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=5000,
        help="Number of samples per .tar shard in webdataset mode (default: 5000)",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded samples.zip after processing (default: delete it)",
    )
    return parser.parse_args()


def sanitize_stem(filepath: str) -> str:
    """
    Convert a metadata filepath like 'samples/KTQe/00001.png' into a shard-safe sample key.
    Example: 'KTQe_00001'
    """
    rel_path = Path(filepath)
    parts = rel_path.parts[1:] if rel_path.parts and rel_path.parts[0] == "samples" else rel_path.parts
    parent = parts[-2] if len(parts) >= 2 else "sample"
    stem = Path(parts[-1]).stem
    return f"{parent}_{stem}"


def metadata_rel_path(filepath: str) -> Path:
    rel_path = Path(filepath)
    if rel_path.parts and rel_path.parts[0] == "samples":
        rel_path = Path(*rel_path.parts[1:])
    return rel_path


def write_labels_csv(sampled_metadata, labels_path: Path):
    print(f"Writing {labels_path} ...")
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "text"])
        writer.writeheader()
        for row in sampled_metadata:
            rel_path = metadata_rel_path(row["filepath"])
            writer.writerow({
                "filename": rel_path.as_posix(),
                "text": row["text"],
            })


def process_as_files(zf: zipfile.ZipFile, sampled_metadata, images_dir: Path) -> int:
    print(f"Extracting selected files to {images_dir} ...")
    images_dir.mkdir(parents=True, exist_ok=True)
    extracted_count = 0
    zip_members = set(zf.namelist())

    for row in sampled_metadata:
        zip_member = row["filepath"]
        if zip_member not in zip_members:
            print(f"Warning: {zip_member} not found in zip, skipping.")
            continue

        rel_path = metadata_rel_path(zip_member)
        dest_path = images_dir / rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        with zf.open(zip_member) as src, open(dest_path, "wb") as dst:
            dst.write(src.read())

        extracted_count += 1

    return extracted_count


def _add_bytes_to_tar(tf: tarfile.TarFile, name: str, payload: bytes):
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))


def process_as_webdataset(zf: zipfile.ZipFile, sampled_metadata, shards_dir: Path, samples_per_shard: int) -> int:
    print(f"Writing WebDataset-style shards to {shards_dir} ...")
    shards_dir.mkdir(parents=True, exist_ok=True)
    written_count = 0

    current_shard_idx = -1
    current_tar = None

    def open_new_shard(shard_idx: int):
        shard_path = shards_dir / f"captcha-{shard_idx:05d}.tar"
        return tarfile.open(shard_path, "w")

    try:
        for i, row in enumerate(sampled_metadata):
            if i % samples_per_shard == 0:
                if current_tar is not None:
                    current_tar.close()
                current_shard_idx += 1
                current_tar = open_new_shard(current_shard_idx)

            zip_member = row["filepath"]
            try:
                with zf.open(zip_member) as src:
                    image_bytes = src.read()
            except KeyError:
                print(f"Warning: {zip_member} not found in zip, skipping.")
                continue

            sample_key = sanitize_stem(zip_member)
            ext = Path(zip_member).suffix.lower().lstrip(".") or "png"

            # image payload
            _add_bytes_to_tar(current_tar, f"{sample_key}.{ext}", image_bytes)

            # text label
            _add_bytes_to_tar(current_tar, f"{sample_key}.txt", row["text"].encode("utf-8"))

            # optional per-sample metadata
            sample_meta = {
                "filepath": row["filepath"],
                "text": row["text"],
                "length": row.get("length"),
                "complexity": row.get("complexity"),
                "generation_mode": row.get("generation_mode"),
                "sample_number": row.get("sample_number"),
                "width": row.get("width"),
                "height": row.get("height"),
                "cycle": row.get("cycle"),
            }
            _add_bytes_to_tar(
                current_tar,
                f"{sample_key}.json",
                json.dumps(sample_meta, ensure_ascii=False).encode("utf-8"),
            )

            written_count += 1
    finally:
        if current_tar is not None:
            current_tar.close()

    return written_count


def main():
    args = parse_args()
    data_dir = args.data_dir.expanduser()
    images_dir = data_dir / "images"
    shards_dir = data_dir / "shards"

    if not (0 < args.sample_pct <= 100):
        raise ValueError("--sample-pct must be between 0 and 100")
    if args.samples_per_shard <= 0:
        raise ValueError("--samples-per-shard must be a positive integer")

    if args.token:
        login(token=args.token)

    data_dir.mkdir(parents=True, exist_ok=True)

    # --- Download metadata ---
    print("Downloading metadata from dataset.csv ...")
    dataset_info = load_dataset(DATASET_REPO, data_files="dataset.csv")
    metadata = list(dataset_info["train"])
    total_samples = len(metadata)
    print(f"  {total_samples} samples found.")

    # --- Randomly sample X% ---
    random.seed(args.seed)
    sample_size = max(1, int(total_samples * args.sample_pct / 100.0))
    sampled_metadata = random.sample(metadata, sample_size)
    print(
        f"Selected {sample_size} / {total_samples} samples "
        f"({args.sample_pct:.2f}%) with seed={args.seed}."
    )

    # --- Download zip archive ---
    print("Downloading samples.zip (this may take a while) ...")
    zip_path = hf_hub_download(repo_id=DATASET_REPO, filename="samples.zip", repo_type="dataset")

    # --- Process zip ---
    with zipfile.ZipFile(zip_path, "r") as zf:
        if args.output_format == "files":
            processed_count = process_as_files(zf, sampled_metadata, images_dir)
        else:
            processed_count = process_as_webdataset(zf, sampled_metadata, shards_dir, args.samples_per_shard)

    # --- Write cleaned labels.csv ---
    labels_path = data_dir / "labels.csv"
    write_labels_csv(sampled_metadata, labels_path)

    if not args.keep_zip:
        print("Deleting downloaded zip to save space ...")
        os.remove(zip_path)

    print("\nDone.")
    print(f"  Stored samples : {processed_count}")
    print(f"  Output format  : {args.output_format}")
    if args.output_format == "files":
        print(f"  Images folder  : {images_dir}")
    else:
        print(f"  Shards folder  : {shards_dir}")
    print(f"  Labels file    : {labels_path}")


if __name__ == "__main__":
    main()