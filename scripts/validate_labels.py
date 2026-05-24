"""
Validate that labels.csv matches saved CAPTCHA data.

Supports either:
1. files mode:
   data_dir/
     labels.csv
     images/...

2. webdataset mode:
   data_dir/
     labels.csv
     shards/*.tar

Checks:
- every labels.csv row has a corresponding saved sample
- every saved sample has a corresponding labels.csv row
- optional text consistency check for shard .txt labels

Usage:
    python scripts/validate_captcha_dataset.py --data-dir data/raw/kaggle/train
    python scripts/validate_captcha_dataset.py --data-dir data/raw/huggingface/train
"""

import argparse
import csv
import io
import tarfile
from collections import defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Validate labels.csv against saved CAPTCHA data")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing labels.csv and either images/ or shards/",
    )
    parser.add_argument(
        "--check-shard-text",
        action="store_true",
        help="In shard mode, also verify that .txt contents match labels.csv text",
    )
    return parser.parse_args()


def load_labels(labels_path: Path):
    rows = []
    with open(labels_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"filename", "text"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"labels.csv missing required columns: {sorted(missing)}")

        for i, row in enumerate(reader, start=2):
            filename = (row.get("filename") or "").strip()
            text = row.get("text") or ""
            if not filename:
                raise ValueError(f"Empty filename at CSV line {i}")
            rows.append({"filename": filename, "text": text})
    return rows


def detect_mode(data_dir: Path):
    images_dir = data_dir / "images"
    shards_dir = data_dir / "shards"

    has_images = images_dir.exists() and images_dir.is_dir()
    has_shards = shards_dir.exists() and shards_dir.is_dir()

    if has_images and has_shards:
        raise ValueError(f"Both images/ and shards/ exist under {data_dir}; ambiguous dataset mode")
    if has_images:
        return "files"
    if has_shards:
        return "webdataset"
    raise ValueError(f"Neither images/ nor shards/ found under {data_dir}")


def validate_files_mode(data_dir: Path, labels_rows):
    images_dir = data_dir / "images"

    csv_paths = {row["filename"] for row in labels_rows}

    disk_paths = {
        p.relative_to(images_dir).as_posix()
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".png"
    }

    missing_on_disk = sorted(csv_paths - disk_paths)
    missing_in_csv = sorted(disk_paths - csv_paths)

    return {
        "mode": "files",
        "csv_count": len(csv_paths),
        "saved_count": len(disk_paths),
        "missing_on_disk": missing_on_disk,
        "missing_in_csv": missing_in_csv,
        "text_mismatches": [],
    }


def shard_key_from_csv_filename(filename: str) -> str:
    """
    For shard validation, infer the expected sample key from labels.csv filename.

    Examples:
      00179.png -> 00179
      subdir/00179.png -> subdir_00179

    This mirrors a common convention, but if your shard keys differ from filename stems,
    use the JSON metadata path-based fallback below instead.
    """
    p = Path(filename)
    parent_parts = [part for part in p.parent.parts if part not in ("", ".")]
    stem = p.stem
    return "_".join(parent_parts + [stem]) if parent_parts else stem


def validate_webdataset_mode(data_dir: Path, labels_rows, check_shard_text: bool):
    shards_dir = data_dir / "shards"
    shard_files = sorted(shards_dir.glob("*.tar"))

    if not shard_files:
        raise ValueError(f"No .tar shards found in {shards_dir}")

    csv_by_filename = {row["filename"]: row["text"] for row in labels_rows}
    csv_filenames = set(csv_by_filename.keys())

    found_filenames = set()
    text_mismatches = []

    for tar_path in shard_files:
        with tarfile.open(tar_path, "r") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            by_key = defaultdict(set)
            member_map = {}

            for m in members:
                name = Path(m.name).name
                suffix = Path(name).suffix.lower()
                stem = Path(name).stem
                by_key[stem].add(suffix)
                member_map[name] = m

            # Require at least .png for a saved sample
            for key, suffixes in by_key.items():
                if ".png" not in suffixes:
                    continue

                # Prefer reconstructing filename via json metadata if available
                reconstructed_filename = None
                json_name = f"{key}.json"
                if json_name in member_map:
                    extracted = tf.extractfile(member_map[json_name])
                    if extracted is not None:
                        import json
                        meta = json.load(io.TextIOWrapper(extracted, encoding="utf-8"))
                        reconstructed_filename = meta.get("filename")

                if reconstructed_filename is None:
                    # fallback assumption
                    reconstructed_filename = f"{key}.png"

                found_filenames.add(reconstructed_filename)

                if check_shard_text and reconstructed_filename in csv_by_filename:
                    txt_name = f"{key}.txt"
                    if txt_name in member_map:
                        extracted = tf.extractfile(member_map[txt_name])
                        if extracted is not None:
                            shard_text = extracted.read().decode("utf-8")
                            csv_text = csv_by_filename[reconstructed_filename]
                            if shard_text != csv_text:
                                text_mismatches.append(
                                    {
                                        "filename": reconstructed_filename,
                                        "csv_text": csv_text,
                                        "shard_text": shard_text,
                                        "tar": tar_path.name,
                                    }
                                )

    missing_in_shards = sorted(csv_filenames - found_filenames)
    missing_in_csv = sorted(found_filenames - csv_filenames)

    return {
        "mode": "webdataset",
        "csv_count": len(csv_filenames),
        "saved_count": len(found_filenames),
        "missing_on_disk": missing_in_shards,
        "missing_in_csv": missing_in_csv,
        "text_mismatches": text_mismatches,
    }


def main():
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    labels_path = data_dir / "labels.csv"

    if not labels_path.exists():
        raise FileNotFoundError(f"labels.csv not found: {labels_path}")

    labels_rows = load_labels(labels_path)
    mode = detect_mode(data_dir)

    if mode == "files":
        result = validate_files_mode(data_dir, labels_rows)
    else:
        result = validate_webdataset_mode(data_dir, labels_rows, args.check_shard_text)

    print(f"Validation mode      : {result['mode']}")
    print(f"CSV rows             : {result['csv_count']}")
    print(f"Saved samples        : {result['saved_count']}")
    print(f"Missing from saved   : {len(result['missing_on_disk'])}")
    print(f"Missing from CSV     : {len(result['missing_in_csv'])}")
    print(f"Text mismatches      : {len(result['text_mismatches'])}")

    if result["missing_on_disk"]:
        print("\nExamples missing from saved data:")
        for x in result["missing_on_disk"][:20]:
            print(f"  {x}")

    if result["missing_in_csv"]:
        print("\nExamples missing from CSV:")
        for x in result["missing_in_csv"][:20]:
            print(f"  {x}")

    if result["text_mismatches"]:
        print("\nExamples of text mismatches:")
        for x in result["text_mismatches"][:20]:
            print(
                f"  {x['filename']} | csv={x['csv_text']!r} | shard={x['shard_text']!r} | tar={x['tar']}"
            )

    ok = (
        not result["missing_on_disk"]
        and not result["missing_in_csv"]
        and not result["text_mismatches"]
    )

    if ok:
        print("\nPASS: labels.csv matches saved data.")
    else:
        print("\nFAIL: labels.csv does not fully match saved data.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()