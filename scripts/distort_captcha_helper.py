#!/usr/bin/env python3
"""
distort_captcha_dataset.py

Ready-to-run pipeline for generating controlled distortions for a CAPTCHA OCR dataset.

Supports both input layouts:
1) Extracted files on disk:
   data/raw/train/
   ├── images/
   │   ├── KTQe/00001.png
   │   └── ...
   └── labels.csv

2) WebDataset-style tar shards:
   data/raw/train/
   ├── shards/
   │   ├── captcha-00000.tar
   │   └── ...
   └── labels.csv

It can also export either as regular files or as WebDataset-style shards.
"""

import argparse
import csv
import io
import json
import random
import tarfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm


DISTORTION_PRESETS = {
    "mild": {
        "gaussian_noise_sigma": 8.0,
        "elastic_alpha": 8.0,
        "elastic_sigma": 3.0,
        "perspective_scale": 0.03,
        "num_lines": 2,
        "num_dots": 30,
        "line_thickness": 1,
        "num_patches": 1,
        "max_patch_width_ratio": 0.06,
        "max_patch_height_ratio": 0.20,
        "blur_radius": 0.3,
        "max_rotation_angle": 5.0,
    },
    "medium": {
        "gaussian_noise_sigma": 15.0,
        "elastic_alpha": 18.0,
        "elastic_sigma": 5.0,
        "perspective_scale": 0.06,
        "num_lines": 4,
        "num_dots": 80,
        "line_thickness": 1,
        "num_patches": 2,
        "max_patch_width_ratio": 0.10,
        "max_patch_height_ratio": 0.35,
        "blur_radius": 0.7,
        "max_rotation_angle": 10.0,
    },
    "hard": {
        "gaussian_noise_sigma": 25.0,
        "elastic_alpha": 28.0,
        "elastic_sigma": 6.0,
        "perspective_scale": 0.10,
        "num_lines": 7,
        "num_dots": 160,
        "line_thickness": 2,
        "num_patches": 3,
        "max_patch_width_ratio": 0.14,
        "max_patch_height_ratio": 0.50,
        "blur_radius": 1.2,
        "max_rotation_angle": 15.0,
    },
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate controlled distortions for a CAPTCHA OCR dataset."
    )
    parser.add_argument(
        "--mode",
        choices=["preview", "export"],
        required=True,
        help="preview: show distorted samples; export: save a distorted dataset to disk",
    )
    parser.add_argument(
        "--labels-csv",
        type=str,
        required=True,
        help="Path to labels.csv",
    )
    parser.add_argument(
        "--input-format",
        choices=["auto", "files", "webdataset"],
        default="auto",
        help="Input dataset layout (default: auto)",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=None,
        help="Path to images directory for file-based input",
    )
    parser.add_argument(
        "--shards-dir",
        type=str,
        default=None,
        help="Path to .tar shard directory for WebDataset-style input",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for export mode",
    )
    parser.add_argument(
        "--output-format",
        choices=["files", "webdataset"],
        default="files",
        help="Export format for export mode (default: files)",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=5000,
        help="Number of samples per .tar shard in webdataset export mode (default: 5000)",
    )
    parser.add_argument(
        "--severity",
        choices=list(DISTORTION_PRESETS.keys()),
        default="medium",
        help="Distortion severity preset",
    )
    parser.add_argument(
        "--copies-per-image",
        type=int,
        default=1,
        help="Number of distorted copies to export per clean image (export mode only)",
    )
    parser.add_argument(
        "--num-preview",
        type=int,
        default=6,
        help="Number of random samples to preview (preview mode only)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--keep-rgb",
        action="store_true",
        help="Keep images in RGB instead of converting to grayscale",
    )

    parser.add_argument("--p-noise", type=float, default=0.8, help="Probability of Gaussian noise")
    parser.add_argument("--p-elastic", type=float, default=0.7, help="Probability of elastic warp")
    parser.add_argument("--p-perspective", type=float, default=0.5, help="Probability of perspective warp")
    parser.add_argument("--p-clutter", type=float, default=0.8, help="Probability of background clutter")
    parser.add_argument("--p-occlusion", type=float, default=0.5, help="Probability of occlusion")
    parser.add_argument("--p-blur", type=float, default=0.4, help="Probability of blur")
    parser.add_argument("--p-rotation", type=float, default=0.6, help="Probability of rotation")

    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def pil_to_np(img: Image.Image) -> np.ndarray:
    return np.array(img)


def np_to_pil(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def add_gaussian_noise(img: Image.Image, sigma: float = 15.0) -> Image.Image:
    arr = pil_to_np(img).astype(np.float32)
    noise = np.random.normal(0, sigma, arr.shape)
    noisy = arr + noise
    return np_to_pil(noisy)


def add_background_clutter(
    img: Image.Image,
    num_lines: int = 5,
    num_dots: int = 100,
    line_thickness: int = 1
) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size

    def random_fill():
        if out.mode == "RGB":
            val = random.randint(100, 220)
            return (val, val, val)
        return random.randint(100, 220)

    for _ in range(num_lines):
        x1, y1 = random.randint(0, w - 1), random.randint(0, h - 1)
        x2, y2 = random.randint(0, w - 1), random.randint(0, h - 1)
        draw.line((x1, y1, x2, y2), fill=random_fill(), width=line_thickness)

    for _ in range(num_dots):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        draw.point((x, y), fill=random_fill())

    return out


def add_occlusion(
    img: Image.Image,
    num_patches: int = 2,
    max_patch_width_ratio: float = 0.12,
    max_patch_height_ratio: float = 0.5
) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size

    def random_fill():
        if out.mode == "RGB":
            val = random.randint(120, 255)
            return (val, val, val)
        return random.randint(120, 255)

    for _ in range(num_patches):
        max_pw = max(6, int(w * max_patch_width_ratio))
        max_ph = max(6, int(h * max_patch_height_ratio))
        pw = random.randint(5, max_pw)
        ph = random.randint(5, max_ph)
        x1 = random.randint(0, max(0, w - pw))
        y1 = random.randint(0, max(0, h - ph))
        x2 = x1 + pw
        y2 = y1 + ph
        draw.rectangle([x1, y1, x2, y2], fill=random_fill())

    return out


def elastic_warp(
    img: Image.Image,
    alpha: float = 20.0,
    sigma: float = 5.0,
    border_mode: int = cv2.BORDER_REFLECT
) -> Image.Image:
    arr = pil_to_np(img)

    if arr.ndim == 2:
        h, w = arr.shape
    else:
        h, w = arr.shape[:2]

    dx = cv2.GaussianBlur(
        (np.random.rand(h, w).astype(np.float32) * 2 - 1),
        ksize=(0, 0),
        sigmaX=sigma
    ) * alpha

    dy = cv2.GaussianBlur(
        (np.random.rand(h, w).astype(np.float32) * 2 - 1),
        ksize=(0, 0),
        sigmaX=sigma
    ) * alpha

    x, y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)

    warped = cv2.remap(
        arr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=border_mode
    )

    return np_to_pil(warped)


def perspective_warp(img: Image.Image, distortion_scale: float = 0.08) -> Image.Image:
    arr = pil_to_np(img)
    h, w = arr.shape[:2]

    margin_x = max(1, int(w * distortion_scale))
    margin_y = max(1, int(h * distortion_scale))

    src = np.float32([
        [0, 0],
        [w - 1, 0],
        [0, h - 1],
        [w - 1, h - 1]
    ])

    dst = np.float32([
        [random.randint(0, margin_x), random.randint(0, margin_y)],
        [w - 1 - random.randint(0, margin_x), random.randint(0, margin_y)],
        [random.randint(0, margin_x), h - 1 - random.randint(0, margin_y)],
        [w - 1 - random.randint(0, margin_x), h - 1 - random.randint(0, margin_y)]
    ])

    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        arr,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )
    return np_to_pil(warped)


def slight_blur(img: Image.Image, radius: float = 1.0) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def rotate_image(img: Image.Image, max_angle: float = 10.0) -> Image.Image:
    angle = random.uniform(-max_angle, max_angle)
    fill = (255, 255, 255) if img.mode == "RGB" else 255
    return img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=fill)


def filename_to_sample_key(filename: str) -> str:
    rel = Path(filename)
    parent = rel.parent.name if rel.parent.name else "sample"
    return f"{parent}_{rel.stem}"


class FileSampleReader:
    def __init__(self, images_dir: Path):
        self.images_dir = images_dir
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")

    def load_image(self, filename: str) -> Image.Image:
        img_path = self.images_dir / filename
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        with Image.open(img_path) as img:
            return img.copy()


class WebDatasetSampleReader:
    def __init__(self, shards_dir: Path):
        self.shards_dir = shards_dir
        if not self.shards_dir.exists():
            raise FileNotFoundError(f"Shards directory not found: {self.shards_dir}")
        self.index = self._build_index()

    def _build_index(self):
        index = {}
        shard_paths = sorted(self.shards_dir.glob("*.tar"))
        if not shard_paths:
            raise FileNotFoundError(f"No .tar shards found in: {self.shards_dir}")

        print(f"Indexing {len(shard_paths)} shard(s) from {self.shards_dir} ...")
        for shard_path in tqdm(shard_paths, desc="Indexing shards"):
            with tarfile.open(shard_path, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    suffix = Path(member.name).suffix.lower()
                    if suffix not in IMAGE_EXTS:
                        continue
                    key = Path(member.name).stem
                    index[key] = (shard_path, member.name)
        return index

    def load_image(self, filename: str) -> Image.Image:
        sample_key = filename_to_sample_key(filename)
        if sample_key not in self.index:
            raise FileNotFoundError(f"Sample key not found in shards: {sample_key} (from {filename})")
        shard_path, member_name = self.index[sample_key]
        with tarfile.open(shard_path, "r") as tf:
            extracted = tf.extractfile(member_name)
            if extracted is None:
                raise FileNotFoundError(f"Could not extract {member_name} from {shard_path}")
            image_bytes = extracted.read()
        with Image.open(io.BytesIO(image_bytes)) as img:
            return img.copy()


class CaptchaDistorter:
    def __init__(
        self,
        severity: str = "medium",
        keep_rgb: bool = False,
        p_noise: float = 0.8,
        p_elastic: float = 0.7,
        p_perspective: float = 0.5,
        p_clutter: float = 0.8,
        p_occlusion: float = 0.5,
        p_blur: float = 0.4,
        p_rotation: float = 0.6,
    ):
        if severity not in DISTORTION_PRESETS:
            raise ValueError(f"Unknown severity: {severity}")

        self.cfg = DISTORTION_PRESETS[severity]
        self.keep_rgb = keep_rgb
        self.p_noise = p_noise
        self.p_elastic = p_elastic
        self.p_perspective = p_perspective
        self.p_clutter = p_clutter
        self.p_occlusion = p_occlusion
        self.p_blur = p_blur
        self.p_rotation = p_rotation

    def __call__(self, img: Image.Image) -> Image.Image:
        out = img.convert("RGB" if self.keep_rgb else "L")

        if random.random() < self.p_rotation:
            out = rotate_image(out, max_angle=self.cfg["max_rotation_angle"])

        if random.random() < self.p_perspective:
            out = perspective_warp(out, distortion_scale=self.cfg["perspective_scale"])

        if random.random() < self.p_elastic:
            out = elastic_warp(
                out,
                alpha=self.cfg["elastic_alpha"],
                sigma=self.cfg["elastic_sigma"]
            )

        if random.random() < self.p_noise:
            out = add_gaussian_noise(out, sigma=self.cfg["gaussian_noise_sigma"])

        if random.random() < self.p_clutter:
            out = add_background_clutter(
                out,
                num_lines=self.cfg["num_lines"],
                num_dots=self.cfg["num_dots"],
                line_thickness=self.cfg["line_thickness"]
            )

        if random.random() < self.p_occlusion:
            out = add_occlusion(
                out,
                num_patches=self.cfg["num_patches"],
                max_patch_width_ratio=self.cfg["max_patch_width_ratio"],
                max_patch_height_ratio=self.cfg["max_patch_height_ratio"]
            )

        if random.random() < self.p_blur:
            out = slight_blur(out, radius=self.cfg["blur_radius"])

        return out


def load_labels(labels_csv: Path) -> pd.DataFrame:
    if not labels_csv.exists():
        raise FileNotFoundError(f"labels.csv not found: {labels_csv}")

    df = pd.read_csv(labels_csv)
    # Accept "relpath" as an alias for "filename" (produced by split_data.py)
    if "filename" not in df.columns and "relpath" in df.columns:
        df = df.rename(columns={"relpath": "filename"})
    required_cols = {"filename", "text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"labels.csv is missing columns: {missing}")

    return df


def resolve_reader(input_format: str, labels_csv: Path, images_dir: Path | None, shards_dir: Path | None):
    if input_format == "files":
        if images_dir is None:
            raise ValueError("--images-dir is required when --input-format files")
        return FileSampleReader(images_dir)

    if input_format == "webdataset":
        if shards_dir is None:
            raise ValueError("--shards-dir is required when --input-format webdataset")
        return WebDatasetSampleReader(shards_dir)

    # auto mode
    if shards_dir is not None and shards_dir.exists():
        return WebDatasetSampleReader(shards_dir)
    if images_dir is not None and images_dir.exists():
        return FileSampleReader(images_dir)

    base_dir = labels_csv.parent
    auto_shards = base_dir / "shards"
    auto_images = base_dir / "images"
    if auto_shards.exists():
        return WebDatasetSampleReader(auto_shards)
    if auto_images.exists():
        return FileSampleReader(auto_images)

    raise FileNotFoundError(
        "Could not auto-detect input dataset layout. Provide --images-dir for files or --shards-dir for webdataset."
    )


def preview_distortions(
    labels_csv: Path,
    reader,
    severity: str,
    num_preview: int,
    keep_rgb: bool,
    p_noise: float,
    p_elastic: float,
    p_perspective: float,
    p_clutter: float,
    p_occlusion: float,
    p_blur: float,
    p_rotation: float,
):
    df = load_labels(labels_csv)
    n = min(num_preview, len(df))
    sample_df = df.sample(n=n, random_state=42)

    distorter = CaptchaDistorter(
        severity=severity,
        keep_rgb=keep_rgb,
        p_noise=p_noise,
        p_elastic=p_elastic,
        p_perspective=p_perspective,
        p_clutter=p_clutter,
        p_occlusion=p_occlusion,
        p_blur=p_blur,
        p_rotation=p_rotation,
    )

    plt.figure(figsize=(14, 2.8 * n))

    for i, (_, row) in enumerate(sample_df.iterrows(), start=1):
        clean = reader.load_image(row["filename"]).convert("RGB" if keep_rgb else "L")
        distorted = distorter(clean)

        cmap = None if keep_rgb else "gray"

        plt.subplot(n, 2, 2 * i - 1)
        plt.imshow(clean, cmap=cmap)
        plt.title(f"Clean: {row['text']}")
        plt.axis("off")

        plt.subplot(n, 2, 2 * i)
        plt.imshow(distorted, cmap=cmap)
        plt.title(f"Distorted ({severity}): {row['text']}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def _save_image_to_bytes(img: Image.Image, suffix: str) -> bytes:
    fmt = suffix.lower().lstrip(".")
    fmt = "JPEG" if fmt == "jpg" else fmt.upper()
    if fmt not in {"PNG", "JPEG", "BMP", "WEBP"}:
        fmt = "PNG"
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _add_bytes_to_tar(tf: tarfile.TarFile, name: str, payload: bytes):
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))


def export_distorted_dataset(
    labels_csv: Path,
    reader,
    output_dir: Path,
    output_format: str,
    samples_per_shard: int,
    severity: str,
    copies_per_image: int,
    keep_rgb: bool,
    p_noise: float,
    p_elastic: float,
    p_perspective: float,
    p_clutter: float,
    p_occlusion: float,
    p_blur: float,
    p_rotation: float,
):
    df = load_labels(labels_csv)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_labels_path = output_dir / "labels.csv"

    distorter = CaptchaDistorter(
        severity=severity,
        keep_rgb=keep_rgb,
        p_noise=p_noise,
        p_elastic=p_elastic,
        p_perspective=p_perspective,
        p_clutter=p_clutter,
        p_occlusion=p_occlusion,
        p_blur=p_blur,
        p_rotation=p_rotation,
    )

    print(f"Exporting distorted dataset to: {output_dir}")
    print(f"Severity: {severity}")
    print(f"Copies per image: {copies_per_image}")
    print(f"Color mode: {'RGB' if keep_rgb else 'grayscale'}")
    print(f"Output format: {output_format}")

    rows_written = 0

    with open(out_labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["relpath", "text"])
        writer.writeheader()

        if output_format == "files":
            out_images_dir = output_dir / "images"
            out_images_dir.mkdir(parents=True, exist_ok=True)

            for _, row in tqdm(df.iterrows(), total=len(df), desc="Distorting"):
                clean = reader.load_image(row["filename"]).convert("RGB" if keep_rgb else "L")
                label = row["text"]
                original_rel = Path(row["filename"])
                stem = original_rel.stem
                suffix = original_rel.suffix or ".png"
                parent = original_rel.parent

                for copy_idx in range(copies_per_image):
                    distorted = distorter(clean)
                    out_subdir = out_images_dir / parent
                    out_subdir.mkdir(parents=True, exist_ok=True)

                    out_name = f"{stem}_dist{copy_idx}{suffix}"
                    rel_name = (parent / out_name).as_posix()
                    out_path = out_images_dir / rel_name

                    distorted.save(out_path)
                    writer.writerow({"relpath": rel_name, "text": label})
                    rows_written += 1

            print(f"Images saved to: {out_images_dir}")

        else:
            if samples_per_shard <= 0:
                raise ValueError("--samples-per-shard must be positive for webdataset export")

            out_shards_dir = output_dir / "shards"
            out_shards_dir.mkdir(parents=True, exist_ok=True)

            current_shard_idx = -1
            current_tar = None

            def open_new_shard(shard_idx: int):
                shard_path = out_shards_dir / f"distorted-{shard_idx:05d}.tar"
                return tarfile.open(shard_path, "w")

            try:
                sample_counter = 0
                for _, row in tqdm(df.iterrows(), total=len(df), desc="Distorting"):
                    clean = reader.load_image(row["filename"]).convert("RGB" if keep_rgb else "L")
                    label = row["text"]
                    original_rel = Path(row["filename"])
                    stem = original_rel.stem
                    suffix = original_rel.suffix or ".png"
                    parent = original_rel.parent

                    for copy_idx in range(copies_per_image):
                        if sample_counter % samples_per_shard == 0:
                            if current_tar is not None:
                                current_tar.close()
                            current_shard_idx += 1
                            current_tar = open_new_shard(current_shard_idx)

                        distorted = distorter(clean)
                        out_name = f"{stem}_dist{copy_idx}{suffix}"
                        rel_name = (parent / out_name).as_posix()
                        sample_key = filename_to_sample_key(rel_name)

                        image_bytes = _save_image_to_bytes(distorted, suffix)
                        _add_bytes_to_tar(current_tar, f"{sample_key}{suffix}", image_bytes)
                        _add_bytes_to_tar(current_tar, f"{sample_key}.txt", label.encode("utf-8"))
                        _add_bytes_to_tar(
                            current_tar,
                            f"{sample_key}.json",
                            json.dumps({"filename": rel_name, "text": label}, ensure_ascii=False).encode("utf-8"),
                        )

                        writer.writerow({"relpath": rel_name, "text": label})
                        rows_written += 1
                        sample_counter += 1
            finally:
                if current_tar is not None:
                    current_tar.close()

            print(f"Shards saved to: {out_shards_dir}")

    print("\nDone.")
    print(f"Labels saved to: {out_labels_path}")
    print(f"Total distorted samples written: {rows_written}")


def main():
    args = parse_args()
    set_seed(args.seed)

    labels_csv = Path(args.labels_csv)
    images_dir = Path(args.images_dir) if args.images_dir else None
    shards_dir = Path(args.shards_dir) if args.shards_dir else None
    print(args.images_dir, args.shards_dir, labels_csv)
    reader = resolve_reader(args.input_format, labels_csv, images_dir, shards_dir)

    if args.mode == "preview":
        preview_distortions(
            labels_csv=labels_csv,
            reader=reader,
            severity=args.severity,
            num_preview=args.num_preview,
            keep_rgb=args.keep_rgb,
            p_noise=args.p_noise,
            p_elastic=args.p_elastic,
            p_perspective=args.p_perspective,
            p_clutter=args.p_clutter,
            p_occlusion=args.p_occlusion,
            p_blur=args.p_blur,
            p_rotation=args.p_rotation,
        )

    elif args.mode == "export":
        if args.output_dir is None:
            raise ValueError("--output-dir is required in export mode")

        export_distorted_dataset(
            labels_csv=labels_csv,
            reader=reader,
            output_dir=Path(args.output_dir),
            output_format=args.output_format,
            samples_per_shard=args.samples_per_shard,
            severity=args.severity,
            copies_per_image=args.copies_per_image,
            keep_rgb=args.keep_rgb,
            p_noise=args.p_noise,
            p_elastic=args.p_elastic,
            p_perspective=args.p_perspective,
            p_clutter=args.p_clutter,
            p_occlusion=args.p_occlusion,
            p_blur=args.p_blur,
            p_rotation=args.p_rotation,
        )


if __name__ == "__main__":
    main()
