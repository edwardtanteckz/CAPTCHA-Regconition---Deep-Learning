import argparse
import os
from pathlib import Path

import torch
import wandb

from src.config import Config
from src.data.dataloader import get_eval_loader
from src.data.preprocess import Vocabulary
from src.evaluation.evaluate import evaluate
from src.models import build_model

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
        help="Directory containing train.csv, val.csv, test.csv (optional), and images/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=env_path("CAPTCHA_OUTPUT_DIR", EXPERIMENTS_DIR),
        help="Directory containing experiment checkpoints.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional explicit checkpoint path. Defaults to output-dir/run_name/best_model.pt.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=env_int("CAPTCHA_NUM_WORKERS"),
        help=(
            "DataLoader workers. Defaults to CAPTCHA_NUM_WORKERS; if unset, "
            "the loader uses SLURM_CPUS_PER_TASK - 1 on Slurm."
        ),
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Which split to evaluate on. Use 'test' for final held-out evaluation (requires test.csv).",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Override config train.run_name (for Phase 2 checkpoint lookup and W&B logging).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = Config.from_yaml(args.config)
    if args.run_name:
        config.override({"train.run_name": args.run_name})

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    data_dir = args.data_dir.expanduser()
    output_dir = args.output_dir.expanduser()

    vocab = Vocabulary.from_csv(data_dir / "train.csv")
    eval_loader = get_eval_loader(
        vocab,
        split=args.split,
        batch_size=config.data.batch_size,
        img_height=config.data.img_height,
        img_width=config.data.img_width,
        data_dir=data_dir,
        num_workers=args.num_workers,
    )

    checkpoint = args.checkpoint.expanduser() if args.checkpoint else output_dir / config.train.run_name / "best_model.pt"
    model = build_model(config, vocab_size=len(vocab))
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model.to(device)

    print(f"Loaded checkpoint: {checkpoint}")
    print(f"\nEvaluating on {args.split} set ...")
    metrics = evaluate(model, eval_loader, vocab, device, config)
    print(f"\nFinal metrics ({len(eval_loader.dataset)} samples):")

    print(f"  Char accuracy : {metrics['char_accuracy']:.2%}")
    print(f"  Seq accuracy  : {metrics['seq_accuracy']:.2%}")

    if os.environ.get("WANDB_API_KEY"):
        wandb.init(project="captcha-recognition", name=config.train.run_name, resume="allow")
        wandb.summary[f"{args.split}_char_accuracy"] = metrics["char_accuracy"]
        wandb.summary[f"{args.split}_seq_accuracy"] = metrics["seq_accuracy"]
        wandb.finish()
