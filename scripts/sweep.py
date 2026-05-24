import argparse
import os
from pathlib import Path

import wandb

from src.config import Config
from scripts.train import build_and_train

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "train"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


def env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


def parse_args():
    parser = argparse.ArgumentParser(description="Run a W&B hyperparameter sweep trial.")
    parser.add_argument("--config", required=True, help="Base config YAML (backbone/decoder/pretrained are read from here)")
    parser.add_argument("--sweep-id", required=True, help="W&B sweep ID returned by `wandb sweep configs/sweeps/<name>.yaml`")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=env_path("CAPTCHA_DATA_DIR", DATA_DIR),
        help="Directory containing train.csv and images/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=env_path("CAPTCHA_OUTPUT_DIR", EXPERIMENTS_DIR),
        help="Directory where sweep checkpoints are written",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--count", type=int, default=20, help="Number of sweep trials to run")
    return parser.parse_args()


def main():
    args = parse_args()
    base_config_path = args.config
    data_dir = args.data_dir.expanduser()
    output_dir = args.output_dir.expanduser()

    def sweep_run():
        wandb.init()
        config = Config.from_yaml(base_config_path)
        model_prefix = config.train.run_name  # e.g. "resnet18_bilstm_pretrained" — capture before sweep overrides
        config.override(dict(wandb.config))   # patch YAML values with whatever the sweep sampled
        config.train.run_name = f"{model_prefix}_{wandb.run.name}"  # e.g. "resnet18_bilstm_pretrained_playful-waffle-42"
        build_and_train(config, data_dir, output_dir, num_workers=args.num_workers)

    wandb.agent(args.sweep_id, function=sweep_run, count=args.count)


if __name__ == "__main__":
    main()
