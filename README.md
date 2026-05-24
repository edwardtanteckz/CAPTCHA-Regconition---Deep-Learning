# CAPTCHA-Recognition

## Setup

1. Setup uv dependencies
```
uv sync
```

2. Get a HuggingFace token with read access [here](https://huggingface.co/settings/tokens)

3. Add your HuggingFace token to `.env`

```
HF_TOKEN=hf_your_token_here
```

4. Get a weights and biases API key [here](https://wandb.ai/settings#apikeys)

5. Add your weights and biases key to `.env`
```
WANDB_API_KEY=your_token_here
```

Load it before downloading:

```
set -a
source .env
set +a
```

4. Install HuggingFace dataset
```
uv run python scripts/download_hf_data.py --output-format files
uv run python -m scripts.download_kaggle_data --kaggle-dataset redzapdos123/huge-captcha-dataset --data-root data/raw --output-format files --split test --seed 42
```
Dataset will be extracted into `data/raw/train/images`, `labels.csv`

5. Split the data into a training set (95%) and a validation set (5%)
```
uv run python -m scripts.split_data --val-split 0.1 --test-split 0.1
```
Creates `train.csv` and `val.csv`.

6. Create Augmentation Data
```
uv run python -m scripts.distort_captcha_helper --mode export --input-format "files" --labels-csv data/raw/train/train.csv --images-dir data/raw/train/images --output-dir data/raw/train/images_aug_medium --severity "medium" --seed 42 
```


## Run Preprocessing pipeline

```
uv run python -m src.data.dataset
uv run python -m src.data.preprocess
uv run python -m src.data.dataloader
```

## Training pipeline

```

uv run python -m scripts.eval_kaggle --config configs/custom_cnn_bilstm.yaml --checkpoint experiments/custom_cnn_bilstm_p2_medium/best_model.pt --run-name custom_cnn_bilstm_p2_medium --kaggle-data-dir data/raw/test --hf-data-dir data/raw/train/images_aug_medium --num-workers 2

uv run python -m scripts.train --config configs/resnet18_bilstm.yaml --data-dir data/raw/train/images_aug_medium --num-workers 2 --run-name resnet18_bilstm_p2_medium --val-split 0.1 --test-split 0.1
uv run python -m scripts.predict --config configs/resnet18_bilstm.yaml --data-dir data/raw/train/images_aug_medium --output-dir experiments --num-workers 2 --split "test" --run-name resnet18_bilstm_p2_medium --checkpoint experiments/resnet18_bilstm_p2_medium/best_model.pt
uv run python -m scripts.eval_kaggle --config configs/resnet18_bilstm.yaml --checkpoint experiments/resnet18_bilstm_p2_medium/best_model.pt --run-name resnet18_bilstm_p2_medium --kaggle-data-dir data/raw/test --hf-data-dir data/raw/train/images_aug_medium --num-workers 2

uv run python -m scripts.train --config configs/custom_cnn_bilstm.yaml --data-dir data/raw/train/images_aug_medium --num-workers 2 --run-name custom_cnn_bilstm_p2_medium --val-split 0.1 --test-split 0.1
```

## W&B Hyperparameter Sweeps

Bayesian hyperparameter search using W&B Sweeps. Results appear in the same `captcha-recognition` W&B project alongside standard training runs.

## If you're running on PACE cluster or locally, follow step 1 and step 2:
**Step 1 — create a sweep** (once per model family):
```bash
# For bilstm decoder models (resnet18_bilstm, resnet18_bilstm_pretrained, custom_cnn_bilstm)
wandb sweep configs/sweeps/sweep_bilstm.yaml --project captcha-recognition

# For multihead decoder models (resnet18_multihead, resnet18_multihead_pretrained, custom_cnn_multihead)
wandb sweep configs/sweeps/sweep_multihead.yaml --project captcha-recognition
# → prints: Created sweep with ID: <SWEEP_ID>
```

**Step 2 — launch a sweep agent** (one per model config):
```bash
uv run python -m scripts.sweep \
  --config configs/resnet18_bilstm.yaml \
  --sweep-id <SWEEP_ID> \
  --data-dir <DATA_DIR> \
  --output-dir experiments/ \
  --count 20
```

The sweep tunes `lr`, `batch_size`, `patience`, `optimizer`, and `scheduler` by default.
To narrow the search space (e.g. fix optimizer at `adam`), comment out the relevant parameter block in `configs/sweeps/sweep_bilstm.yaml` or `configs/sweeps/sweep_multihead.yaml` before Step 1.

**If you're running on Google Colab:** use the W&B Sweep cells at the bottom of [`google_colab/colab_training.ipynb`](google_colab/colab_training.ipynb) — each cell runs Steps 1 and 2 in one go for a specific model.

## Inference

```
uv run python -m scripts.predict --config configs/custom_cnn_bilstm.yaml
uv run python -m scripts.predict --config configs/custom_cnn_bilstm.yaml --data-dir data/raw/train/images_aug_medium --output-dir experiments --num-workers 2 --split "test" --run-name custom_cnn_bilstm_p2_medium --checkpoint experiments/custom_cnn_bilstm_p2_medium/best_model.pt
```

## Google Colab

Use [`google_colab/colab_training.ipynb`](google_colab/colab_training.ipynb) to run the project on Colab from GitHub.

The notebook currently clones the `setup/PACE-ICE-preparation` branch:

```
BRANCH = "setup/PACE-ICE-preparation"
```

Update that value after the branch is merged or when testing another branch. In Colab, use `Runtime > Change runtime type > T4 GPU`, then run the notebook cells. The setup cell prompts for a GitHub token with `getpass` so Colab can clone the private repo without echoing the token in the output. The notebook downloads data to `/content/captcha-data` and writes checkpoints to `/content/captcha-experiments`, so local repo data is not uploaded or committed.

## PACE ICE

PACE ICE setup notes and Slurm scripts are in [`docs/pace_ice.md`](docs/pace_ice.md).

The cluster workflow keeps this repository in home and writes data, caches, logs, and checkpoints to scratch:

```
export CAPTCHA_SCRATCH_ROOT=/storage/ice1/path/to/your/scratch/captcha-recognition
sbatch pace/prepare_data.sbatch
sbatch pace/train_gpu.sbatch
sbatch pace/predict_gpu.sbatch
```

The Slurm scripts do not request a partition because ICE assigns eligible partitions automatically.
