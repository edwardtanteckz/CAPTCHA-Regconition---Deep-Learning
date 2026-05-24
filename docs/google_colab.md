# Running on Google Colab

This repository includes a Colab notebook at `google_colab/colab_training.ipynb` that clones the repo, downloads the dataset, trains the model, and evaluates it — all from a single GPU runtime.

## Before You Start

You will need:

- A **GitHub fine-grained token** with read access to this private repo. Create one at **GitHub -> Settings -> Developer settings -> Fine-grained tokens**. Grant it read access to `Contents` for this repository.
- A **HuggingFace token** if the dataset requires authentication. Find yours at **huggingface.co/settings/tokens**. Leave blank at the prompt if the dataset is public.
- A **Weights & Biases API key** (optional) to log metrics to your W&B dashboard. Find yours at **wandb.ai/authorize**. Leave blank at the prompt to skip W&B logging.

## Setup

1. Open the notebook in Colab: **File ->  Open notebook -> GitHub**, paste the repo URL, and select `google_colab/colab_training.ipynb`.
2. Switch to a GPU runtime: **Runtime -> Change runtime type -> A100 (requires subscription) -> Save**.

## Configuration

Edit the variables at the top of the first cell before running:

| Variable | Default | Description |
|---|---|---|
| `BRANCH` | `setup/PACE-ICE-preparation` | Branch to clone and run |
| `SAMPLE_PCT` | `100` | Percentage of the HuggingFace dataset to download |
| `SEED` | `42` | Random seed for dataset sampling and split |
| `NUM_WORKERS` | `2` | DataLoader worker processes |

To train on a smaller slice of data for a quick test, set `SAMPLE_PCT` to `5` or `10`.

To change the number of training epochs, edit `configs/custom_cnn_bilstm.yaml` in the repo before running, or switch `BRANCH` to a branch where the config is already updated.

## Running

Run the cells in order:

**Cell 1 — Setup and data download**

Prompts for your GitHub token, HuggingFace token, and W&B API key, then:
- Clones the repo at the specified branch
- Installs dependencies
- Downloads the dataset from HuggingFace
- Writes `train.csv` and `val.csv`

**Cell 2 — Train and evaluate**

Runs `scripts/train.py` followed by `scripts/predict.py`. Checkpoints are written to `/content/captcha-experiments/<run_name>/best_model.pt`. Final char and sequence accuracy are printed to the cell output and, if a W&B key was provided, uploaded to your W&B run summary.

## Weights & Biases

If you provided a W&B API key, your run will appear at `wandb.ai/<your-username>/captcha-recognition`. The following are logged:

| Metric | Where |
|---|---|
| `train_loss` | Per-epoch chart |
| `val_loss` | Per-epoch chart |
| `epoch_time` | Per-epoch chart |
| `best_val_loss` | Run summary |
| `char_accuracy` | Run summary |
| `seq_accuracy` | Run summary |

## Saving Outputs

Colab's `/content` directory is wiped when the runtime disconnects. To keep checkpoints across sessions, copy them to Google Drive before the session ends:

```python
from google.colab import drive
drive.mount("/content/drive")
!cp -r /content/captcha-experiments /content/drive/MyDrive/captcha-experiments
```

## Expected Results
For custom cnn bilstm with 10 epochs:
```
Final metrics (80595 samples):
  Char accuracy : 79.47%
  Seq accuracy  : 64.98%
```

Total time taken on Google Colab A100 GPU:
- loading dataset: approximately 2400s
- training: 7143s
