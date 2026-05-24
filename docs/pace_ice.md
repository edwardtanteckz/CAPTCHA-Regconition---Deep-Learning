# Running on Georgia Tech PACE ICE

This repository is set up so source code can stay in your ICE home directory while generated data, caches, logs, and checkpoints live in scratch.

## Storage Model

Use home for the Git repository:

```text
$HOME/CAPTCHA-Recognition
```

Use scratch for generated files:

```text
$CAPTCHA_SCRATCH_ROOT/data/raw/train
$CAPTCHA_SCRATCH_ROOT/experiments
$CAPTCHA_SCRATCH_ROOT/cache
$CAPTCHA_SCRATCH_ROOT/logs
```

ICE home directories are limited to 30 GB. Scratch is larger and faster, but it is not backed up and old files can be removed. Check usage with:

```bash
pace-quota
```

## First-Time Setup

### SSH key for GitHub (do this before cloning)

SSH keys are stored as files in `~/.ssh/` on ICE and persist across logins and terminal timeouts — you only need to do this once.

ICE already provides an RSA key pair in `~/.ssh/`. Print the public key and copy the output:

```bash
cat ~/.ssh/id_rsa.pub
```

Add it to GitHub: **Settings → SSH and GPG keys → New SSH key**. Give it a title like `GaTech PACE ICE` and paste the key.

Verify the connection:

```bash
ssh -T git@github.com
```

The first time you run this, SSH will ask you to confirm GitHub's fingerprint — type `yes`. GitHub will permanently add `github.com` to `~/.ssh/known_hosts` so this prompt never appears again.

You should then see: `Hi ekcm! You've successfully authenticated, but GitHub does not provide shell access.` — this is the expected success message.

### Clone and configure

Clone the repo into your home directory using the SSH URL:

```bash
cd ~
git clone git@github.com:ekcm/CAPTCHA-Recognition.git CAPTCHA-Recognition
cd CAPTCHA-Recognition
```

Create a `.env` file with your HuggingFace token:

```bash
HF_TOKEN=hf_your_token_here
```

Do not commit `.env`.

Then run the cluster setup script once:

```bash
bash pace/setup_cluster.sh
```

The script handles everything in one step: loading the Python module, configuring `~/.pacemodules` and `~/.bash_profile`, installing `uv`, creating scratch directories, and installing project dependencies. It is safe to run more than once.

After it finishes, log out and back in (or run `source ~/.bash_profile`) so that the updated PATH, `CAPTCHA_SCRATCH_ROOT`, and `UV_PYTHON` take effect in new shells and Slurm jobs.

**What the script configures and why:**

ICE does not export a `$SCRATCH` environment variable. Your scratch root is `/storage/ice1/6/4/ekhor3` (also reachable via the `~/scratch` symlink). The script exports `CAPTCHA_SCRATCH_ROOT=/storage/ice1/6/4/ekhor3/captcha-recognition` from `~/.bash_profile`.

`uv` is not installed on ICE by default. The script installs it to `~/.local/bin` via the official installer. The Slurm scripts do not load modules or add `~/.local/bin` to PATH themselves — they inherit both from the submitting shell. With `python/3.12.5` in `.pacemodules` and `uv` installed, this is satisfied automatically after every login.

ICE provides Python 3.12.5 as a core module with no prerequisites. The project requires `>=3.12`, which `python/3.12.5` satisfies directly. A generic `module load python` resolves to the system Python 3.9 instead, so the specific version is always used. The setup script loads `python/3.12.5`, writes it to `~/.pacemodules`, and exports `UV_PYTHON` pointing to the 3.12 binary so that `uv` uses it rather than trying to download a different version.

## Prepare Data

Submit the CPU data preparation job from the repository root:

```bash
sbatch pace/prepare_data.sbatch
```

By default this downloads a 10 percent sample from HuggingFace into scratch using extracted image files, then writes `train.csv` and `val.csv`.

Override the sample size when submitting:

```bash
CAPTCHA_SAMPLE_PCT=25 sbatch pace/prepare_data.sbatch
```

The current training loader expects extracted files under:

```text
$CAPTCHA_DATA_DIR/images
```

The HuggingFace downloader still supports `--output-format webdataset`, but shard-based training is not implemented yet.

## Train

Submit a single-GPU training job:

```bash
sbatch pace/train_gpu.sbatch
```

The training job:

- Does not request a Slurm partition.
- Requests two GPUs.
- Uses scratch-backed `CAPTCHA_DATA_DIR`, `CAPTCHA_OUTPUT_DIR`, and cache paths.
- Tees the main job log into `$CAPTCHA_SCRATCH_ROOT/logs`.
- Sets `CAPTCHA_NUM_WORKERS` to `SLURM_CPUS_PER_TASK / 2 - 1` so each DDP process gets a per-rank worker count.
- Writes checkpoints under `$CAPTCHA_OUTPUT_DIR/<run_name>/`.

Override the config if needed:

```bash
CAPTCHA_CONFIG=configs/custom_cnn_bilstm.yaml sbatch pace/train_gpu.sbatch
```

## Evaluate

Submit prediction/evaluation:

```bash
sbatch pace/predict_gpu.sbatch
```

By default it loads:

```text
$CAPTCHA_OUTPUT_DIR/<run_name>/best_model.pt
```

Override the checkpoint:

```bash
CAPTCHA_CHECKPOINT=/path/to/best_model.pt sbatch pace/predict_gpu.sbatch
```

## Local Commands Still Work

Local defaults still point to repository paths:

```bash
uv run python scripts/download_hf_data.py --output-format files
uv run python -m scripts.split_data
uv run python -m scripts.train --config configs/custom_cnn_bilstm.yaml
uv run python -m scripts.predict --config configs/custom_cnn_bilstm.yaml
```

For local or interactive scratch-backed runs, pass paths directly:

```bash
uv run python -m scripts.train \
    --config configs/custom_cnn_bilstm.yaml \
    --data-dir "$CAPTCHA_SCRATCH_ROOT/data/raw/train" \
    --output-dir "$CAPTCHA_SCRATCH_ROOT/experiments"
```

## Slurm Notes

ICE assigns eligible partitions automatically. Do not add `#SBATCH --partition=...` to these scripts unless course staff explicitly instructs you to do so.

Avoid running training, dataset extraction, or long notebook workloads on login nodes. Use `sbatch` or an interactive compute job.

The `#SBATCH --output` and `#SBATCH --error` files are small submit-directory logs. The scripts also tee the main command output into scratch under `$CAPTCHA_SCRATCH_ROOT/logs`.

The scripts request temporary local disk with `#SBATCH --tmp=64G` where useful. `${TMPDIR}` is cleared when the job ends, so persistent outputs must stay in scratch.
