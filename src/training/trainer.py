import os
import random
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
import wandb

from src.evaluation.evaluate import evaluate as _eval_accuracy

EXPERIMENTS_DIR = Path(__file__).parent.parent.parent / "experiments"


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    run_name: str,
    epochs: int,
    patience: int,
    lr: float = 0.001,
    output_dir: Path = EXPERIMENTS_DIR,
    train_sampler=None,
    config=None,
    val_split: float = 0.05,
    test_split: float = 0.0,
    vocab=None,
):
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    random.seed(42)

    use_wandb = is_main and bool(os.environ.get("WANDB_API_KEY"))

    opt_name = getattr(getattr(config, "train", None), "optimizer", "adam").lower() if config else "adam"
    sched_name = getattr(getattr(config, "train", None), "scheduler", "cosine").lower() if config else "cosine"
    weight_decay = getattr(getattr(config, "train", None), "weight_decay", 0.0) if config else 0.0
    step_size = getattr(getattr(config, "train", None), "step_size", 5) if config else 5
    gamma = getattr(getattr(config, "train", None), "gamma", 0.5) if config else 0.5

    if is_main:
        print(f"Using device: {device} | world_size: {world_size}")
        if use_wandb:
            wandb_config = {
                "epochs": epochs,
                "patience": patience,
                "lr": lr,
                "optimizer": opt_name,
                "scheduler": sched_name,
                "step_size": step_size,
                "gamma": gamma,
                "weight_decay": weight_decay,
                "dropout": getattr(getattr(config, "network", None), "dropout", None),
                "world_size": world_size,
                "encoder": getattr(getattr(config, "network", None), "encoder", None),
                "decoder": getattr(getattr(config, "network", None), "decoder", None),
                "val_split": val_split,
                "test_split": test_split,
            }
            if not wandb.run:
                wandb.init(project="captcha-recognition", name=run_name, config=wandb_config)
            else:
                wandb.config.update(wandb_config, allow_val_change=True)

    model = model.to(device)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank])

    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == "sgd": ## KIV only, we have not tried sgd yet, it can be one of the hyperparameter to tune if the result is not good.
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    if sched_name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    raw = model.module if hasattr(model, "module") else model
    is_multihead = getattr(raw, "decoder_type", "bilstm") == "multihead"
    if is_multihead:
        loss_fn = nn.CrossEntropyLoss(ignore_index=0)   # 0 = blank/padding index
    else:
        loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_dir = Path(output_dir) / run_name
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = save_dir / "best_model.pt"

    best_val_loss = float("inf")
    best_char_acc = 0.0
    best_seq_acc = 0.0
    epochs_without_improvement = 0
    train_start = time.time()

    for epoch in range(1, epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_start = time.time()

        # --- Training ---
        model.train()
        train_loss = 0.0
        for batch_idx, (images, labels, label_lengths) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            label_lengths = label_lengths.to(device)

            optimizer.zero_grad()
            with torch.autocast("cuda", enabled=use_amp):
                output = model(images)
                if is_multihead:
                    B, L, V = output.shape
                    lbl = labels[:, :L]
                    if lbl.shape[1] < L:
                        pad = labels.new_zeros(B, L - lbl.shape[1])
                        lbl = torch.cat([lbl, pad], dim=1)
                    loss = loss_fn(output.view(-1, V), lbl.view(-1))
                else:
                    log_probs = output                          # (T, B, vocab_size)
                    T, B, _ = log_probs.shape
                    input_lengths = torch.full((B,), T, dtype=torch.long)
                    if device.type == "mps":
                        loss = loss_fn(log_probs.cpu(), labels.cpu(), input_lengths, label_lengths.cpu())
                    else:
                        loss = loss_fn(log_probs, labels, input_lengths, label_lengths.cpu())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

            if is_main and (batch_idx + 1) % 100 == 0:
                print(f"  Epoch {epoch} | Batch {batch_idx + 1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)

        # --- Validation (all ranks evaluate full val set; results are identical) ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels, label_lengths in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                label_lengths = label_lengths.to(device)

                with torch.autocast("cuda", enabled=use_amp):
                    output = model(images)
                    if is_multihead:
                        B, L, V = output.shape
                        lbl = labels[:, :L]
                        if lbl.shape[1] < L:
                            pad = labels.new_zeros(B, L - lbl.shape[1])
                            lbl = torch.cat([lbl, pad], dim=1)
                        loss = loss_fn(output.view(-1, V), lbl.view(-1))
                    else:
                        log_probs = output
                        T, B, _ = log_probs.shape
                        input_lengths = torch.full((B,), T, dtype=torch.long)
                        if device.type == "mps":
                            loss = loss_fn(log_probs.cpu(), labels.cpu(), input_lengths, label_lengths.cpu())
                        else:
                            loss = loss_fn(log_probs, labels, input_lengths, label_lengths.cpu())
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        epoch_time = time.time() - epoch_start

        # Accuracy metrics (rank-0 only; val_loader is not sharded so rank 0 sees full val set)
        acc_metrics = {}
        if is_main and vocab is not None:
            raw = model.module if is_ddp else model
            acc_metrics = _eval_accuracy(raw, val_loader, vocab, device, config)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        if is_main:
            char_acc = acc_metrics.get("char_accuracy", 0.0)
            seq_acc = acc_metrics.get("seq_accuracy", 0.0)
            print(
                f"Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                f"Char Acc: {char_acc:.2%} | Seq Acc: {seq_acc:.2%} | LR: {current_lr:.2e} | Time: {epoch_time:.0f}s"
            )
            if use_wandb:
                wandb.log({
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "val_char_acc": char_acc,
                    "val_seq_acc": seq_acc,
                    "lr": current_lr,
                    "epoch_time": epoch_time,
                }, step=epoch)

        # --- Checkpoint (rank 0 only) ---
        if is_main:
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_char_acc = acc_metrics.get("char_accuracy", 0.0)
                best_seq_acc = acc_metrics.get("seq_accuracy", 0.0)
                epochs_without_improvement = 0
                state = model.module.state_dict() if is_ddp else model.state_dict()
                torch.save(state, checkpoint_path)
                print(f"  --> Val loss improved. Model saved to {checkpoint_path}")
            else:
                epochs_without_improvement += 1
                print(f"  --> No improvement ({epochs_without_improvement}/{patience})")

        # Broadcast early-stopping decision from rank 0 so all ranks exit together.
        if is_ddp:
            stop = torch.tensor(int(epochs_without_improvement >= patience), device=device)
            dist.broadcast(stop, src=0)
            if stop.item():
                if is_main:
                    print(f"Early stopping triggered after {epoch} epochs.")
                break
        elif epochs_without_improvement >= patience:
            print(f"Early stopping triggered after {epoch} epochs.")
            break

    if is_main:
        total_time = time.time() - train_start
        print(f"\nTraining complete. Best val loss: {best_val_loss:.4f} | Total time: {total_time:.0f}s")
        print(f"Best model saved to: {checkpoint_path}")
        if use_wandb:
            wandb.summary["best_val_loss"] = best_val_loss
            wandb.summary["best_val_char_acc"] = best_char_acc
            wandb.summary["best_val_seq_acc"] = best_seq_acc
            
            # Save the best model checkpoint as a W&B artifact so it isn't lost when Colab shuts down
            artifact = wandb.Artifact(name=f"model-{run_name}", type="model")
            artifact.add_file(str(checkpoint_path))
            wandb.log_artifact(artifact)
            
            wandb.finish()

    raw_model = model.module if is_ddp else model
    raw_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return raw_model
