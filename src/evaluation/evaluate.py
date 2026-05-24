# NOTE: Replicates Step 8: Check the Results (Inference)
# TF equivalent used keras.backend.ctc_decode with greedy=True.
# Here we implement greedy CTC decoding manually in PyTorch.

import matplotlib.pyplot as plt
from pathlib import Path
import torch
import torch.nn as nn

from src.config import Config
from src.data.preprocess import Vocabulary


def greedy_ctc_decode(log_probs: torch.Tensor, vocab: Vocabulary) -> list[str]:
    """
    Greedy CTC decode: argmax at each time step, collapse repeats, remove blanks.

    Args:
        log_probs: (T, B, vocab_size) — output from model
        vocab:     Vocabulary instance for index-to-char mapping

    Returns:
        List of decoded strings, one per item in batch.
    """
    indices = log_probs.argmax(dim=2).permute(1, 0)  # (B, T)

    results = []
    for seq in indices:
        chars = []
        prev = None
        for idx in seq.tolist():
            if idx != prev:
                if idx != vocab.blank_idx:
                    chars.append(vocab.idx_to_char[idx])
                prev = idx
        results.append("".join(chars))
    return results


def argmax_multihead_decode(logits: torch.Tensor, vocab: Vocabulary) -> list[str]:
    """
    Decode multihead output: argmax at each position, strip blank tokens.

    Args:
        logits: (B, max_len, vocab_size) — raw logits from MultiHeadDecoder
        vocab:  Vocabulary instance

    Returns:
        List of decoded strings, one per item in batch.
    """
    indices = logits.argmax(dim=2)  # (B, max_len)
    results = []
    for seq in indices:
        chars = [vocab.idx_to_char[idx.item()] for idx in seq if idx.item() != vocab.blank_idx]
        results.append("".join(chars))
    return results


def predict_batch(model: nn.Module, images: torch.Tensor, vocab: Vocabulary, device: torch.device) -> list[str]:
    model.eval()
    with torch.no_grad():
        output = model(images.to(device))
    decoder_type = getattr(model, "decoder_type", "bilstm")
    if decoder_type == "multihead":
        return argmax_multihead_decode(output.cpu(), vocab)
    return greedy_ctc_decode(output.cpu(), vocab)


def compute_metrics(preds: list[str], targets: list[str]) -> dict:
    """
    Compute character-level and sequence-level accuracy.

    Character-level: fraction of characters predicted correctly (aligned by position).
    Sequence-level:  fraction of sequences predicted exactly correct.
    """
    total_chars = 0
    correct_chars = 0
    correct_seqs = 0

    for pred, target in zip(preds, targets):
        # Sequence-level
        if pred == target:
            correct_seqs += 1

        # Character-level: compare up to the length of the target
        for p, t in zip(pred, target):
            if p == t:
                correct_chars += 1
        total_chars += len(target)

    return {
        "char_accuracy": correct_chars / total_chars if total_chars > 0 else 0.0,
        "seq_accuracy": correct_seqs / len(targets) if targets else 0.0,
    }


def evaluate(model: nn.Module, val_loader, vocab: Vocabulary, device: torch.device, config: Config = None) -> dict:
    """Run inference over the full val_loader and return metrics."""
    all_preds = []
    all_targets = []
    all_images = []

    model.eval()
    for batch_idx, (images, labels_padded, label_lengths) in enumerate(val_loader):
        preds = predict_batch(model, images, vocab, device)
        all_preds.extend(preds)

        if getattr(config, 'sample_output', False):
            if len(all_images) < 32:
                imgs_u8 = ((images[:32 - len(all_images)] * 0.5 + 0.5) * 255).clamp(0, 255).byte()
                all_images.extend(imgs_u8)

        for i, length in enumerate(label_lengths.tolist()):
            indices = labels_padded[i, :length].tolist()
            all_targets.append(vocab.decode(indices))

        if (batch_idx + 1) % 50 == 0:
            print(f"  Evaluated {batch_idx + 1}/{len(val_loader)} batches ...")

    if getattr(config, 'sample_output', False):
        filename = f"{config.train.run_name}_samples.png"
        out_dir = Path(__file__).parent.parent.parent / "experiments" / filename
        plot_prediction_samples(all_images, all_preds, all_targets, out_dir)

    metrics = compute_metrics(all_preds, all_targets)
    return metrics


def check_predictions(model: nn.Module, val_loader, vocab: Vocabulary, device: torch.device, n: int = 10):
    """Print first n original vs predicted labels and overall metrics."""
    images, labels_padded, label_lengths = next(iter(val_loader))

    pred_texts = predict_batch(model, images, vocab, device)

    orig_texts = []
    for i, length in enumerate(label_lengths.tolist()):
        indices = labels_padded[i, :length].tolist()
        orig_texts.append(vocab.decode(indices))

    print(f"\n{'Original':<12} | Predicted")
    print("-" * 30)
    for orig, pred in zip(orig_texts[:n], pred_texts[:n]):
        print(f"  {orig:<10} | {pred}")

    metrics = compute_metrics(pred_texts, orig_texts)
    print(f"\nBatch metrics (n={len(orig_texts)}):")
    print(f"  Char accuracy : {metrics['char_accuracy']:.2%}")
    print(f"  Seq accuracy  : {metrics['seq_accuracy']:.2%}")


def plot_prediction_samples(all_images, preds, targets, out_dir, n=32):
    n = min(n, len(all_images))
    cols = 8
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 1.6))
    axes = axes.flatten()

    for i in range(n):
        img = all_images[i].squeeze().numpy()   # (H, W) uint8
        ax  = axes[i]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, aspect="auto")
        ax.axis("off")
        correct = preds[i] == targets[i]
        color   = "#2ecc71" if correct else "#e74c3c"
        ax.set_title(f"T: {targets[i]}\nP: {preds[i]}",
                     fontsize=6.5, color=color, pad=2)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Validation Samples  (green = correct, red = wrong)",
                 fontsize=11, fontweight="bold", y=1.01)
    
    plt.tight_layout()
    fig.savefig(out_dir, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir}")