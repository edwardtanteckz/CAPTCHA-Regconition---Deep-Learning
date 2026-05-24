# Hyperparameter Tuning Notes

## Context

Based on current results (ResNet-18 + BiLSTM + pretrained: 84.11% char / 71.90% seq), the realistic improvement ceiling with the changes below is **~92–95% char / ~85–90% seq**.

---

## Adding layer3 to ResNet-18 Backbone

### What changes

| | layer1+layer2 (current) | layer1+layer2+layer3 |
|---|---|---|
| Output channels | 128 | 256 |
| Spatial height | H/8 = 6 | H/16 = 3 |
| `output_size` (C×H) | 768 | 768 |
| `seq_len` (W dim) | 25 | 12 |

`output_size` stays the same (256×3 = 128×6 = 768), but `seq_len` drops from 25 → 12. 12 time steps is the safe minimum for CTC with up to 8-character sequences.

> **Why not layer4?** After layer4, W/32 = 200/32 = 6 time steps — fewer than the maximum label length of 8, which makes valid CTC paths impossible.

### Critical fix: projection bottleneck in BiLSTMDecoder

The decoder currently compresses 768 features → 64 before the LSTM (12× compression). This was already aggressive at T=25; at T=12 with richer layer3 features, it discards most of what layer3 provides. Increase projection and LSTM sizes proportionally:

| Layer | Current | Suggested |
|---|---|---|
| `projection: Linear` | 768 → 64 | 768 → 256 |
| `lstm1` | LSTM(64, 128, bidir) | LSTM(256, 256, bidir) |
| `lstm2` | LSTM(256, 64, bidir) | LSTM(512, 128, bidir) |
| `output: Linear` | 128 → vocab | 256 → vocab |

---

## Other Hyperparameters to Tune

Ranked by expected impact:

| Hyperparameter | Current | Suggested | Reason |
|---|---|---|---|
| Projection size | 64 | 256 | Directly coupled to adding layer3 — critical |
| LR scheduler | none | cosine annealing | Flat LR oscillates near convergence instead of settling |
| LR (pretrained model) | 0.001 | 0.0003 | layer3 weights are also pretrained; aggressive LR damages them |
| Epochs / patience | 10 / 5 | 20 / 7 | Larger model needs more time to converge |
| Dropout | 0.2 | 0.3 | More model capacity → more regularization needed |

---

## Inference-time improvement (no retraining needed)

- **Beam search** (width 5–10) instead of greedy CTC decode typically gives +3–7% seq accuracy for free. Greedy decode picks the locally best token at each step; beam search finds more globally consistent sequences.
