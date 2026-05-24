import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadDecoder(nn.Module):
    """
    Position-wise classification: pools CNN features to max_len slots,
    then applies one independent linear head per character position.

    Input : (B, T, input_size)
    Output: (B, max_len, vocab_size)
    """

    def __init__(self, input_size: int, vocab_size: int, max_len: int = 8):
        super().__init__()
        self.max_len = max_len
        self.heads = nn.ModuleList([
            nn.Linear(input_size, vocab_size) for _ in range(max_len)
        ])

    def forward(self, x):                                   # (B, T, input_size)
        x = x.permute(0, 2, 1)                             # (B, input_size, T)
        x = F.adaptive_avg_pool1d(x, self.max_len)         # (B, input_size, max_len)
        x = x.permute(0, 2, 1)                             # (B, max_len, input_size)
        out = torch.stack(
            [head(x[:, i, :]) for i, head in enumerate(self.heads)], dim=1
        )                                                   # (B, max_len, vocab_size)
        return out
