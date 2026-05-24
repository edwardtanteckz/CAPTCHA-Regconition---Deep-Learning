# NOTE: Replicates Parts 2 & 3 of build_model() in Step 6
# (TF: Dense(64) -> Dropout -> BiLSTM(128) -> BiLSTM(64) -> Dense(vocab_size))
# Input : (B, T, input_size) — sequence from CNN backbone
# Output: (T, B, vocab_size) — log-probabilities for CTCLoss

import torch.nn as nn
import torch.nn.functional as F


class BiLSTMDecoder(nn.Module):
    def __init__(self, input_size: int, vocab_size: int, dropout: float = 0.3):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm1 = nn.LSTM(256, 256, bidirectional=True, batch_first=True)
        self.lstm2 = nn.LSTM(512, 128, bidirectional=True, batch_first=True)
        self.output = nn.Linear(256, vocab_size)

    def forward(self, x):
        x = self.projection(x)                          # (B, T, 256)
        x, _ = self.lstm1(x)                            # (B, T, 512)
        x, _ = self.lstm2(x)                            # (B, T, 256)
        x = self.output(x)                              # (B, T, vocab_size)
        x = x.permute(1, 0, 2)                          # (T, B, vocab_size) — required by CTCLoss
        return F.log_softmax(x, dim=2)
