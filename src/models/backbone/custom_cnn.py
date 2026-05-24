# NOTE: Replicates Part 1 of build_model() in Step 6 (TF: Conv2D -> MaxPool -> Conv2D -> MaxPool)
# Input : (B, 1, H, W)
# Output: (B, W//4, (H//4) * 64) — sequence of feature vectors along the width axis

import torch.nn as nn


class CustomCNN(nn.Module):
    def __init__(self, img_height: int, img_width: int, pretrained: bool = False):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                          # (B, 32, H/2, W/2)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                          # (B, 64, H/4, W/4)
        )
        self.output_size = (img_height // 4) * 64       # flattened feature dim per time step
        self.seq_len = img_width // 4                   # number of time steps

    def forward(self, x):
        x = self.cnn(x)                                 # (B, 64, H/4, W/4)
        B, C, H, W = x.shape
        x = x.permute(0, 3, 1, 2)                       # (B, W/4, C, H/4)
        x = x.reshape(B, W, C * H)                      # (B, W/4, C*H/4)
        return x
