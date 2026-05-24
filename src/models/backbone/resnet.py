import torch
import torch.nn as nn
import torchvision.models as models


class ResNet18Backbone(nn.Module):
    def __init__(self, img_height: int, img_width: int, pretrained: bool = False):
        super().__init__()
        self.pretrained = pretrained
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet18(weights=weights)

        self.features = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_height, img_width)
            _, C, H, W = self.features(dummy).shape

        self.output_size = C * H
        self.seq_len = W

        # Buffers auto-move to GPU with the model; used only when pretrained=True
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        if self.pretrained:
            x = (x + 1.0) / 2.0                            # [-1, 1] → [0, 1]
            x = (x - self.imagenet_mean) / self.imagenet_std  # [0, 1] → ImageNet range
        x = self.features(x)
        B, C, H, W = x.shape
        x = x.permute(0, 3, 1, 2)
        x = x.reshape(B, W, C * H)
        return x
