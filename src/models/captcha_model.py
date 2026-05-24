import torch.nn as nn

from src.config import Config
from .backbone.custom_cnn import CustomCNN
from .backbone.resnet import ResNet18Backbone
from .decoders.bilstm_ctc import BiLSTMDecoder
from .decoders.multihead import MultiHeadDecoder

ENCODERS = {
    "custom_cnn": CustomCNN,
    "resnet18": ResNet18Backbone,
}

DECODERS = {
    "bilstm": BiLSTMDecoder,
    "multihead": MultiHeadDecoder,
}


class CaptchaModel(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module, decoder_type: str = "bilstm"):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.decoder_type = decoder_type

    def forward(self, x):
        x = self.encoder(x)    # (B, T, features)
        x = self.decoder(x)    # (T, B, vocab_size) for bilstm | (B, max_len, vocab_size) for multihead
        return x


def build_model(config: Config, vocab_size: int) -> CaptchaModel:
    encoder_cls = ENCODERS[config.network.encoder]
    decoder_name = config.network.decoder
    decoder_cls = DECODERS[decoder_name]
    pretrained = getattr(config.network, "pretrained", False)

    encoder = encoder_cls(config.data.img_height, config.data.img_width, pretrained=pretrained)

    if decoder_name == "multihead":
        max_len = getattr(config.network, "max_len", 8)
        decoder = decoder_cls(encoder.output_size, vocab_size, max_len=max_len)
    elif decoder_name == "bilstm":
        dropout = getattr(config.network, "dropout", 0.3)
        decoder = decoder_cls(encoder.output_size, vocab_size, dropout=dropout)
    else:
        decoder = decoder_cls(encoder.output_size, vocab_size)

    return CaptchaModel(encoder, decoder, decoder_type=decoder_name)
