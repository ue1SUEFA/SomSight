"""SomNet: a small CNN designed and trained from scratch by the team.

Architecture (n_blocks = 3, width = 32, input 3x128x128):

  block 1: [conv3x3 -> BN -> ReLU] x2 -> maxpool   3   -> 32  ch, 128 -> 64 px
  block 2: [conv3x3 -> BN -> ReLU] x2 -> maxpool   32  -> 64  ch,  64 -> 32 px
  block 3: [conv3x3 -> BN -> ReLU] x2 -> maxpool   64  -> 128 ch,  32 -> 16 px
  global average pool -> dropout -> linear -> n_classes logits

Each block doubles the channels and halves the resolution: early blocks see
edges and colours, later blocks see larger patterns (portraits, digits).
Global average pooling instead of a big fully-connected layer keeps the
model small (~0.3M parameters with 3 blocks) and less prone to overfitting.
"""
import torch
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SomNet(nn.Module):
    def __init__(self, n_classes: int, n_blocks: int = 3, width: int = 32, dropout: float = 0.3):
        super().__init__()
        chans = [3] + [width * 2 ** i for i in range(n_blocks)]
        self.features = nn.Sequential(*[conv_block(chans[i], chans[i + 1]) for i in range(n_blocks)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(chans[-1], n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
