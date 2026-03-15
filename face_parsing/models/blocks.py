from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    """Basic Conv-BN-Activation block.

    最基础的卷积模块，用于快速堆叠轻量网络。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        groups: int = 1,
        use_act: bool = True,
    ) -> None:
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if use_act:
            layers.append(nn.ReLU6(inplace=True))
        super().__init__(*layers)


class InvertedResidual(nn.Module):
    """MobileNetV2-style bottleneck block.

    这是编码器的关键轻量单元：
    先扩张通道，再做深度可分离卷积，最后压回输出通道。
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int, expand_ratio: int = 4) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        hidden_channels = int(in_channels * expand_ratio)
        self.use_residual = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNAct(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0))
        else:
            hidden_channels = in_channels

        layers.append(
            ConvBNAct(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden_channels,
            )
        )
        layers.append(ConvBNAct(hidden_channels, out_channels, kernel_size=1, stride=1, padding=0, use_act=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            out = out + x
        return out


class DecoderBlock(nn.Module):
    """UNet decoder block with skip fusion.

    先上采样，再和浅层特征拼接，
    从而同时保留语义信息和边界细节。
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.reduce = ConvBNAct(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        merged_channels = out_channels + skip_channels
        self.conv1 = ConvBNAct(merged_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = ConvBNAct(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.upsample(x)
        x = self.reduce(x)
        if skip is not None:
            if skip.shape[-2:] != x.shape[-2:]:
                skip = F.interpolate(skip, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x