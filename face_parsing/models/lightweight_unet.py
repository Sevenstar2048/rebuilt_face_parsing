from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from face_parsing.models.blocks import ConvBNAct, DecoderBlock, InvertedResidual


class MobileEncoder(nn.Module):
    """Compact encoder that outputs multi-scale features.

    该编码器会逐步下采样，输出 1/2 到 1/32 的多尺度特征，
    供后续 UNet 解码器逐层恢复空间分辨率。
    """

    def __init__(self, channels: Sequence[int], expand_ratio: int = 4) -> None:
        super().__init__()
        if len(channels) != 5:
            raise ValueError("Expected exactly five encoder channel levels.")
        c1, c2, c3, c4, c5 = channels
        self.stem = ConvBNAct(3, c1, kernel_size=3, stride=2, padding=1)
        self.stage2 = self._make_stage(c1, c2, blocks=2, stride=2, expand_ratio=expand_ratio)
        self.stage3 = self._make_stage(c2, c3, blocks=2, stride=2, expand_ratio=expand_ratio)
        self.stage4 = self._make_stage(c3, c4, blocks=3, stride=2, expand_ratio=expand_ratio)
        self.stage5 = self._make_stage(c4, c5, blocks=2, stride=2, expand_ratio=expand_ratio)

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        blocks: int,
        stride: int,
        expand_ratio: int,
    ) -> nn.Sequential:
        layers = [InvertedResidual(in_channels, out_channels, stride=stride, expand_ratio=expand_ratio)]
        for _ in range(blocks - 1):
            layers.append(InvertedResidual(out_channels, out_channels, stride=1, expand_ratio=expand_ratio))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        # Feature pyramid from shallow to deep.
        # 从浅层到深层的多尺度特征金字塔。
        f1 = self.stem(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        f5 = self.stage5(f4)
        return f1, f2, f3, f4, f5


class LightweightUNet(nn.Module):
    """Lightweight encoder-decoder segmentation model.

    原理上它是一个轻量版 UNet：
    编码器负责提取语义特征，解码器通过跳连恢复局部结构。
    """

    def __init__(
        self,
        num_classes: int = 19,
        encoder_channels: Sequence[int] = (32, 56, 80, 112, 160),
        expand_ratio: int = 4,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = encoder_channels
        self.encoder = MobileEncoder(channels=encoder_channels, expand_ratio=expand_ratio)
        self.dec4 = DecoderBlock(in_channels=c5, skip_channels=c4, out_channels=c4)
        self.dec3 = DecoderBlock(in_channels=c4, skip_channels=c3, out_channels=c3)
        self.dec2 = DecoderBlock(in_channels=c3, skip_channels=c2, out_channels=c2)
        self.dec1 = DecoderBlock(in_channels=c2, skip_channels=c1, out_channels=c1)
        self.dec0 = DecoderBlock(in_channels=c1, skip_channels=0, out_channels=c1)
        self.classifier = nn.Conv2d(c1, num_classes, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]

        # Encoder: shrink spatial size, increase semantic abstraction.
        # 编码器：压缩空间分辨率，提升语义表达能力。
        f1, f2, f3, f4, f5 = self.encoder(x)

        # Decoder: progressively recover resolution with skip connections.
        # 解码器：结合跳连逐步恢复空间细节。
        d = self.dec4(f5, f4)
        d = self.dec3(d, f3)
        d = self.dec2(d, f2)
        d = self.dec1(d, f1)
        d = self.dec0(d, None)

        # Final 1x1 conv maps decoder features to per-class logits.
        # 最后的 1x1 卷积把解码特征映射到每个类别的 logits。
        logits = self.classifier(d)
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        return logits


def build_model(cfg: Dict) -> LightweightUNet:
    """Build the only kept effective model branch.

    新项目只保留当前真实生效的模型分支，
    即 MobileNetV2 风格编码器 + UNet 解码器。
    """
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    channels: Iterable[int] = model_cfg["encoder_channels"]
    return LightweightUNet(
        num_classes=int(data_cfg["num_classes"]),
        encoder_channels=tuple(int(channel) for channel in channels),
        expand_ratio=int(model_cfg["expand_ratio"]),
    )