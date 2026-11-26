"""Stage 4 & Stage 7: Neural network architectures (Custom CNN, MobileNetV2, Light U-Net).

All models are designed to run efficiently on a CPU-only laptop with 128x128 MRI slices.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision import models as tv_models


class CustomCNN(nn.Module):
    """Lightweight 4-block CNN for 128x128 brain MRI classification on CPU.

    Architecture:
      4 convolutional blocks (Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d)
      -> AdaptiveAvgPool2d(4x4) -> Flatten -> Dropout -> FC(128) -> ReLU -> Dropout -> FC(num_classes)
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 1,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128 -> 64
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 -> 32
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 -> 16
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),  # 16 -> 8
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.75),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)
        return self.classifier(x)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the post-BN/post-ReLU activation of the last convolutional block for Grad-CAM."""
        return self.block4[2]


class MobileNetV2Classifier(nn.Module):
    """Transfer-learning classifier built on pretrained ImageNet MobileNetV2.

    Freezes the initial pretrained feature blocks and replaces the classification head.
    Expects 3-channel ImageNet-normalized input tensors.
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        freeze_until_block: int = 14,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_channels = 3
        self.num_classes = num_classes
        self.pretrained_loaded = False
        self.pretrained_error: str | None = None

        if pretrained:
            try:
                weights = tv_models.MobileNet_V2_Weights.DEFAULT
                backbone = tv_models.mobilenet_v2(weights=weights)
                self.pretrained_loaded = True
            except Exception as exc:
                self.pretrained_error = str(exc)
                backbone = tv_models.mobilenet_v2(weights=None)
        else:
            backbone = tv_models.mobilenet_v2(weights=None)

        # Freeze initial feature layers to preserve generic visual features and speed up CPU training
        if self.pretrained_loaded and freeze_until_block > 0:
            for idx, layer in enumerate(backbone.features):
                if idx < freeze_until_block:
                    for param in layer.parameters():
                        param.requires_grad = False

        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final convolutional block of MobileNetV2 for Grad-CAM."""
        return self.backbone.features[-1]


class DoubleConv(nn.Module):
    """Two consecutive Conv2d -> BatchNorm2d -> ReLU layers used in U-Net."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightUNet(nn.Module):
    """Lightweight 4-stage U-Net designed for CPU tumor segmentation at 128x128."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = DoubleConv(in_channels, c)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(c, c * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(c * 2, c * 4)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(c * 4, c * 8)

        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c * 2, c)

        self.out_conv = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)


class DiceBCELoss(nn.Module):
    """Combined Binary Cross Entropy (with logits) and soft Dice loss for segmentation."""

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice_score.mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


def create_classifier(
    model_name: str,
    cfg: dict[str, Any],
    load_pretrained: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Factory for supported classifier models returning (model, metadata)."""
    num_classes = len(cfg["dataset"]["class_names"])
    if model_name == "custom_cnn":
        m_cfg = cfg["training"]["custom_cnn"]
        model = CustomCNN(
            num_classes=num_classes,
            in_channels=int(m_cfg.get("in_channels", 1)),
            dropout=float(m_cfg.get("dropout", 0.4)),
        )
        meta = {
            "model_name": "custom_cnn",
            "in_channels": int(m_cfg.get("in_channels", 1)),
            "num_classes": num_classes,
            "pretrained_loaded": False,
        }
        return model, meta

    if model_name == "mobilenet_v2":
        m_cfg = cfg["training"]["mobilenet_v2"]
        model = MobileNetV2Classifier(
            num_classes=num_classes,
            pretrained=load_pretrained,
            freeze_until_block=int(m_cfg.get("freeze_until_block", 14)),
            dropout=float(m_cfg.get("dropout", 0.3)),
        )
        meta = {
            "model_name": "mobilenet_v2",
            "in_channels": 3,
            "num_classes": num_classes,
            "pretrained_loaded": bool(model.pretrained_loaded),
            "pretrained_error": model.pretrained_error,
            "freeze_until_block": int(m_cfg.get("freeze_until_block", 14)),
        }
        return model, meta

    raise ValueError(f"Unknown model_name '{model_name}'. Expected 'custom_cnn' or 'mobilenet_v2'.")


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
