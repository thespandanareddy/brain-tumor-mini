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


class AttentionGate(nn.Module):
    """Additive soft attention gate for U-Net skip connections (Oktay et al., 2018)."""

    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(self.relu(self.w_g(g) + self.w_x(x)))
        return x * alpha


class AttentionUNet(nn.Module):
    """CPU-friendly Attention U-Net matching LightUNet's channel budget."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 12,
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
        self.att3 = AttentionGate(c * 4, c * 4, max(4, c * 2))
        self.dec3 = DoubleConv(c * 8, c * 4)

        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(c * 2, c * 2, max(4, c))
        self.dec2 = DoubleConv(c * 4, c * 2)

        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.att1 = AttentionGate(c, c, max(4, c // 2))
        self.dec1 = DoubleConv(c * 2, c)

        self.out_conv = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        u3 = self.up3(b)
        d3 = self.dec3(torch.cat([u3, self.att3(u3, e3)], dim=1))
        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, self.att2(u2, e2)], dim=1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, self.att1(u1, e1)], dim=1))
        return self.out_conv(d1)


class EncoderUNet(nn.Module):
    """U-Net with a pretrained MobileNetV2 encoder (accepts 1-channel [0,1] MRI tensors).

    Repeats grayscale to 3 channels and applies ImageNet normalization internally so all
    segmentation datasets and inference paths share the same (B, 1, 128, 128) interface.
    """

    def __init__(
        self,
        out_channels: int = 1,
        pretrained: bool = True,
        freeze_until_block: int = 10,
    ) -> None:
        super().__init__()
        self.pretrained_loaded = False
        self.pretrained_error: str | None = None
        if pretrained:
            try:
                backbone = tv_models.mobilenet_v2(weights=tv_models.MobileNet_V2_Weights.DEFAULT)
                self.pretrained_loaded = True
            except Exception as exc:
                self.pretrained_error = str(exc)
                backbone = tv_models.mobilenet_v2(weights=None)
        else:
            backbone = tv_models.mobilenet_v2(weights=None)

        if self.pretrained_loaded and freeze_until_block > 0:
            for idx, layer in enumerate(backbone.features):
                if idx < freeze_until_block:
                    for p in layer.parameters():
                        p.requires_grad = False

        self.encoder = backbone.features
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # MobileNetV2 skip resolutions for 128x128 input:
        # idx 1 -> (16, 64, 64), idx 3 -> (24, 32, 32), idx 6 -> (32, 16, 16),
        # idx 13 -> (96, 8, 8), idx 17 -> (320, 4, 4)
        self.up4 = nn.ConvTranspose2d(320, 96, kernel_size=2, stride=2)   # 4 -> 8
        self.dec4 = DoubleConv(96 + 96, 64)
        self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)    # 8 -> 16
        self.dec3 = DoubleConv(32 + 32, 48)
        self.up2 = nn.ConvTranspose2d(48, 24, kernel_size=2, stride=2)    # 16 -> 32
        self.dec2 = DoubleConv(24 + 24, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)    # 32 -> 64
        self.dec1 = DoubleConv(16 + 16, 24)
        self.up0 = nn.ConvTranspose2d(24, 16, kernel_size=2, stride=2)    # 64 -> 128
        self.dec0 = DoubleConv(16 + 1, 16)
        self.out_conv = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x
        if x.shape[1] == 1:
            x3 = (x.repeat(1, 3, 1, 1) - self.im_mean) / self.im_std
        else:
            x3 = x
            x_in = x[:, :1, :, :]

        skips: dict[int, torch.Tensor] = {}
        h = x3
        for idx in range(18):
            h = self.encoder[idx](h)
            if idx in (1, 3, 6, 13):
                skips[idx] = h

        d4 = self.dec4(torch.cat([self.up4(h), skips[13]], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), skips[6]], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), skips[3]], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), skips[1]], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), x_in], dim=1))
        return self.out_conv(d0)


class FocalTverskyLoss(nn.Module):
    """Focal-Tversky loss emphasizing small lesions and boundary recall."""

    def __init__(self, alpha: float = 0.7, beta: float = 0.3, gamma: float = 1.33, smooth: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        tp = (probs * targets).sum(dim=dims)
        fp = (probs * (1.0 - targets)).sum(dim=dims)
        fn = ((1.0 - probs) * targets).sum(dim=dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return ((1.0 - tversky) ** self.gamma).mean()


class DiceBCELoss(nn.Module):
    """Combined Binary Cross Entropy (with logits), soft Dice loss, and optional Focal-Tversky term."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        smooth: float = 1.0,
        focal_tversky_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.focal_tversky_weight = float(focal_tversky_weight)
        self.bce = nn.BCEWithLogitsLoss()
        self.ft = FocalTverskyLoss() if self.focal_tversky_weight > 0.0 else None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice_score.mean()
        base = self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss
        if self.ft is not None and self.focal_tversky_weight > 0.0:
            return (1.0 - self.focal_tversky_weight) * base + self.focal_tversky_weight * self.ft(logits, targets)
        return base


def create_segmentation_model(
    variant: str,
    cfg: dict[str, Any],
    load_pretrained: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Factory for supported segmentation variants ('light_unet', 'attention_unet', 'encoder_unet')."""
    v = str(variant).lower().strip()
    seg_cfg = cfg.get("segmentation", {})
    uv_cfg = cfg.get("unet_variants", {})

    if v == "light_unet":
        bc = int(seg_cfg.get("base_channels", 12))
        model = LightUNet(in_channels=1, out_channels=1, base_channels=bc)
        return model, {"variant": "light_unet", "base_channels": bc, "pretrained_loaded": False}

    if v == "attention_unet":
        bc = int(uv_cfg.get("attention_base_channels", 12))
        model = AttentionUNet(in_channels=1, out_channels=1, base_channels=bc)
        return model, {"variant": "attention_unet", "base_channels": bc, "pretrained_loaded": False}

    if v == "encoder_unet":
        freeze = int(uv_cfg.get("encoder_freeze_blocks", 10))
        model = EncoderUNet(out_channels=1, pretrained=load_pretrained, freeze_until_block=freeze)
        return model, {
            "variant": "encoder_unet",
            "backbone": "mobilenet_v2",
            "freeze_until_block": freeze,
            "pretrained_loaded": bool(model.pretrained_loaded),
            "pretrained_error": model.pretrained_error,
        }

    raise ValueError(f"Unknown segmentation variant '{variant}'. Expected light_unet, attention_unet, or encoder_unet.")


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
