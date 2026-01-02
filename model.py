import torch.nn as nn
import segmentation_models_pytorch as smp


class UNet(nn.Module):
    def __init__(self, n_channels: int = 3, n_classes: int = 1):
        super().__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name="efficientnet-b4",
            encoder_weights="imagenet",
            in_channels=n_channels,
            classes=n_classes,
        )

    def forward(self, x):
        return self.model(x)
