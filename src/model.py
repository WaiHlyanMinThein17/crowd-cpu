"""CSRNet for crowd counting: VGG-16 frontend (ImageNet-pretrained) + dilated backend.

Fully convolutional. Frontend uses the first 10 conv layers of VGG-16 (3 pools ->
1/8 resolution). Backend is dilated convs preserving resolution. Output is a
single-channel density map at 1/8 input size; its sum is the predicted count.
"""

import torch
import torch.nn as nn
from torchvision import models


class CSRNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        # Frontend: first 10 conv layers of VGG-16 (through conv4_3), 3 pools.
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1
                           if pretrained else None)
        self.frontend = nn.Sequential(*list(vgg.features.children())[:23])

        # Backend: dilated convs, resolution-preserving.
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
        )

        self.output_layer = nn.Conv2d(64, 1, 1)

        # Initialize backend + head (frontend keeps pretrained weights).
        for m in list(self.backend.modules()) + [self.output_layer]:
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x