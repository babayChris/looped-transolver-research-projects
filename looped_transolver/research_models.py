"""Compact structured-grid reference architectures for the local Darcy32 benchmark."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from third_party.transolver_2024.Transolver_Structured_Mesh_2D import Model


@dataclass(frozen=True)
class ReferenceConfig:
    family: str
    width: int


class FourierLayer(nn.Module):
    """Independent complex multipliers for the two retained rFFT frequency bands."""
    def __init__(self, width, modes=6):
        super().__init__()
        self.modes = modes
        self.weights = nn.Parameter(torch.randn(2, modes, modes, width, width, 2) / width)
        self.local = nn.Conv2d(width, width, 1)

    def forward(self, x):
        spectrum = torch.fft.rfft2(x)
        out = torch.zeros_like(spectrum)
        m = self.modes
        for idx, band in enumerate((slice(0, m), slice(-m, None))):
            values = spectrum[:, :, band, :m]
            weights = torch.view_as_complex(self.weights[idx].contiguous())
            out[:, :, band, :m] = torch.einsum("bixy,xyio->boxy", values, weights)
        return self.local(x) + torch.fft.irfft2(out, s=x.shape[-2:])


class FNO(nn.Sequential):
    def __init__(self, w):
        super().__init__(nn.Conv2d(3, w, 1), FourierLayer(w), nn.GELU(),
                         FourierLayer(w), nn.GELU(), FourierLayer(w), nn.GELU(), FourierLayer(w),
                         nn.Conv2d(w, 2*w, 1), nn.GELU(), nn.Conv2d(2*w, 1, 1))


def double_conv(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.enc1, self.enc2 = double_conv(3, w), double_conv(w, 2*w)
        self.center = double_conv(2*w, 4*w)
        self.up2 = nn.ConvTranspose2d(4*w, 2*w, 2, stride=2)
        self.dec2 = double_conv(4*w, 2*w)
        self.up1 = nn.ConvTranspose2d(2*w, w, 2, stride=2)
        self.dec1 = double_conv(2*w, w)
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.center(F.max_pool2d(b, 2))
        d = self.dec2(torch.cat((b, self.up2(c)), dim=1))
        return self.out(self.dec1(torch.cat((a, self.up1(d)), dim=1)))


class Reference(nn.Module):
    def __init__(self, family, width):
        super().__init__()
        self.config = ReferenceConfig(family, width)
        if family == "Transolver":
            self.net = Model(space_dim=2, n_layers=4, n_hidden=width, n_head=4,
                             mlp_ratio=2, slice_num=32, H=32, W=32)
        else:
            self.net = {"FNO": FNO, "U-Net": UNet}[family](width)

    def unique_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x):
        if self.config.family == "Transolver":
            return self.net(x[:, :, :2], x[:, :, 2:])
        grid = x.transpose(1, 2).reshape(len(x), 3, 32, 32)
        return self.net(grid).flatten(2).transpose(1, 2)
