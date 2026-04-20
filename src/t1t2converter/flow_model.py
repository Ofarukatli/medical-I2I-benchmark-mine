import math

import torch
from torch import nn


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 2 and t.shape[1] == 1:
            t = t[:, 0]
        if t.ndim != 1:
            raise ValueError(f"Expected time tensor with shape [B], got {tuple(t.shape)}.")

        half_dim = self.dim // 2
        if half_dim == 0:
            return t[:, None]

        scale = math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, device=t.device, dtype=t.dtype) * -scale)
        args = t[:, None] * freqs[None, :]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return embedding


class TimeConditionedResBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.activation = nn.SiLU()
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.activation(self.norm1(x)))
        h = h + self.time_proj(time_embedding)[:, :, None, None]
        h = self.conv2(self.activation(self.norm2(h)))
        return h + self.skip(x)


class PairedFlowUNet(nn.Module):
    """A compact time-conditioned U-Net for paired grayscale flow matching.

    The model receives the current state x_t and the registered source image as
    separate tensors. They are concatenated internally so the source remains
    available throughout the ODE path, not just at t=0.
    """

    model_name = "paired-flow-unet"

    def __init__(
        self,
        image_channels: int = 1,
        base_channels: int = 64,
        time_dim: int = 256,
    ):
        super().__init__()
        if image_channels <= 0:
            raise ValueError("image_channels must be positive.")
        if base_channels <= 0:
            raise ValueError("base_channels must be positive.")

        self.image_channels = image_channels
        self.base_channels = base_channels
        self.time_dim = time_dim

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.input_conv = nn.Conv2d(image_channels * 2, c1, kernel_size=3, padding=1)

        self.enc1 = TimeConditionedResBlock2D(c1, c1, time_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)
        self.enc2 = TimeConditionedResBlock2D(c2, c2, time_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)
        self.enc3 = TimeConditionedResBlock2D(c3, c3, time_dim)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1)
        self.enc4 = TimeConditionedResBlock2D(c4, c4, time_dim)

        self.mid = TimeConditionedResBlock2D(c4, c4, time_dim)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=4, stride=2, padding=1)
        self.dec3 = TimeConditionedResBlock2D(c3 + c3, c3, time_dim)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1)
        self.dec2 = TimeConditionedResBlock2D(c2 + c2, c2, time_dim)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1)
        self.dec1 = TimeConditionedResBlock2D(c1 + c1, c1, time_dim)

        self.output = nn.Sequential(
            nn.GroupNorm(_group_count(c1), c1),
            nn.SiLU(),
            nn.Conv2d(c1, image_channels, kernel_size=3, padding=1),
        )

    def config(self) -> dict:
        return {
            "image_channels": self.image_channels,
            "base_channels": self.base_channels,
            "time_dim": self.time_dim,
        }

    def forward(self, x_t: torch.Tensor, source: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if x_t.shape != source.shape:
            raise ValueError(
                f"x_t and source must have the same shape, got {tuple(x_t.shape)} and {tuple(source.shape)}."
            )

        time_embedding = self.time_mlp(t.to(dtype=x_t.dtype))
        x = torch.cat([x_t, source], dim=1)

        x = self.input_conv(x)
        e1 = self.enc1(x, time_embedding)
        e2 = self.enc2(self.down1(e1), time_embedding)
        e3 = self.enc3(self.down2(e2), time_embedding)
        e4 = self.enc4(self.down3(e3), time_embedding)

        h = self.mid(e4, time_embedding)
        h = self.dec3(torch.cat([self.up3(h), e3], dim=1), time_embedding)
        h = self.dec2(torch.cat([self.up2(h), e2], dim=1), time_embedding)
        h = self.dec1(torch.cat([self.up1(h), e1], dim=1), time_embedding)
        return self.output(h)
