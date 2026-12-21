"""
AyVAE: the Steppe 2.0 image VAE. 8x spatial compression, 48 latent channels: 32 RGB channels followed by 16 opacity
(alpha) channels, produced by two independent encoders (RGB never reads alpha and the reverse). All networks are local
(bounded receptive field, no whole-image normalization), so tiled encoding and decoding with a halo is exact up to
floating point rounding, at any resolution and aspect ratio.

One file (`ayvae_2d.safetensors`) holds both encoders and three interchangeable decoders of the same latents:

    effort "high"   = teacher: full RGB decoder + full opacity decoder (best quality)
    effort "medium" = WiT: 10M joint window transformer decoder (~30x faster than the teacher)
    effort "low"    = preview: 0.6M convolutional decoder (~280x faster, composition previews)

Latent convention ("ayvae_v1", what ComfyUI LATENT tensors hold):

    rgb   = (raw_rgb   - rgb_center) / rgb_scale                (per channel statistics, unit scale)
    alpha = (raw_alpha - E(opaque))  / alpha_scale              (opaque-zero: an opaque image has alpha = 0)

E(opaque) is the raw response of the opacity encoder to a constant fully opaque plane of the same size (and tiling),
so encode(opaque) = 0 exactly and decode(alpha = 0) = opaque. RGB-only images therefore need no opacity encoder:
their latent is the RGB latent padded with 16 zero channels, and RGB-only decoding ignores the last 16 channels
(the teacher's RGB decoder never reads them).

    from steppe.ayvae import load_ayvae

    vae = load_ayvae("ayvae_2d.safetensors", device="cuda")
    latents = vae.encode(pixels, alpha)                          # [B, 3, H, W], [B, 1, H, W] in [0...1]
    rgb, alpha = vae.decode(latents, effort="high", decode_alpha=True)

Network code adapted from STDev (local KVAE-2D-3.0 derivative; KVAE: https://github.com/kandinskylab/kvae, MIT,
Copyright Kandinsky Lab).
"""

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from .ayvae_tiling import TileWriter, axis_cores, decode_tiles, encode_tiles

FORMAT = "ayvae"
FORMAT_VERSION = "1"
METADATA_KEY = "ayvae"
LATENT_FORMAT = "ayvae_v1"
LATENT_CHANNELS = 48
RGB_CHANNELS = 32
ALPHA_CHANNELS = 16
COMPRESSION = 8
WINDOW = 8
# exact context radius in latent cells: values beyond it do not change the output of a tile core
EFFORTS = {"low": "preview", "medium": "wit", "high": "teacher"}
DECODERS = ("teacher", "wit", "preview")
COMPONENTS = ("encoder", *DECODERS)
# reversible grayscale curve of the opacity VAE near 0 and 1
ALPHA_JOIN = 1 / 32


def to_gray(alpha: torch.Tensor) -> torch.Tensor:
    """
    args:
        alpha: [B, 1, H, W], signed opacity, pixel_values: [-1...1]
    returns:
        gray: [B, 1, H, W], signed gray with the 1/32 shoulder near both ends, same dtype
    """
    x = alpha.float().clamp(-1, 1)
    edge = x.sign() * (1 - 2 * (ALPHA_JOIN * (1 - ALPHA_JOIN) * (1 - x.abs())).sqrt())
    value = torch.where(x.abs() <= (1 - 2 * ALPHA_JOIN) / (1 - ALPHA_JOIN), x * (1 - ALPHA_JOIN), edge)
    return value.to(alpha.dtype)


def to_alpha(gray: torch.Tensor) -> torch.Tensor:
    """
    args:
        gray: [B, 1, H, W], unclipped signed gray
    returns:
        alpha: [B, 1, H, W], signed opacity, pixel_values: [-1...1], dtype: torch.float32
    """
    y = gray.float().clamp(-1, 1)
    edge = y.sign() * (1 - (1 - y.abs()).square() / (4 * ALPHA_JOIN * (1 - ALPHA_JOIN)))
    return torch.where(y.abs() <= 1 - 2 * ALPHA_JOIN, y / (1 - ALPHA_JOIN), edge)


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)


class ChannelAffine(nn.Module):
    """Per channel affine map (the calibrated replacement of GroupNorm that keeps the network local)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        args:
            features: [B, C, H, W]
        returns:
            features: [B, C, H, W], same dtype
        """
        return torch.addcmul(
            self.bias.to(features.dtype)[None, :, None, None],
            self.weight.to(features.dtype)[None, :, None, None],
            features,
        )


class SpatialNorm(nn.Module):
    """Affine normalization modulated per latent cell (decoder only)."""

    def __init__(self, channels: int, latent_channels: int) -> None:
        super().__init__()
        self.norm_layer = ChannelAffine(channels)
        self.conv_y = nn.Conv2d(latent_channels, channels, kernel_size=1)
        self.conv_b = nn.Conv2d(latent_channels, channels, kernel_size=1)

    def forward(self, features: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            features: [B, C, H, W], H and W multiples of the latent size
            latents: [B, L, h, w]
        returns:
            features: [B, C, H, W]
        """
        batch, channels, height, width = features.shape
        rows, cols = latents.shape[-2:]
        vertical, horizontal = height // rows, width // cols
        bias = self.conv_b(latents)[:, :, :, None, :, None]
        scale = self.conv_y(latents)[:, :, :, None, :, None]
        value = self.norm_layer(features).reshape(batch, channels, rows, vertical, cols, horizontal)
        return torch.addcmul(bias, value, scale).reshape(batch, channels, height, width)


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, latent_channels: int | None = None) -> None:
        """
        latent_channels: None for a plain affine norm, otherwise a spatial norm conditioned on the latent
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.nonlinearity = nn.SiLU()
        if latent_channels is None:
            self.norm1, self.norm2 = ChannelAffine(in_channels), ChannelAffine(out_channels)
        else:
            self.norm1 = SpatialNorm(in_channels, latent_channels)
            self.norm2 = SpatialNorm(out_channels, latent_channels)
        self.conv1 = conv3x3(in_channels, out_channels)
        self.conv2 = conv3x3(out_channels, out_channels)
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def norm(self, layer: nn.Module, features: torch.Tensor, latents: torch.Tensor | None) -> torch.Tensor:
        return layer(features, latents) if isinstance(layer, SpatialNorm) else layer(features)

    def forward(self, features: torch.Tensor, latents: torch.Tensor | None = None) -> torch.Tensor:
        """
        args:
            features: [B, C, H, W]
            latents: [B, L, h, w] or None
        returns:
            features: [B, D, H, W]
        """
        hidden = self.conv1(functional.silu(self.norm(self.norm1, features, latents), inplace=True))
        hidden = self.conv2(functional.silu(self.norm(self.norm2, hidden, latents), inplace=True))
        if self.in_channels != self.out_channels:
            features = self.nin_shortcut(features)
        return hidden.add_(features)


class WindowAttention(nn.Module):
    """Single head self attention in non-overlapping 8x8 windows aligned to the tensor origin."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = ChannelAffine(channels)
        self.q = nn.Conv2d(channels, channels, kernel_size=1)
        self.k = nn.Conv2d(channels, channels, kernel_size=1)
        self.v = nn.Conv2d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        args:
            features: [B, C, H, W]
        returns:
            features: [B, C, H, W]
        """
        batch, channels, height, width = features.shape
        grid = WINDOW
        rows, cols = (height + grid - 1) // grid, (width + grid - 1) // grid
        bottom, right = rows * grid - height, cols * grid - width
        values = self.norm(features)
        if bottom or right:
            values = functional.pad(values, (0, right, 0, bottom), mode="replicate")

        def project(layer: nn.Module) -> torch.Tensor:
            result = layer(values).reshape(batch, channels, rows, grid, cols, grid)
            return result.permute(0, 2, 4, 3, 5, 1).reshape(-1, 1, grid * grid, channels)

        attended = functional.scaled_dot_product_attention(project(self.q), project(self.k), project(self.v))
        placed = attended.view(batch, rows, cols, grid, grid, channels).transpose(2, 3)
        update = placed.reshape(batch, rows * grid, cols * grid, channels)[:, :height, :width]
        return features + self.proj_out(update.movedim(3, 1))


class MidBlock(nn.Module):
    def __init__(self, channels: int, latent_channels: int | None = None) -> None:
        super().__init__()
        self.block_1 = ResnetBlock(channels, channels, latent_channels)
        self.attn_1 = WindowAttention(channels)
        self.block_2 = ResnetBlock(channels, channels, latent_channels)

    def forward(self, features: torch.Tensor, latents: torch.Tensor | None = None) -> torch.Tensor:
        return self.block_2(self.attn_1(self.block_1(features, latents)), latents)


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.spatial_conv = conv3x3(channels, channels, stride=2)
        self.linear = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B, C, H, W] -> [B, C, H / 2, W / 2]"""
        return self.linear(self.spatial_conv(features).add_(functional.avg_pool2d(features, 2)))


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.spatial_conv = conv3x3(channels, channels)
        self.linear = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B, C, H, W] -> [B, C, 2H, 2W]"""
        enlarged = functional.interpolate(features, scale_factor=2, mode="nearest")
        mixed = self.spatial_conv(enlarged).add_(enlarged)
        del enlarged
        return self.linear(mixed)


WIDTH = 128
MULTIPLIERS = (1, 2, 4, 4)
RESIDUAL_BLOCKS = 2


class Encoder(nn.Module):
    """3 input channels -> 64 posterior parameters (32 means, 32 log variances) at 1/8 resolution."""

    def __init__(self, latent_channels: int = 32) -> None:
        super().__init__()
        self.nonlinearity = nn.SiLU()
        self.conv_in = conv3x3(3, WIDTH)
        input_multipliers = (MULTIPLIERS[0], *MULTIPLIERS)
        self.down = nn.ModuleList()
        for level in range(len(MULTIPLIERS)):
            block_in, block_out = WIDTH * input_multipliers[level], WIDTH * MULTIPLIERS[level]
            down = nn.Module()
            down.block = nn.ModuleList(
                ResnetBlock(block_in if index == 0 else block_out, block_out) for index in range(RESIDUAL_BLOCKS)
            )
            if level < len(MULTIPLIERS) - 1:
                down.downsample = Downsample(block_out)
            self.down.append(down)
        self.mid = MidBlock(block_out)
        self.norm_out = ChannelAffine(block_out)
        self.conv_out = conv3x3(block_out, 2 * latent_channels)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        args:
            pixels: [B, 3, H, W], pixel_values: [-1...1], H and W divisible by 8
        returns:
            parameters: [B, 64, H / 8, W / 8], same dtype
        """
        return self.tail(self.stem(pixels))

    def stem(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        Full to 1/8 resolution part (convolutions only, small receptive field: the expensive part of the encoder).

        args:
            pixels: [B, 3, H, W], pixel_values: [-1...1], H and W divisible by 8
        returns:
            features: [B, 512, H / 8, W / 8]
        """
        features = self.conv_in(pixels)
        for level, down in enumerate(self.down[:-1]):
            for block in down.block:
                features = block(features)
            features = down.downsample(features)
        return features

    def tail(self, features: torch.Tensor) -> torch.Tensor:
        """
        1/8 resolution part with window attention (large receptive field, cheap).

        args:
            features: [B, 512, h, w]
        returns:
            parameters: [B, 64, h, w]
        """
        for block in self.down[-1].block:
            features = block(features)
        features = self.mid(features)
        return self.conv_out(functional.silu(self.norm_out(features), inplace=True))


class Decoder(nn.Module):
    """32 latent channels -> 3 signed output channels at 8x resolution, every block modulated by the latent."""

    def __init__(self, latent_channels: int = 32) -> None:
        super().__init__()
        self.nonlinearity = nn.SiLU()
        block_in = WIDTH * MULTIPLIERS[-1]
        self.conv_in = conv3x3(latent_channels, block_in)
        self.mid = MidBlock(block_in)
        self.up = nn.ModuleList()
        for level in reversed(range(len(MULTIPLIERS))):
            block_out = WIDTH * MULTIPLIERS[level]
            up = nn.Module()
            up.block = nn.ModuleList()
            for _ in range(RESIDUAL_BLOCKS + 1):
                up.block.append(ResnetBlock(block_in, block_out, latent_channels))
                block_in = block_out
            if level != 0:
                up.upsample = Upsample(block_in)
            self.up.insert(0, up)
        self.norm_out = SpatialNorm(block_in, latent_channels)
        self.conv_out = conv3x3(block_in, 3)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, 32, h, w], raw codes
        returns:
            output: [B, 3, 8h, 8w], signed, unclipped, same dtype
        """
        return self.high(self.low(latents), latents)

    def low(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Latent resolution part with window attention (large receptive field, ~10% of the cost).

        args:
            latents: [B, 32, h, w], raw codes
        returns:
            features: [B, 512, h, w]
        """
        features = self.mid(self.conv_in(latents))
        for block in self.up[-1].block:
            features = block(features, latents)
        return features

    def high(self, features: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """
        Upsampling part (convolutions only, 7 latent cell receptive field, ~90% of the cost).

        args:
            features: [B, 512, h, w] from `low`
            latents: [B, 32, h, w], raw codes of the same region
        returns:
            output: [B, 3, 8h, 8w], signed, unclipped
        """
        features = self.up[-1].upsample(features)
        for level in reversed(range(len(MULTIPLIERS) - 1)):
            for block in self.up[level].block:
                features = block(features, latents)
            if level != 0:
                features = self.up[level].upsample(features)
        return self.conv_out(functional.silu(self.norm_out(features, latents), inplace=True))


class Projection(nn.Module):
    """Pointwise affine map plus a nonlinear residual."""

    def __init__(self, source: int, target: int, hidden: int = 64) -> None:
        super().__init__()
        self.linear = nn.Conv2d(source, target, 1)
        self.residual = nn.Sequential(nn.Conv2d(source, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, target, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features) + self.residual(features)


class GaussianProjection(nn.Module):
    """Reduces the 32 channel grayscale posterior of the opacity encoder to 16 channels."""

    def __init__(self) -> None:
        super().__init__()
        self.mean = Projection(32, ALPHA_CHANNELS)
        self.log_variance = nn.Conv2d(32, ALPHA_CHANNELS, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        args:
            features: [B, 64, h, w], grayscale encoder posterior parameters
        returns:
            means: [B, 16, h, w] (posterior means only, the log variances are not needed for inference)
        """
        return self.mean(features[:, :32])


class AyVAEEncoder(nn.Module):
    """
    Independent RGB and opacity encoders. Each splits into a stem (full to 1/8 resolution convolutions: most of the
    cost, STEM_HALO cells of context) and a tail (1/8 resolution with window attention: TAIL_HALO cells, tiles
    aligned to the 8 cell window grid).
    """

    STEM_HALO = 5
    TAIL_HALO = 16

    def __init__(self, alpha_only: bool = False) -> None:
        super().__init__()
        if not alpha_only:
            self.rgb = Encoder()
        self.alpha = nn.Sequential(Encoder(), GaussianProjection())

    @property
    def dtype(self) -> torch.dtype:
        return self.alpha[0].conv_in.weight.dtype

    def rgb_input(self, pixels: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] in [0...1] -> signed network input [B, 3, H, W], channels last"""
        return pixels.mul(2).sub(1).to(self.dtype).contiguous(memory_format=torch.channels_last)

    def alpha_input(self, alpha: torch.Tensor) -> torch.Tensor:
        """[B, 1, H, W] opacity in [0...1] -> signed gray network input [B, 3, H, W], channels last"""
        signed = alpha.mul(2).sub(1).to(self.dtype)
        return to_gray(signed).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)

    def stem_rgb(self, pixels: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] RGB in [0...1] -> [B, 512, H / 8, W / 8] features"""
        return self.rgb.stem(self.rgb_input(pixels))

    def tail_rgb(self, features: torch.Tensor) -> torch.Tensor:
        """[B, 512, h, w] -> raw RGB means [B, 32, h, w], dtype: torch.float32"""
        return self.rgb.tail(features).float()[:, :RGB_CHANNELS]

    def stem_alpha(self, alpha: torch.Tensor) -> torch.Tensor:
        """[B, 1, H, W] opacity in [0...1] -> [B, 512, H / 8, W / 8] features"""
        return self.alpha[0].stem(self.alpha_input(alpha))

    def tail_alpha(self, features: torch.Tensor) -> torch.Tensor:
        """[B, 512, h, w] -> raw opacity means [B, 16, h, w], dtype: torch.float32"""
        return self.alpha[1](self.alpha[0].tail(features)).float()

    def encode_rgb(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        args:
            pixels: [B, 3, H, W], pixel_values: [0...1], H and W divisible by 8
        returns:
            raw_means: [B, 32, H / 8, W / 8], dtype: torch.float32
        """
        return self.tail_rgb(self.stem_rgb(pixels))

    def encode_alpha(self, alpha: torch.Tensor) -> torch.Tensor:
        """
        args:
            alpha: [B, 1, H, W], opacity, pixel_values: [0...1], H and W divisible by 8
        returns:
            raw_means: [B, 16, H / 8, W / 8], dtype: torch.float32
        """
        return self.tail_alpha(self.stem_alpha(alpha))


class TeacherDecoder(nn.Module):
    """
    Independent full RGB and opacity decoders (effort "high"). Split into `low` (latent resolution, window attention,
    LOW_HALO cells, ~10% of the cost) and `high` (upsampling convolutions, HIGH_HALO cells, ~90% of the cost).
    """

    LOW_HALO = 16
    HIGH_HALO = 7

    def __init__(self) -> None:
        super().__init__()
        self.rgb = Decoder()
        self.alpha = nn.Sequential(Projection(ALPHA_CHANNELS, 32), Decoder())

    def split_codes(self, codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, 48, h, w] raw codes -> RGB codes [B, 32, h, w] and projected opacity codes [B, 32, h, w]"""
        codes = codes.to(self.rgb.conv_in.weight.dtype)
        rgb = codes[:, :RGB_CHANNELS].contiguous(memory_format=torch.channels_last)
        return rgb, codes[:, RGB_CHANNELS:].contiguous(memory_format=torch.channels_last)

    def low(self, codes: torch.Tensor, decode_alpha: bool) -> tuple:
        """
        args:
            codes: [B, 48, h, w], raw codes
        returns:
            features: RGB [B, 512, h, w] and opacity [B, 512, h, w] (None without decode_alpha)
        """
        rgb, alpha = self.split_codes(codes)
        return self.rgb.low(rgb), self.alpha[1].low(self.alpha[0](alpha)) if decode_alpha else None

    def high(self, features: tuple, codes: torch.Tensor, decode_alpha: bool) -> torch.Tensor:
        """
        args:
            features: from `low` for the same region
            codes: [B, 48, h, w], raw codes
        returns:
            rgba: [B, 3 or 4, 8h, 8w], RGB unclipped and opacity, pixel_values: [0...1], dtype: torch.float32
        """
        rgb_codes, alpha_codes = self.split_codes(codes)
        rgb = self.rgb.high(features[0], rgb_codes).float().add(1).mul(0.5)
        if not decode_alpha:
            return rgb
        gray = self.alpha[1].high(features[1], self.alpha[0](alpha_codes))
        return torch.cat((rgb, to_alpha(gray.float().mean(1, keepdim=True)).add(1).mul(0.5)), dim=1)

    def forward(self, codes: torch.Tensor, decode_alpha: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        args:
            codes: [B, 48, h, w], raw codes
        returns:
            rgb: [B, 3, 8h, 8w], pixel_values: [0...1] unclipped, dtype: torch.float32
            alpha: [B, 1, 8h, 8w], pixel_values: [0...1], dtype: torch.float32; None without decode_alpha
        """
        rgba = self.high(self.low(codes, decode_alpha), codes, decode_alpha)
        return rgba[:, :3], rgba[:, 3:] if decode_alpha else None


@dataclass(frozen=True)
class WitArchitecture:
    width: int = 384
    depth: int = 4
    middle: int = 192
    fine: int = 96


class LocalNorm(nn.LayerNorm):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Normalizes [B, C, H, W] over channels only."""
        return super().forward(features.movedim(1, -1)).movedim(-1, 1).to(features.dtype)


class Residual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            LocalNorm(width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1),
            LocalNorm(width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + 0.2 * self.branch(features)


class ShiftedWindow(nn.Module):
    """Shifted 8x8 window attention (QK RMS norm, 64 channel heads) and a spatial MLP; shift by zero padding."""

    def __init__(self, width: int, shift: int) -> None:
        super().__init__()
        self.shift = shift
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.project = nn.Linear(width, width)
        self.expand = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 3), nn.GELU())
        self.spatial = nn.Conv2d(width * 3, width * 3, 3, padding=1, groups=width * 3)
        self.reduce = nn.Linear(width * 3, width)

    # elements of the largest temporary per chunk (expanded MLP rows / attention bands): bounds the peak memory
    CHUNK_ELEMENTS = 1 << 25

    def attend(self, normed: torch.Tensor) -> torch.Tensor:
        """
        args:
            normed: [B, 8r, 8c, C], normalized and padded features of whole window rows
        returns:
            updates: [B, 8r, 8c, C]
        """
        batch, height, width, channels = normed.shape
        rows, columns = height // 8, width // 8
        windows = normed.view(batch, rows, 8, columns, 8, channels).transpose(2, 3).reshape(-1, 64, channels)
        query, key, value = self.qkv(windows).view(-1, 64, 3, channels // 64, 64).permute(2, 0, 3, 1, 4)
        attended = functional.scaled_dot_product_attention(
            functional.rms_norm(query, (64,)), functional.rms_norm(key, (64,)), value
        )
        updates = self.project(attended.transpose(1, 2).reshape(-1, 64, channels))
        updates = updates.view(batch, rows, columns, 8, 8, channels).transpose(2, 3)
        return updates.reshape(batch, height, width, channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Computed in bands of window rows (attention) and row chunks with a one row halo (spatial MLP), so only the
        input, the attention result and the output exist at full size.

        args:
            features: [B, C, H, W], C divisible by 64
        returns:
            features: [B, C, H, W], channels last
        """
        batch, channels, height, width = features.shape
        shift = self.shift
        source = features.movedim(1, -1)
        padded_width = width + shift + (-width - shift) % 8
        padded_height = height + shift + (-height - shift) % 8
        band = max(8, self.CHUNK_ELEMENTS // (batch * padded_width * channels * 4) // 8 * 8)
        hidden = torch.empty_like(source)
        for start in range(0, padded_height, band):
            end = min(start + band, padded_height)
            top, bottom = max(0, start - shift), min(height, end - shift)
            if top >= bottom:
                continue
            normed = functional.pad(
                self.norm(source[:, top:bottom]),
                (0, 0, shift, padded_width - width - shift, top + shift - start, end - (bottom + shift)),
            )
            updates = self.attend(normed)
            offset = top + shift - start
            hidden[:, top:bottom] = source[:, top:bottom] + 0.2 * updates[:, offset : offset + bottom - top, shift : shift + width]
            del normed, updates
        output = torch.empty_like(source)
        rows = max(1, self.CHUNK_ELEMENTS // (batch * width * channels * 3))
        for top in range(0, height, rows):
            bottom = min(top + rows, height)
            low, high = max(0, top - 1), min(height, bottom + 1)
            expanded = self.expand(hidden[:, low:high])
            mixed = expanded + self.spatial(expanded.movedim(-1, 1)).movedim(1, -1)
            mixed = mixed[:, top - low : top - low + bottom - top]
            output[:, top:bottom] = hidden[:, top:bottom] + 0.2 * self.reduce(mixed)
            del expanded, mixed
        return output.movedim(-1, 1)


class WitDecoder(nn.Sequential):
    """Joint 48 -> RGBA window transformer decoder with three 2x pixel shuffles (effort "medium")."""

    def __init__(self, architecture: WitArchitecture = WitArchitecture()) -> None:
        width, middle, fine = architecture.width, architecture.middle, architecture.fine
        super().__init__(
            nn.Conv2d(LATENT_CHANNELS, width, 1),
            nn.Sequential(*(ShiftedWindow(width, 4 * (index % 2)) for index in range(architecture.depth))),
            nn.Conv2d(width, middle * 4, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(middle),
            nn.Conv2d(middle, fine * 4, 3, padding=1),
            nn.PixelShuffle(2),
            Residual(fine),
            nn.Conv2d(fine, 4 * 4, 3, padding=1),
            nn.PixelShuffle(2),
        )
        self.middle = middle
        self.condition = nn.Conv2d(LATENT_CHANNELS, 2 * (middle + fine), 1)

    @staticmethod
    def modulate(features: torch.Tensor, parameters: torch.Tensor, scale: int) -> torch.Tensor:
        """Broadcasts [B, 2C, h, w] bias and gain over [B, C, s*h, s*w] features."""
        batch, channels, height, width = features.shape
        rows, cols = parameters.shape[-2:]
        shift, gain = parameters.chunk(2, dim=1)
        tiles = features.reshape(batch, channels, rows, scale, cols, scale)
        values = torch.addcmul(shift[:, :, :, None, :, None], tiles, 1 + gain[:, :, :, None, :, None])
        return values.reshape(batch, channels, height, width).contiguous(memory_format=torch.channels_last)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """
        args:
            codes: [B, 48, h, w], raw codes
        returns:
            output: [B, 4, 8h, 8w], signed RGB and signed gray
        """
        return self.head(self.trunk(codes), codes)

    def trunk(self, codes: torch.Tensor) -> torch.Tensor:
        """[B, 48, h, w] raw codes -> [B, 384, h, w]: window transformer blocks (16 cell receptive field)"""
        return self[1](self[0](codes))

    def head(self, hidden: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """[B, 384, h, w] trunk features and raw codes -> [B, 4, 8h, 8w] (convolutions, 4 cell receptive field)"""
        low, high = self.condition(codes).tensor_split((2 * self.middle,), dim=1)
        middle = self[4](self.modulate(self[3](self[2](hidden)), low, 2))
        fine = self[7](self.modulate(self[6](self[5](middle)), high, 4))
        return self[9](self[8](fine))


class PreviewDecoder(nn.Sequential):
    """Five convolutions and three 2x pixel shuffles (effort "low")."""

    def __init__(self, width: int = 128, middle: int = 64, fine: int = 32) -> None:
        super().__init__(
            nn.Conv2d(LATENT_CHANNELS, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, 4 * middle, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
            nn.Conv2d(middle, 4 * fine, 3, padding=1), nn.PixelShuffle(2), nn.SiLU(),
            nn.Conv2d(fine, 4 * 4, 3, padding=1), nn.PixelShuffle(2),
        )


class JointDecoder(nn.Module):
    """
    Wraps a joint RGBA decoder (WiT or preview) with the teacher's interface. WiT splits into the trunk (`low`, window
    blocks, LOW_HALO cells) and the head (`high`, HIGH_HALO cells); the preview has only `high`.
    """

    HIGH_HALO = 4

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network
        self.LOW_HALO = 16 if hasattr(network, "trunk") else 0

    def cast(self, codes: torch.Tensor) -> torch.Tensor:
        return codes.to(self.network[0].weight.dtype).contiguous(memory_format=torch.channels_last)

    def low(self, codes: torch.Tensor, decode_alpha: bool) -> torch.Tensor | None:
        """[B, 48, h, w] raw codes -> trunk features [B, 384, h, w]; None for the preview"""
        if not hasattr(self.network, "trunk"):
            return None
        return self.network.trunk(self.cast(codes))

    def high(self, features: torch.Tensor | None, codes: torch.Tensor, decode_alpha: bool) -> torch.Tensor:
        """
        returns:
            rgba: [B, 3 or 4, 8h, 8w], RGB unclipped and opacity, pixel_values: [0...1], dtype: torch.float32
        """
        codes = self.cast(codes)
        raw = (self.network(codes) if features is None else self.network.head(features, codes)).float()
        rgb = raw[:, :3].add(1).mul(0.5)
        if not decode_alpha:
            return rgb
        return torch.cat((rgb, to_alpha(raw[:, 3:]).add(1).mul(0.5)), dim=1)

    def forward(self, codes: torch.Tensor, decode_alpha: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        rgba = self.high(self.low(codes, decode_alpha), codes, decode_alpha)
        return rgba[:, :3], rgba[:, 3:] if decode_alpha else None


def build_component(name: str) -> nn.Module:
    if name == "encoder":
        return AyVAEEncoder()
    if name == "teacher":
        return TeacherDecoder()
    if name == "wit":
        return JointDecoder(WitDecoder())
    if name == "preview":
        return JointDecoder(PreviewDecoder())
    raise ValueError(f"Unknown AyVAE component {name}")


# file key prefix of every component; JointDecoder's `network.` level is not stored
FILE_PREFIXES = {
    "encoder": "encoder.",
    "teacher": "decoder.teacher.",
    "wit": "decoder.wit.",
    "preview": "decoder.preview.",
}


def component_state(weights: dict[str, torch.Tensor], name: str) -> dict[str, torch.Tensor]:
    prefix = FILE_PREFIXES[name]
    inner = "network." if name in ("wit", "preview") else ""
    return {inner + key[len(prefix):]: value for key, value in weights.items() if key.startswith(prefix)}


def read_metadata(path: str) -> dict:
    with safe_open(path, framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
    if METADATA_KEY not in metadata:
        raise ValueError(f"{path} is not an AyVAE file")
    info = json.loads(metadata[METADATA_KEY])
    if info.get("format") != FORMAT or info.get("latent_format") != LATENT_FORMAT:
        raise ValueError(f"Unsupported AyVAE file format in {path}")
    return info


# peak activation bytes (bf16) of the tiled parts, measured on an RTX 5090, per pixel of the input (encoder stem) or
# output (decoder high parts) region, per latent cell (low parts / tails) and per feature cell kept between levels
MEMORY_PER_PIXEL = {"encoder": 1100, "teacher": 1750, "teacher_alpha": 1770, "wit": 310, "preview": 120}
MEMORY_PER_CELL = {"encoder": 9500, "teacher": 9600, "teacher_alpha": 10700, "wit": 2400, "preview": 0}
# fixed part of the low resolution peak (chunk temporaries of the WiT window blocks)
MEMORY_FIXED = {"encoder": 0, "teacher": 0, "teacher_alpha": 0, "wit": 300 * 2**20, "preview": 0}
FEATURE_BYTES_PER_CELL = {"encoder": 1024, "teacher": 1024, "teacher_alpha": 2048, "wit": 768, "preview": 0}
# torch.compile fuses intermediates of the high resolution parts: measured 0.70-0.78 of the eager peak
COMPILED_MEMORY = 0.8
# share of the budget for the inner (high resolution) tiles
INNER_SHARE = 0.6
# tile cores (cells) beyond which larger tiles barely change the speed
MAX_INNER = 256
MAX_OUTER = 1024
# margin of cells around the borders of the opaque reference canvas (>= the encoder receptive field)
CANVAS_MARGIN = 32


@dataclass(frozen=True)
class TilePlan:
    outer: int
    inner: int


def plan_tiles(
    kind: str, budget: float, inner_halo: int, outer_halo: int, tile_size: int | None, compiled: bool = False
) -> TilePlan:
    """
    Picks tile cores (cells) for a memory budget in bytes: the inner tile from the high resolution part, the outer
    tile from the low resolution part and the features kept between the two levels. tile_size (pixels) forces the
    inner core.
    """
    if tile_size:
        inner = max(8, tile_size // COMPRESSION)
    else:
        inner = MAX_INNER
        per_pixel = MEMORY_PER_PIXEL[kind] * (COMPILED_MEMORY if compiled else 1)
        while inner > 16 and per_pixel * ((inner + 2 * inner_halo) * COMPRESSION) ** 2 > INNER_SHARE * budget:
            inner -= 8
    outer = MAX_OUTER
    while outer > 64:
        cells = (outer + 2 * (outer_halo + inner_halo) + WINDOW) ** 2
        low = MEMORY_PER_CELL[kind] * cells + MEMORY_FIXED[kind]
        if low <= 0.6 * budget and FEATURE_BYTES_PER_CELL[kind] * cells <= 0.25 * budget:
            break
        outer -= 64
    return TilePlan(outer=max(outer, 64), inner=inner)


def memory_wanted(kind: str, height: int, width: int, compiled: bool = False) -> float:
    """
    Activation bytes for the largest useful tiles of an image of height x width latent cells (what a memory manager
    should free before a call); smaller budgets work with smaller tiles.
    """
    inner = min(MAX_INNER, max(height, width))
    per_pixel = MEMORY_PER_PIXEL[kind] * (COMPILED_MEMORY if compiled else 1)
    high = per_pixel * (min(height, inner + 16) * min(width, inner + 16) * COMPRESSION**2) / INNER_SHARE
    cells = min(height, MAX_OUTER + 48) * min(width, MAX_OUTER + 48)
    low = (MEMORY_PER_CELL[kind] * cells + MEMORY_FIXED[kind]) / 0.6
    return max(high, low)


def opaque_axis(length: int) -> tuple[int, torch.Tensor]:
    """
    Canvas length and index map for one axis of the opaque reference: cells within CANVAS_MARGIN of a border map to
    the same position relative to that border on a small canvas with the same length modulo 8 (window grid),
    interior cells to the canvas middle (all interior cells of a constant plane are equal).
    """
    if length <= 2 * CANVAS_MARGIN + WINDOW:
        return length, torch.arange(length)
    canvas = 2 * CANVAS_MARGIN + length % WINDOW
    index = torch.arange(length)
    index = torch.where(index < CANVAS_MARGIN, index, torch.where(index >= length - CANVAS_MARGIN, index - length + canvas, CANVAS_MARGIN))
    return canvas, index


def dense(values):
    """Contiguous channels last copies of tile inputs (cropped views): one memory layout per shape for torch.compile."""
    if values is None:
        return None
    if isinstance(values, tuple):
        return tuple(dense(item) for item in values)
    return values.contiguous(memory_format=torch.channels_last)


class CompiledCall:
    """torch.compile of one function with eager fallback when compilation fails (missing Triton etc.)."""

    def __init__(self, function: Callable) -> None:
        self.function = function
        self.compiled = torch.compile(function, dynamic=False)
        self.enabled = True

    def __call__(self, *args):
        if self.enabled:
            try:
                return self.compiled(*dense(args))
            except torch.OutOfMemoryError:
                raise
            except Exception as error:
                self.enabled = False
                logging.getLogger("steppe").warning("AyVAE: torch.compile failed, running eagerly (%s)", error)
        return self.function(*args)


class AyVAE:
    """
    All AyVAE components (encoder pair, teacher, WiT and preview decoders) with the latent convention and two-level
    tiling (`ayvae_tiling`). Components stay on their current device: move them with `to(device)` or through a
    memory manager (`components`).
    """

    def __init__(self, components: dict[str, nn.Module], info: dict) -> None:
        self.components = components
        self.info = info
        self.rgb_center = torch.tensor(info["rgb_center"], dtype=torch.float32).view(1, RGB_CHANNELS, 1, 1)
        self.rgb_scale = torch.tensor(info["rgb_scale"], dtype=torch.float32).view(1, RGB_CHANNELS, 1, 1)
        self.alpha_scale = torch.tensor(info["alpha_scale"], dtype=torch.float32).view(1, ALPHA_CHANNELS, 1, 1)
        # opaque reference canvases [1, 16, h, w] (CPU, float32) by canvas size
        self.opaque_canvases: dict[tuple[int, int], torch.Tensor] = {}
        # called before every tile (progress bars, interruption), optional
        self.tile_callback: Callable[[], None] | None = None
        # bytes of activation memory the tiles may use; None = free device memory (CUDA) at call time
        self.memory_budget: float | None = None
        self.compiled: dict[str, Callable] | None = None

    @property
    def encoder(self) -> AyVAEEncoder:
        return self.components["encoder"]

    def to(self, device: str | torch.device) -> "AyVAE":
        for component in self.components.values():
            component.to(device)
        return self

    def device(self, name: str) -> torch.device:
        return next(self.components[name].parameters()).device

    def enable_compile(self) -> None:
        """torch.compile the expensive high resolution parts (inner tiles have a single shape); ~20-25% faster."""
        if self.compiled is None:
            self.compiled = {}

    def function(self, key: str, function: Callable) -> Callable:
        if self.compiled is None:
            return function
        if key not in self.compiled:
            self.compiled[key] = CompiledCall(function)
        return self.compiled[key]

    def budget(self, device: torch.device) -> float:
        if self.memory_budget is not None:
            return self.memory_budget
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            return max(256 * 2**20, free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) - 512 * 2**20)
        return 8 * 2**30

    def plan(self, kind: str, device: torch.device, tile_size: int | None, height: int, width: int) -> TilePlan:
        """Tile plan of an encode ("encoder") or decode (decoder name, "teacher_alpha") of a latent size in cells."""
        if tile_size is None:
            return TilePlan(outer=max(height, width) + WINDOW, inner=max(height, width))
        if kind == "encoder":
            halos = (AyVAEEncoder.STEM_HALO, AyVAEEncoder.TAIL_HALO)
        else:
            decoder = self.components["teacher" if kind == "teacher_alpha" else kind]
            halos = (decoder.HIGH_HALO, decoder.LOW_HALO)
        return plan_tiles(kind, self.budget(device), *halos, tile_size, self.compiled is not None)

    def tile_count(self, kind: str, device: torch.device, tile_size: int | None, height: int, width: int) -> int:
        """Number of inner tiles (progress steps) of one image."""
        inner = self.plan(kind, device, tile_size, height, width).inner
        return len(axis_cores(0, height, inner)) * len(axis_cores(0, width, inner))

    def needs_opaque_reference(self, height: int, width: int) -> bool:
        return (opaque_axis(height)[0], opaque_axis(width)[0]) not in self.opaque_canvases

    def opaque_region(self, height: int, width: int, top: int, bottom: int, left: int, right: int, device: torch.device) -> torch.Tensor:
        """
        returns:
            raw opacity means of a constant opaque plane of `height` x `width` cells, cropped to the region:
            [1, 16, bottom - top, right - left], dtype: torch.float32
        """
        (rows, row_index), (columns, column_index) = opaque_axis(height), opaque_axis(width)
        key = (rows, columns)
        if key not in self.opaque_canvases:
            ones = torch.ones(1, 1, rows * COMPRESSION, columns * COMPRESSION, device=self.device("encoder"))
            self.opaque_canvases[key] = self.encoder.encode_alpha(ones).cpu()
        canvas = self.opaque_canvases[key].to(device)
        return canvas[:, :, row_index[top:bottom].to(device)][:, :, :, column_index[left:right].to(device)]

    @torch.no_grad()
    def encode(
        self, pixels: torch.Tensor, alpha: torch.Tensor | None = None, tile_size: int | None = 0
    ) -> torch.Tensor:
        """
        args:
            pixels: [B, 3, H, W], straight (not premultiplied) RGB, pixel_values: [0...1], H and W divisible by 8;
                any device and strides (e.g. a channels last view of a ComfyUI image on the CPU)
            alpha: [B, 1, H, W], opacity, pixel_values: [0...1]; None = opaque (alpha latent channels are zero)
            tile_size: inner tile core in pixels; 0 = automatic from the memory budget; None = untiled
        returns:
            latents: [B, 48, H / 8, W / 8], "ayvae_v1" convention, dtype: torch.float32, on the encoder device
        """
        if pixels.ndim != 4 or pixels.shape[1] != 3 or pixels.shape[2] % COMPRESSION or pixels.shape[3] % COMPRESSION:
            raise ValueError("Expected [B, 3, H, W] RGB with H and W divisible by 8")
        device = self.device("encoder")
        batch, _, height, width = pixels.shape
        height, width = height // COMPRESSION, width // COMPRESSION
        latents = torch.zeros(batch, LATENT_CHANNELS, height, width, device=device)
        encoder = self.encoder
        budget = self.budget(device)
        plan = self.plan("encoder", device, tile_size, height, width)

        def run(source: torch.Tensor, stem: Callable, tail: Callable, channels: int) -> torch.Tensor:
            def region(top: int, bottom: int, left: int, right: int) -> torch.Tensor:
                values = source[..., top * COMPRESSION : bottom * COMPRESSION, left * COMPRESSION : right * COMPRESSION]
                return values.to(device=device, dtype=torch.float32, non_blocking=True)

            result = torch.empty(1, channels, height, width, device=device)
            feature_bytes = FEATURE_BYTES_PER_CELL["encoder"] * height * width
            return encode_tiles(
                stem=stem, tail=tail, pixel_region=region, height=height, width=width,
                stem_halo=encoder.STEM_HALO, tail_halo=encoder.TAIL_HALO, outer=plan.outer, inner=plan.inner,
                result=result, offload=feature_bytes > 0.25 * budget, on_tile=self.tile_callback,
            )

        for index in range(batch):
            rgb = run(pixels[index : index + 1], self.function("stem_rgb", encoder.stem_rgb), encoder.tail_rgb, RGB_CHANNELS)
            latents[index, :RGB_CHANNELS] = ((rgb - self.rgb_center.to(device)) / self.rgb_scale.to(device))[0]
            if alpha is None or bool((alpha[index] >= 1).all()):
                continue
            sample = alpha[index : index + 1].clamp(0, 1)
            raw = run(sample, self.function("stem_alpha", encoder.stem_alpha), encoder.tail_alpha, ALPHA_CHANNELS)
            opaque = self.opaque_region(height, width, 0, height, 0, width, device)
            latents[index, RGB_CHANNELS:] = ((raw - opaque) / self.alpha_scale.to(device))[0]
        return latents

    @torch.no_grad()
    def decode(
        self,
        latents: torch.Tensor,
        effort: str = "high",
        decode_alpha: bool = False,
        tile_size: int | None = 0,
        output_device: str | torch.device | None = None,
        observer: Callable[[int, torch.Tensor, int, int], None] | None = None,
        assemble: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Decode to separate channels-first RGB and optional opacity views. See decode_image for options."""
        result = self.decode_image(latents, effort, decode_alpha, tile_size, output_device, observer, assemble)
        if result is None:
            return None, None
        images = result.permute(0, 3, 1, 2)
        return images[:, :3], images[:, 3:] if decode_alpha else None

    @torch.no_grad()
    def decode_image(
        self,
        latents: torch.Tensor,
        effort: str = "high",
        decode_alpha: bool = False,
        tile_size: int | None = 0,
        output_device: str | torch.device | None = None,
        observer: Callable[[int, torch.Tensor, int, int], None] | None = None,
        assemble: bool = True,
    ) -> torch.Tensor | None:
        """
        args:
            latents: [B, 48, h, w], "ayvae_v1" convention, any device
            effort: "low" (preview), "medium" (WiT) or "high" (teacher)
            decode_alpha: also decode the opacity; with the teacher, RGB-only decoding skips the opacity decoder
            tile_size: inner tile core in pixels; 0 = automatic from the memory budget; None = untiled
            output_device: where the images are assembled (e.g. "cpu" for very large images); None = decoder device
            observer: called as observer(index, tile, top, left) for every decoded tile, tile: [1, 3 or 4, h, w] on
                the decoder device, pixel_values: [0...1]; used by live previews
            assemble: False = only pass the tiles to the observer, do not allocate the images (returns None)
        returns:
            image: [B, 8h, 8w, 3 or 4], straight RGB or RGBA in [0...1], dtype: torch.float32
        """
        if latents.ndim != 4 or latents.shape[1] != LATENT_CHANNELS:
            raise ValueError(f"Expected [B, 48, h, w] AyVAE latents, got {tuple(latents.shape)}")
        name = EFFORTS[effort]
        decoder = self.components[name]
        device = self.device(name)
        output_device = torch.device(output_device) if output_device is not None else device
        batch, _, height, width = latents.shape
        opaque = name == "teacher" and decode_alpha and not bool(latents[:, RGB_CHANNELS:].any())
        if opaque:
            decode_alpha = False
        # the joint decoders read all 48 channels even for RGB output; the teacher RGB decoder reads only RGB
        with_opacity = decode_alpha or name != "teacher"
        channels = 4 if decode_alpha or opaque else 3
        result = None
        if assemble:
            result = torch.empty(
                batch, height * COMPRESSION, width * COMPRESSION, channels,
                dtype=torch.float32, device=output_device,
            )
            if opaque:
                result[..., 3] = 1
        kind = "teacher_alpha" if name == "teacher" and decode_alpha else name
        plan = self.plan(kind, device, tile_size, height, width)
        rgb_scale, rgb_center = self.rgb_scale.to(device), self.rgb_center.to(device)
        alpha_scale = self.alpha_scale.to(device)
        high = self.function(f"high_{name}_{decode_alpha}", lambda features, codes: decoder.high(features, codes, decode_alpha))
        low = None if decoder.LOW_HALO == 0 else (lambda codes: decoder.low(codes, decode_alpha))
        for index in range(batch):
            sample = latents[index : index + 1]

            def codes_region(top: int, bottom: int, left: int, right: int) -> torch.Tensor:
                values = sample[..., top:bottom, left:right].to(device=device, dtype=torch.float32, non_blocking=True)
                rgb = values[:, :RGB_CHANNELS] * rgb_scale + rgb_center
                alpha = values[:, RGB_CHANNELS:] * alpha_scale
                if with_opacity:
                    alpha = alpha + self.opaque_region(height, width, top, bottom, left, right, device)
                return torch.cat((rgb, alpha), dim=1)

            writer = TileWriter(result[index, ..., : 4 if decode_alpha else 3]) if assemble else None

            def write(tile: torch.Tensor, top: int, left: int) -> None:
                tile = tile.clamp(0, 1)
                if observer is not None:
                    observer(index, tile, top, left)  # noqa: B023 (called within this iteration)
                if writer is not None:
                    writer(tile, top, left)  # noqa: B023

            decode_tiles(
                low=low, high=high, codes_region=codes_region, height=height, width=width,
                low_halo=decoder.LOW_HALO, high_halo=decoder.HIGH_HALO, outer=plan.outer, inner=plan.inner,
                write=write, on_tile=self.tile_callback,
            )
            if writer is not None:
                writer.finish()
        return result


def load_components(path: str, names: tuple[str, ...] = COMPONENTS, dtype: torch.dtype = torch.bfloat16) -> dict[str, nn.Module]:
    weights = load_file(path)
    components = {}
    for name in names:
        with torch.device("meta"):
            module = build_component(name)
        module.load_state_dict(component_state(weights, name), strict=True, assign=True)
        components[name] = module.to(dtype=dtype, memory_format=torch.channels_last).requires_grad_(False).eval()
    return components


def load_ayvae(path: str, device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16) -> AyVAE:
    info = read_metadata(path)
    return AyVAE(load_components(path, dtype=dtype), info).to(device)


def alpha_rms_scale(center: list[float], scale: list[float], opaque: list[float]) -> list[float]:
    """
    Root mean square of the opaque-shifted opacity codes from the population moments of the raw codes:
    E[(x - u)^2] = var + (mean - u)^2.
    """
    return [math.sqrt(s * s + (c - u) ** 2) for c, s, u in zip(center, scale, opaque, strict=True)]
