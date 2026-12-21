"""
Live preview of a tiled AyVAE decode: an area-downscaled copy of the image at display resolution, filled tile by tile.

Decoded tiles do not line up with the display pixels (a display pixel covers factor x factor image pixels), so the
canvas keeps per display pixel the sum and the count of the image pixels decoded so far. Every tile returns the
display rectangle it touched with the current means: pixels shared with a later tile are refined by it, and the
final canvas equals the area downscale of the whole image, without seams.
"""

import math

import torch
import torch.nn.functional as functional

PREVIEW_SIDE = 2048


class PreviewCanvas:
    def __init__(self, height: int, width: int, channels: int, device: torch.device, max_side: int = PREVIEW_SIDE) -> None:
        """
        args:
            height, width: image size in pixels
            channels: 3 (RGB) or 4 (RGBA); 3 channel tiles of an RGBA canvas are opaque
        """
        self.factor = max(1, math.ceil(max(height, width) / max_side))
        self.height, self.width, self.channels = height, width, channels
        self.rows, self.columns = math.ceil(height / self.factor), math.ceil(width / self.factor)
        self.sums = torch.zeros(channels, self.rows, self.columns, device=device)
        self.counts = torch.zeros(1, self.rows, self.columns, device=device)

    def add(self, tile: torch.Tensor, top: int, left: int) -> tuple[int, int, int, int]:
        """
        args:
            tile: [1, C, h, w] or [C, h, w], pixel_values: [0...1], placed at (top, left) of the image
        returns:
            (top, bottom, left, right) display rows and columns touched by the tile
        """
        if tile.ndim == 4:
            tile = tile[0]
        tile = tile.float()
        if tile.shape[0] < self.channels:
            tile = torch.cat((tile, tile.new_ones(self.channels - tile.shape[0], *tile.shape[1:])))
        tile = tile[: self.channels]
        factor = self.factor
        height, width = tile.shape[-2:]
        row_top, column_left = top // factor, left // factor
        row_bottom, column_right = math.ceil((top + height) / factor), math.ceil((left + width) / factor)
        padding = (
            left - column_left * factor, column_right * factor - left - width,
            top - row_top * factor, row_bottom * factor - top - height,
        )
        rows, columns = row_bottom - row_top, column_right - column_left
        sums = functional.pad(tile, padding).view(self.channels, rows, factor, columns, factor).sum((2, 4))
        counts = functional.pad(tile.new_ones(1, height, width), padding).view(1, rows, factor, columns, factor).sum((2, 4))
        self.sums[:, row_top:row_bottom, column_left:column_right] += sums
        self.counts[:, row_top:row_bottom, column_left:column_right] += counts
        return row_top, row_bottom, column_left, column_right

    def region(self, top: int, bottom: int, left: int, right: int) -> torch.Tensor:
        """
        returns:
            [bottom - top, right - left, C] uint8 means of the decoded pixels (0 where nothing is decoded yet)
        """
        means = self.sums[:, top:bottom, left:right] / self.counts[:, top:bottom, left:right].clamp_min(1)
        return (means * 255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0)

    def image(self) -> torch.Tensor:
        return self.region(0, self.rows, 0, self.columns)
