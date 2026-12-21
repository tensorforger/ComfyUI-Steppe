"""
Two-level ("pyramid") tiling of the AyVAE networks for images of any size in bounded VRAM.

Every AyVAE network is local and splits into a cheap low resolution part with window attention and a large
receptive field, and an expensive high resolution part made of convolutions with a small receptive field:

    decoders: low (latent resolution, outer tiles)  ->  high (upsampling, inner tiles, 4-7 cell halo)
    encoders: stem (full -> 1/8 resolution, inner tiles, 6 cell halo)  ->  tail (1/8 resolution, outer tiles)

Outer tiles are large, start on the 8 cell window grid and carry the large halo on the cheap part only; inner tiles
carry the small halo on the expensive part and always have the same shape (at the image border they shift inward
instead of shrinking), which keeps torch.compile at a single shape. Results equal the untiled networks up to
floating point rounding. Decoded tiles stream to CPU memory through pinned staging buffers while the GPU continues.
"""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import torch

WINDOW_CELLS = 8
COMPRESSION = 8


@dataclass(frozen=True)
class Span:
    """One axis of a tile: the core it produces and the input region it reads, in latent cells."""

    core_start: int
    core_end: int
    start: int
    end: int


def axis_cores(start: int, end: int, step: int) -> list[tuple[int, int]]:
    """Splits [start, end) into the fewest cores of at most `step` cells, all of (nearly) equal size."""
    length = end - start
    count = -(-length // step)
    size = -(-length // count)
    return [(start + index * size, min(end, start + (index + 1) * size)) for index in range(count)]


def inner_spans(cores: list[tuple[int, int]], halo: int, limit: int) -> list[Span]:
    """
    Input regions of the cores, all of the same length min(limit, largest core + 2 * halo) inside [0, limit), each
    containing its core plus `halo` cells (cut at the border): at the border the region shifts inward.
    """
    length = min(limit, max(end - start for start, end in cores) + 2 * halo)
    spans = []
    for start, end in cores:
        region = min(max(start - halo, 0), limit - length)
        spans.append(Span(start, end, region, region + length))
    return spans


def outer_spans(step: int, halo: int, limit: int) -> list[Span]:
    """Equal tiles of at most `step` cells over [0, limit); regions start on the 8 cell window grid."""
    spans = []
    for start, end in axis_cores(0, limit, step):
        region = max(0, start - halo) // WINDOW_CELLS * WINDOW_CELLS
        spans.append(Span(start, end, region, min(limit, end + halo)))
    return spans


def groups(items: list, size: int) -> list[list]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def crop(features, top: int, bottom: int, left: int, right: int, scale: int = 1):
    """Crops a tensor, a tuple of tensors (None entries kept) or None on its last two axes."""
    if features is None:
        return None
    if isinstance(features, tuple):
        return tuple(crop(item, top, bottom, left, right, scale) for item in features)
    return features[..., top * scale : bottom * scale, left * scale : right * scale]


class TileWriter:
    """
    Writes decoded tiles into the result: directly when the result is on the GPU, otherwise through pinned staging
    buffers: the device to host copy is asynchronous and a background thread moves each staged tile into the
    (strided) result, so neither blocks the GPU work of the next tiles.
    """

    SLOTS = 3

    def __init__(self, result: torch.Tensor) -> None:
        """result: [H, W, C] (channels last), CPU or CUDA"""
        self.result = result
        self.asynchronous = result.device.type == "cpu" and torch.cuda.is_available()
        self.staging: list[torch.Tensor | None] = [None] * self.SLOTS
        self.pending: list[Future | None] = [None] * self.SLOTS
        self.slot = 0
        self.worker = ThreadPoolExecutor(max_workers=1) if self.asynchronous else None

    def __call__(self, tile: torch.Tensor, top: int, left: int) -> None:
        """tile: [1, C, h, w] channels first, written at (top, left)"""
        values = tile[0].permute(1, 2, 0)
        height, width = values.shape[:2]
        if not self.asynchronous or tile.device.type != "cuda":
            self.result[top : top + height, left : left + width] = values.to(self.result.device)
            return
        if self.pending[self.slot] is not None:
            self.pending[self.slot].result()
        size = values.numel()
        buffer = self.staging[self.slot]
        if buffer is None or buffer.numel() < size:
            buffer = torch.empty(size, dtype=self.result.dtype, pin_memory=True)
            self.staging[self.slot] = buffer
        staged = buffer[:size].view(values.shape)
        staged.copy_(values, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self.pending[self.slot] = self.worker.submit(self.store, event, staged, top, left)
        self.slot = (self.slot + 1) % self.SLOTS

    def store(self, event: torch.cuda.Event, staged: torch.Tensor, top: int, left: int) -> None:
        event.synchronize()
        # grad modes are thread local: the caller may run under inference_mode (ComfyUI), the worker thread does not
        with torch.inference_mode(self.result.is_inference()):
            self.result[top : top + staged.shape[0], left : left + staged.shape[1]] = staged

    def finish(self) -> torch.Tensor:
        if self.worker is not None:
            for future in self.pending:
                if future is not None:
                    future.result()
            self.worker.shutdown()
        return self.result


def decode_tiles(
    *,
    low: Callable | None,
    high: Callable,
    codes_region: Callable[[int, int, int, int], torch.Tensor],
    height: int,
    width: int,
    low_halo: int,
    high_halo: int,
    outer: int,
    inner: int,
    write: Callable[[torch.Tensor, int, int], None],
    on_tile: Callable[[], None] | None = None,
) -> None:
    """
    args:
        low: raw codes [1, 48, h', w'] -> features at latent resolution (None: `high` reads the codes only)
        high: (features, raw codes) of one region -> [1, C, 8h', 8w']
        codes_region: (top, bottom, left, right) in cells -> raw codes [1, 48, bottom - top, right - left]
        height, width: latent size in cells
        outer, inner: outer (multiple of 8) and inner tile cores in cells
        write: (tile [1, C, 8h', 8w'], top, left in pixels) -> None
    """
    row_cores, column_cores = axis_cores(0, height, inner), axis_cores(0, width, inner)
    row_groups = groups(inner_spans(row_cores, high_halo, height), max(1, outer // inner))
    column_groups = groups(inner_spans(column_cores, high_halo, width), max(1, outer // inner))
    for row_tiles in row_groups:
        for column_tiles in column_groups:
            top, bottom = min(s.start for s in row_tiles), max(s.end for s in row_tiles)
            left, right = min(s.start for s in column_tiles), max(s.end for s in column_tiles)
            if low is not None:
                region_top = max(0, top - low_halo) // WINDOW_CELLS * WINDOW_CELLS
                region_left = max(0, left - low_halo) // WINDOW_CELLS * WINDOW_CELLS
                region_bottom, region_right = min(height, bottom + low_halo), min(width, right + low_halo)
                codes = codes_region(region_top, region_bottom, region_left, region_right)
                features = crop(low(codes), top - region_top, bottom - region_top, left - region_left, right - region_left)
                codes = crop(codes, top - region_top, bottom - region_top, left - region_left, right - region_left)
            else:
                codes = codes_region(top, bottom, left, right)
                features = None
            for row in row_tiles:
                for column in column_tiles:
                    if on_tile is not None:
                        on_tile()
                    y0, y1, x0, x1 = row.start - top, row.end - top, column.start - left, column.end - left
                    output = high(crop(features, y0, y1, x0, x1), crop(codes, y0, y1, x0, x1))
                    output = crop(
                        output,
                        row.core_start - row.start, row.core_end - row.start,
                        column.core_start - column.start, column.core_end - column.start,
                        COMPRESSION,
                    )
                    write(output, row.core_start * COMPRESSION, column.core_start * COMPRESSION)
            del features, codes


class FeatureStore:
    """
    Stem features of the whole image as separate tile cores: on the GPU when they fit the budget, otherwise in
    pinned CPU memory (asynchronous copies both ways), so every stem tile is computed exactly once.
    """

    def __init__(self, device: torch.device, offload: bool) -> None:
        self.device = device
        self.offload = offload and device.type == "cuda"
        self.tiles: list[tuple[Span, Span, torch.Tensor]] = []

    def put(self, rows: Span, columns: Span, core: torch.Tensor) -> None:
        if self.offload:
            stored = torch.empty(core.shape, dtype=core.dtype, pin_memory=True)
            stored.copy_(core, non_blocking=True)
        else:
            stored = core.contiguous()
        self.tiles.append((rows, columns, stored))

    def region(self, top: int, bottom: int, left: int, right: int) -> torch.Tensor:
        """[1, F, bottom - top, right - left] features of a region, assembled on the device"""
        result = None
        for rows, columns, stored in self.tiles:
            y0, y1 = max(top, rows.core_start), min(bottom, rows.core_end)
            x0, x1 = max(left, columns.core_start), min(right, columns.core_end)
            if y0 >= y1 or x0 >= x1:
                continue
            part = stored[..., y0 - rows.core_start : y1 - rows.core_start, x0 - columns.core_start : x1 - columns.core_start]
            if result is None:
                result = torch.empty(
                    *stored.shape[:2], bottom - top, right - left, dtype=stored.dtype, device=self.device
                ).contiguous(memory_format=torch.channels_last)
            result[..., y0 - top : y1 - top, x0 - left : x1 - left] = part.to(self.device, non_blocking=True)
        return result


def encode_tiles(
    *,
    stem: Callable,
    tail: Callable,
    pixel_region: Callable[[int, int, int, int], torch.Tensor],
    height: int,
    width: int,
    stem_halo: int,
    tail_halo: int,
    outer: int,
    inner: int,
    result: torch.Tensor,
    offload: bool = False,
    on_tile: Callable[[], None] | None = None,
) -> torch.Tensor:
    """
    Two phases: the stem on a global grid of equal inner tiles (each computed once, small halo), its features kept
    in a FeatureStore; then the tail on outer tiles aligned to the window grid (large halo, cheap).

    args:
        stem: pixels [1, C, 8h', 8w'] -> features [1, F, h', w']
        tail: features [1, F, h', w'] -> latents [1, L, h', w'], float32
        pixel_region: (top, bottom, left, right) in cells -> pixels of that region on the device
        height, width: latent size in cells
        offload: keep the stem features in pinned CPU memory instead of the device
        result: [1, L, height, width] float32, filled and returned
    """
    store = FeatureStore(result.device, offload)
    for row in inner_spans(axis_cores(0, height, inner), stem_halo, height):
        for column in inner_spans(axis_cores(0, width, inner), stem_halo, width):
            if on_tile is not None:
                on_tile()
            part = stem(pixel_region(row.start, row.end, column.start, column.end))
            store.put(row, column, crop(
                part,
                row.core_start - row.start, row.core_end - row.start,
                column.core_start - column.start, column.core_end - column.start,
            ))
    for rows in outer_spans(outer, tail_halo, height):
        for columns in outer_spans(outer, tail_halo, width):
            latents = tail(store.region(rows.start, rows.end, columns.start, columns.end))
            result[..., rows.core_start : rows.core_end, columns.core_start : columns.core_end] = crop(
                latents,
                rows.core_start - rows.start, rows.core_end - rows.start,
                columns.core_start - columns.start, columns.core_end - columns.start,
            )
    return result
