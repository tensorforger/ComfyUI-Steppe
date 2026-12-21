"""
ComfyUI nodes of AyVAE, the Steppe 2.0 RGBA image VAE (8x, 48 channels: 32 RGB + 16 opacity). Unlike the built-in
VAE nodes they tile by default with two-level tiling (exact: the networks are local) that fits images of any size
into a small VRAM budget (4 GB cards included) and assembles the result in system RAM, pick one of three decoders by
effort and handle opacity explicitly. The model file lives in models/vae and is downloaded from Hugging Face on
first use.

With decode_alpha enabled, the IMAGE output is straight RGBA and the separate MASK follows ComfyUI's Load Image
convention (mask = 1 - alpha). In the latent, an opaque image has all-zero opacity channels, so encoding without
alpha pads zeros and RGB-only decoding ignores them.
"""

import base64
import io
import itertools
import logging
import math
import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import comfy.model_management
import comfy.utils
import folder_paths
import torch
import torch.nn.functional as functional
from safetensors import safe_open

from .nodes import DTYPES, make_patcher, resolve_dtype
from .steppe import ayvae as codec
from .steppe import catalog
from .steppe.ayvae_preview import PreviewCanvas

try:
    from server import PromptServer
except ImportError:  # outside ComfyUI (tests)
    PromptServer = None

logger = logging.getLogger("steppe")

CATEGORY = "Steppe/AyVAE"
AYVAE_TYPE = "AYVAE"
VAE_FOLDER_NAME = "vae"
AYVAE_ENTRY = catalog.CatalogEntry(
    file_name="ayvae_2d.safetensors",
    repository="TensorForger/AyVAE-2D",
    latent_space=codec.LATENT_FORMAT,
    kind="vae",
    version="1.0",
    description="AyVAE 1.0: encoders + teacher, WiT and preview decoders in one file.",
)
# VRAM kept free for other allocations (CUDA kernels, fragmentation) when sizing the tiles
RESERVE = 384 * 2**20
# most VRAM requested from ComfyUI's model management for one call (larger tiles barely change the speed)
MAX_REQUEST = 6 * 2**30
TILE_SIZE_TOOLTIP = (
    "0 = automatic (default): the largest tiles that fit the free VRAM. Otherwise the core of the expensive inner "
    "tiles in pixels. Tiling is exact (every tile sees its full receptive field), so this only trades speed for VRAM."
)
TILED_TOOLTIP = (
    "Two-level tiling (default): any image size in little VRAM, result assembled in system RAM. Off = one pass over "
    "the whole image on the GPU (needs a lot of VRAM for large images, not faster)."
)
COMPILE_TOOLTIP = (
    "torch.compile the expensive full resolution parts: ~20-25% faster and less VRAM after a warm-up of ~10-30 s "
    "on the first run of each image size. Needs a working Triton; falls back to normal mode if compilation fails."
)
PREVIEW_TOOLTIP = (
    "Live preview inside this node while decoding: a fast preview decode, blurred, which sharpens through a gradual "
    "blur moving down the image as the tiles are decoded, then crossfades to the full resolution result (saved to "
    "ComfyUI's temp folder in the background), so zooming in shows full detail. Costs one preview decode (~2 ms per "
    "megapixel); skipped when no browser is connected."
)
PREVIEW_EVENT = "steppe.ayvae.preview"
EFFORT_TOOLTIP = (
    "Decoder of the same latents. high = teacher (best quality, ~65 ms per megapixel on an RTX 5090), "
    "medium = WiT (~10x faster, slightly softer; made for very large images), low = preview (~40x faster, for "
    "composition only: loses thin strokes and small text)."
)


def is_ayvae_file(path: str) -> bool:
    try:
        with safe_open(path, framework="pt", device="cpu") as source:
            return codec.METADATA_KEY in (source.metadata() or {})
    except Exception:
        return False


def list_ayvae_files() -> list[str]:
    """
    returns:
        the released file (present or downloadable) first, then other AyVAE files in models/vae
    """
    local = []
    for file_name in folder_paths.get_filename_list(VAE_FOLDER_NAME):
        if file_name == AYVAE_ENTRY.file_name or not file_name.endswith(".safetensors"):
            continue
        path = folder_paths.get_full_path(VAE_FOLDER_NAME, file_name)
        if path is not None and is_ayvae_file(path):
            local.append(file_name)
    return [AYVAE_ENTRY.file_name, *local]


def resolve_ayvae_path(file_name: str) -> str:
    path = folder_paths.get_full_path(VAE_FOLDER_NAME, file_name)
    if path is not None:
        return path
    if file_name != AYVAE_ENTRY.file_name:
        raise FileNotFoundError(f"{file_name} not found in models/{VAE_FOLDER_NAME}")
    return catalog.download_model(AYVAE_ENTRY, folder_paths.get_folder_paths(VAE_FOLDER_NAME)[0])


class AyVAEModel:
    """Loaded AyVAE with one ComfyUI model patcher per component, so only the needed networks occupy VRAM."""

    def __init__(self, vae: codec.AyVAE) -> None:
        self.vae = vae
        self.patchers = {name: make_patcher(module) for name, module in vae.components.items()}

    def prepare(self, names: list[str], kind: str, height: int, width: int, tiled: bool, compile: bool) -> torch.device:
        """
        Loads the components, frees VRAM for the tiles through ComfyUI's model management and sets the tile memory
        budget from the VRAM that is then free.
        """
        if compile:
            self.vae.enable_compile()
        wanted = codec.memory_wanted(kind, height, width, compile) if tiled else MAX_REQUEST
        patchers = [self.patchers[name] for name in names]
        try:
            comfy.model_management.load_models_gpu(patchers, memory_required=min(wanted, MAX_REQUEST), force_full_load=True)
        except TypeError:
            comfy.model_management.load_models_gpu(patchers, memory_required=min(wanted, MAX_REQUEST))
        device = self.vae.device(names[0])
        if device.type == "cuda":
            free = comfy.model_management.get_free_memory(device)
            self.vae.memory_budget = max(128 * 2**20, free - RESERVE)
        else:
            self.vae.memory_budget = None
        return device


def tile_setting(tiled: bool, tile_size: int) -> int | None:
    if not tiled:
        return None
    return tile_size // 64 * 64 if tile_size else 0


class ProgressTicker:
    """Advances a ComfyUI progress bar per tile and lets the user interrupt between tiles."""

    def __init__(self, total: int) -> None:
        self.bar = comfy.utils.ProgressBar(max(1, total))

    def __call__(self) -> None:
        comfy.model_management.throw_exception_if_processing_interrupted()
        self.bar.update(1)


class LivePreview:
    """
    Streams a decode to the AyVAE Decode node in the browser (web/js/ayvae_preview.js): "start" (display size), "base"
    (the whole preview decode, shown blurred), "tile" (a display rectangle of the real decode), "full" (the full
    resolution result saved to ComfyUI's temp folder, which the node swaps in when the animation ends) and "done".
    Only the first image of a batch is shown. Downscaling runs on the GPU; the image encoding and the sending
    run on a background thread in order, so the decode is not slowed down. Preview errors never fail the decode.
    """

    runs = itertools.count()

    def __init__(self, node_id: str, height: int, width: int, alpha: bool, device: torch.device) -> None:
        self.server = PromptServer.instance
        self.client = self.server.client_id
        self.node_id, self.run = str(node_id), next(self.runs)
        self.height, self.width, self.channels, self.device = height, width, 4 if alpha else 3, device
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.canvas = self.new_canvas()
        self.failed = False

    @staticmethod
    def available(node_id: str | None) -> bool:
        return PromptServer is not None and node_id is not None and PromptServer.instance.client_id is not None

    def new_canvas(self) -> PreviewCanvas:
        return PreviewCanvas(self.height, self.width, self.channels, self.device)

    def send(self, kind: str, pixels: torch.Tensor | None = None, rectangle: tuple[int, ...] = (), **extra) -> None:
        """pixels: [h, w, C] uint8 display pixels (CPU), at rectangle (top, bottom, left, right)"""
        self.worker.submit(self.deliver, kind, pixels, rectangle, extra)

    def deliver(self, kind: str, pixels: torch.Tensor | None, rectangle: tuple[int, ...], extra: dict) -> None:
        if self.failed:
            return
        try:
            message = {"node": self.node_id, "run": self.run, "kind": kind, **extra}
            if pixels is not None:
                from PIL import Image

                image = Image.fromarray(pixels.numpy(), "RGBA" if pixels.shape[-1] == 4 else "RGB")
                buffer = io.BytesIO()
                image.save(buffer, format="WEBP", quality=90, method=0)
                message["image"] = "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()
                message["top"], message["bottom"], message["left"], message["right"] = rectangle
            self.server.send_sync(PREVIEW_EVENT, message, self.client)
        except Exception as error:
            self.failed = True
            logger.warning("AyVAE live preview disabled for this run: %s", error)

    def start(self, tiles: int) -> None:
        """tiles: number of tiles of the real decode (for progress displays)"""
        self.send(
            "start", width=self.canvas.columns, height=self.canvas.rows, alpha=self.channels == 4, tiles=tiles,
            image_width=self.width, image_height=self.height,
        )

    def observe(self, index: int, tile: torch.Tensor, top: int, left: int) -> None:
        if index == 0 and not self.failed:
            rectangle = self.canvas.add(tile, top, left)
            self.send("tile", self.canvas.region(*rectangle).cpu(), rectangle)

    def observe_base(self, index: int, tile: torch.Tensor, top: int, left: int) -> None:
        if index == 0:
            self.canvas.add(tile, top, left)

    def send_base(self) -> None:
        self.send("base", self.canvas.image().cpu(), (0, self.canvas.rows, 0, self.canvas.columns))
        self.canvas = self.new_canvas()

    def send_full(self, rgb: torch.Tensor, alpha: torch.Tensor | None) -> None:
        """
        args:
            rgb: [3, H, W], alpha: [1, H, W] or None, pixel_values: [0...1], CPU (the decode result, not modified)
        """
        self.worker.submit(self.deliver_full, rgb, alpha)

    def deliver_full(self, rgb: torch.Tensor, alpha: torch.Tensor | None) -> None:
        if self.failed:
            return
        try:
            from PIL import Image

            channels = 3 if alpha is None else 4
            height, width = rgb.shape[-2:]
            pixels = torch.empty(height, width, channels, dtype=torch.uint8)
            # in row chunks: no full size float copies
            for top in range(0, height, 512):
                rows = slice(top, top + 512)
                pixels[rows, :, :3] = rgb[:, rows].permute(1, 2, 0).mul(255).round_()
                if alpha is not None:
                    pixels[rows, :, 3] = alpha[0, rows].mul(255).round_()
            image = Image.fromarray(pixels.numpy(), "RGBA" if alpha is not None else "RGB")
            # fast formats: JPEG for RGB (~0.1 s at 64 MP), WebP for RGBA (~1.4 s; PNG beyond WebP's 16383 px limit)
            if alpha is None:
                extension, options = "jpg", {"format": "JPEG", "quality": 92}
            elif max(height, width) <= 16383:
                extension, options = "webp", {"format": "WEBP", "quality": 90, "method": 0}
            else:
                extension, options = "png", {"format": "PNG", "compress_level": 1}
            directory = folder_paths.get_temp_directory()
            os.makedirs(directory, exist_ok=True)
            file_name = f"steppe_ayvae_preview_{uuid.uuid4().hex}.{extension}"
            image.save(os.path.join(directory, file_name), **options)
            message = {
                "node": self.node_id, "run": self.run, "kind": "full",
                "filename": file_name, "subfolder": "", "type": "temp", "width": width, "height": height,
            }
            self.server.send_sync(PREVIEW_EVENT, message, self.client)
        except Exception as error:
            logger.warning("AyVAE live preview: full resolution image skipped: %s", error)

    def finish(self, completed: bool, full: tuple[torch.Tensor, torch.Tensor | None] | None = None) -> None:
        """full: (rgb, alpha) of the first image: saved after "done", so the animation can end meanwhile"""
        self.send("done", completed=completed)
        if full is not None:
            self.send_full(*full)
        # the queued messages are still sent in order; the node does not wait for the image encoding
        self.worker.shutdown(wait=False)


class SteppeLoadAyVAE:
    CATEGORY = CATEGORY
    RETURN_TYPES = (AYVAE_TYPE,)
    RETURN_NAMES = ("ayvae",)
    FUNCTION = "load"
    DESCRIPTION = (
        "Loads AyVAE, the Steppe 2.0 RGBA image VAE (8x compression, 48 latent channels: 32 RGB + 16 opacity). One "
        "file holds the encoders and three decoders (effort low / medium / high). Downloads from Hugging Face "
        "(TensorForger/AyVAE-2D) into models/vae on first use."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "vae_name": (list_ayvae_files(), {"tooltip": "AyVAE file in models/vae; the released file is downloaded if missing."}),
                "dtype": (["auto", *DTYPES], {"default": "auto", "tooltip": "auto = bfloat16 where supported (the weights are stored in bfloat16)."}),
            }
        }

    def load(self, vae_name: str, dtype: str) -> tuple[AyVAEModel]:
        path = resolve_ayvae_path(vae_name)
        info = codec.read_metadata(path)
        components = codec.load_components(path, dtype=resolve_dtype(dtype))
        if vae_name == AYVAE_ENTRY.file_name:
            catalog.report_updates(AYVAE_ENTRY.repository, AYVAE_ENTRY.file_name, info.get("version"))
        return (AyVAEModel(codec.AyVAE(components, info)),)




def comfy_mask_to_alpha(mask: torch.Tensor, batch: int, height: int, width: int) -> torch.Tensor:
    """
    args:
        mask: [B, H', W'] or [H', W'], ComfyUI MASK (1 = transparent)
    returns:
        alpha: [batch, 1, height, width], opacity, pixel_values: [0...1], CPU
    """
    if mask.ndim == 2:
        mask = mask[None]
    mask = mask[:, None].float().cpu()
    if mask.shape[-2:] != (height, width):
        mask = functional.interpolate(mask, size=(height, width), mode="bilinear", align_corners=False)
    if mask.shape[0] != batch:
        mask = mask.repeat(math.ceil(batch / mask.shape[0]), 1, 1, 1)[:batch]
    return (1 - mask).clamp(0, 1)


COMPILE_INPUT = ("BOOLEAN", {"default": False, "tooltip": COMPILE_TOOLTIP})


class SteppeAyVAEEncode:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"
    DESCRIPTION = (
        "Encodes an image (optionally with opacity) into a 48 channel AyVAE latent, at any size in little VRAM. "
        "Opacity comes from the mask input (ComfyUI convention, e.g. the MASK of Load Image) or from the 4th channel "
        "of an RGBA image. Without opacity (or with encode_alpha off) the 16 opacity channels are zero, which is "
        "exactly the code of an opaque image."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "ayvae": (AYVAE_TYPE,),
                "image": ("IMAGE", {"tooltip": "Straight (not premultiplied) RGB or RGBA. Sides are center cropped to multiples of 8."}),
                "encode_alpha": ("BOOLEAN", {"default": True, "tooltip": "Encode opacity from the mask / RGBA image. Off = treat the image as opaque (zero opacity channels, no opacity encoder run)."}),
                "tiled": ("BOOLEAN", {"default": True, "tooltip": TILED_TOOLTIP}),
                "tile_size": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 64, "tooltip": TILE_SIZE_TOOLTIP}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Opacity as a ComfyUI mask (1 = transparent, as output by Load Image). Overrides the alpha channel of an RGBA image."}),
                "compile": COMPILE_INPUT,
            },
        }

    def encode(
        self,
        ayvae: AyVAEModel,
        image: torch.Tensor,
        encode_alpha: bool,
        tiled: bool,
        tile_size: int,
        mask: torch.Tensor | None = None,
        compile: bool = False,
    ) -> tuple[dict]:
        batch, height, width, channels = image.shape
        cropped_height, cropped_width = height // 8 * 8, width // 8 * 8
        if cropped_height == 0 or cropped_width == 0:
            raise ValueError("AyVAE Encode: the image must be at least 8x8 pixels")
        top, left = (height % 8) // 2, (width % 8) // 2
        pixels = image.movedim(-1, 1)
        alpha = None
        if encode_alpha:
            if mask is not None:
                alpha = comfy_mask_to_alpha(mask, batch, height, width)
            elif channels == 4:
                alpha = pixels[:, 3:]
        pixels = pixels[:, :3, top : top + cropped_height, left : left + cropped_width]
        if alpha is not None:
            alpha = alpha[..., top : top + cropped_height, left : left + cropped_width]
            if bool((alpha >= 1).all()):
                alpha = None
        rows, columns = cropped_height // 8, cropped_width // 8
        tiles = tile_setting(tiled, tile_size)
        device = ayvae.prepare(["encoder"], "encoder", rows, columns, tiled, compile)
        vae = ayvae.vae
        passes = batch * (2 if alpha is not None else 1)
        vae.tile_callback = ProgressTicker(passes * vae.tile_count("encoder", device, tiles, rows, columns))
        try:
            latents = vae.encode(pixels, alpha, tiles).cpu()
        finally:
            vae.tile_callback = None
        return ({"samples": latents},)


class SteppeAyVAEDecode:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "decode"
    DESCRIPTION = (
        "Decodes a 48 channel AyVAE latent at any size in little VRAM (the image is assembled in system RAM). effort "
        "picks the decoder (high = teacher, medium = WiT, low = preview). With decode_alpha enabled, connect "
        "the RGBA image directly to Save Image for a transparent PNG. The separate mask uses 1 for transparent. "
        "With decode_alpha off, the image is RGB and the mask is all zero."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "ayvae": (AYVAE_TYPE,),
                "samples": ("LATENT",),
                "effort": (list(codec.EFFORTS), {"default": "high", "tooltip": EFFORT_TOOLTIP}),
                "decode_alpha": ("BOOLEAN", {"default": False, "tooltip": "On = RGBA image and separate mask. Off = RGB and zero mask. High skips opacity decoding when off."}),
                "tiled": ("BOOLEAN", {"default": True, "tooltip": TILED_TOOLTIP}),
                "tile_size": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 64, "tooltip": TILE_SIZE_TOOLTIP}),
            },
            "optional": {
                "compile": COMPILE_INPUT,
                "preview": ("BOOLEAN", {"default": True, "tooltip": PREVIEW_TOOLTIP}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def decode(
        self,
        ayvae: AyVAEModel,
        samples: dict,
        effort: str,
        decode_alpha: bool,
        tiled: bool,
        tile_size: int,
        compile: bool = False,
        preview: bool = True,
        unique_id: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latents = samples["samples"]
        if latents.ndim == 5 and latents.shape[2] == 1:
            latents = latents[:, :, 0]
        if latents.ndim != 4 or latents.shape[1] != codec.LATENT_CHANNELS:
            raise ValueError(
                f"AyVAE Decode expects a 48 channel AyVAE latent, got shape {tuple(latents.shape)}. "
                "Use the VAE Decode node for latents of other VAEs."
            )
        name = codec.EFFORTS[effort]
        batch, _, rows, columns = latents.shape
        tiles = tile_setting(tiled, tile_size)
        vae = ayvae.vae
        kind = "teacher_alpha" if name == "teacher" and decode_alpha else name
        reference = ["encoder"] if (decode_alpha or name != "teacher") and vae.needs_opaque_reference(rows, columns) else []
        live = None
        if preview and LivePreview.available(unique_id):
            device = ayvae.prepare(["preview", *reference], "preview", rows, columns, tiled, compile)
            live = LivePreview(unique_id, rows * 8, columns * 8, decode_alpha, device)
        completed = False
        try:
            if live is not None:
                # the blurry base: preview decoder over the first image, downscaled on the fly (nothing assembled)
                live.start(vae.tile_count(kind, device, tiles, rows, columns))
                vae.decode(latents[:1], "low", decode_alpha, tiles, observer=live.observe_base, assemble=False)
                live.send_base()
            device = ayvae.prepare([name, *reference], kind, rows, columns, tiled, compile)
            vae.tile_callback = ProgressTicker(batch * vae.tile_count(kind, device, tiles, rows, columns))
            image = vae.decode_image(
                latents, effort, decode_alpha, tiles, output_device="cpu",
                observer=live.observe if live is not None else None,
            )
            completed = True
        finally:
            vae.tile_callback = None
            if live is not None:
                full = None
                if completed:
                    first = image[0].movedim(-1, 0)
                    full = (first[:3], first[3:] if decode_alpha else None)
                live.finish(completed, full)
        mask = 1 - image[..., 3] if decode_alpha else image.new_zeros(image.shape[:3])
        return image, mask


NODE_CLASS_MAPPINGS = {
    "SteppeLoadAyVAE": SteppeLoadAyVAE,
    "SteppeAyVAEEncode": SteppeAyVAEEncode,
    "SteppeAyVAEDecode": SteppeAyVAEDecode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SteppeLoadAyVAE": "Load AyVAE",
    "SteppeAyVAEEncode": "AyVAE Encode",
    "SteppeAyVAEDecode": "AyVAE Decode",
}
