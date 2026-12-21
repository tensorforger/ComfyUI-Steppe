"""Steppe image flows in AyVAE's training space, with the public ayvae_v1 format at both boundaries."""

from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from . import ayvae
from .flux_transformer import WINDOW_SIZE, align_source, parse_config, rows_per_band
from .latent_spaces import get_latent_space
from .sampling import UpscaleSettings, hff_inputs, shift_sigmas
from .translator_transformer import ImageTransformer

if TYPE_CHECKING:
    from .model import ModelInfo
    from .translation import TranslateSettings

CORRECTION = 0.55


def reference_path(path: str) -> str:
    """Find the companion VAE beside a standalone file, in a sibling repository or in the Hub cache."""
    folder = Path(path).parent
    for directory in (folder, folder.parent / "AyVAE-2D", folder.parent / "vae"):
        candidate = directory / "ayvae_2d.safetensors"
        if candidate.is_file():
            return str(candidate)
    from huggingface_hub import hf_hub_download

    return hf_hub_download("TensorForger/AyVAE-2D", "ayvae_2d.safetensors")


class SteppeAyTransformer(ImageTransformer):
    """The same row-banded network predicts an upscaling or translation residual."""

    supports_temporal = False

    def __init__(self, info: "ModelInfo") -> None:
        config = parse_config(info.config)
        self.translate = info.is_translator
        self.single_step = info.kind == "single_step"
        self.source = get_latent_space(info.source_latent_space or info.latent_space)
        self.flux = self.source.name == "flux_2"
        channels = 48 if self.source.name in ("ayvae_v1", "ming_image", "qwen_image_2_1") else 32
        if len(config.residual_std) != channels:
            raise ValueError(f"Expected {channels} output channels for {info.name}")
        packed = self.translate and self.source.spatial_compression == 8
        source_channels = self.source.model_channels * (4 if packed else 1)
        # One-call translators keep the teacher conditioning, without a guidance projection.
        super().__init__(config, source_channels, guided=self.single_step and not self.translate)
        self.stats = torch.nn.Module()
        for key in ("center", "scale", "std" if self.translate else "residual", "rgb_center", "rgb_scale"):
            self.stats.register_buffer(key, torch.empty(1, 32 if key.startswith("rgb") else channels, 1, 1))
        if self.translate:
            outputs = channels if self.flux else channels * 4
            inputs = 32 if self.flux else source_channels
            self.stats.register_buffer("kernel", torch.empty(outputs, inputs, 3, 3))
            self.stats.register_buffer("bias", torch.empty(outputs))

    def embed(self, stacked: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Use the training convolutions when all tokens fit one band, avoiding BF16 padding differences."""
        count, _, height, width = stacked.shape
        if rows_per_band(count, height, width) == height:
            features = self.input_conv(stacked) + self.source_encoder(source)
            return features.permute(0, 2, 3, 1).contiguous()
        return super().embed(stacked, source)

    def load_reference(self, path: str) -> None:
        """Only the small opaque canvas needs the opacity encoder. Register it for ComfyUI offloading."""
        info = ayvae.read_metadata(path)
        with torch.device("meta"):
            encoder = ayvae.AyVAEEncoder(alpha_only=True)
        weights = {
            k.removeprefix("encoder."): v for k, v in load_file(path).items() if k.startswith("encoder.alpha.")
        }
        encoder.load_state_dict(weights, assign=True)
        self.encoder = encoder.to(dtype=self.dtype, memory_format=torch.channels_last)
        self.codec = ayvae.AyVAE({"encoder": self.encoder}, info)

    def activation_bytes(self, *shape: int) -> int:
        height, width = shape[-2:]
        # Corrected Euler keeps a previous velocity and the FP32 base alongside the current velocity.
        estimate = super().activation_bytes(height, width) + height * width * self.output.out_features * 16
        return max(estimate, 512 * 2**20 if self.output.out_features == 48 else 0)

    def opaque(self, codes: torch.Tensor) -> torch.Tensor:
        """Raw opaque response [1,16,H,W], including the resolution-dependent borders."""
        height, width = codes.shape[-2:]
        return self.codec.opaque_region(height, width, 0, height, 0, width, codes.device)

    def standardize(self, codes: torch.Tensor) -> torch.Tensor:
        """Public [1,48,H,W] codes to the upscaler's standardized posterior means."""
        rgb = codes[:, :32] * self.stats.rgb_scale + self.stats.rgb_center
        alpha = codes[:, 32:] * self.codec.alpha_scale.to(codes.device) + self.opaque(codes)
        return (torch.cat((rgb, alpha), 1) - self.stats.center) / self.stats.scale

    def public_codes(self, raw: torch.Tensor, opaque: bool) -> torch.Tensor:
        """Raw [1,32 or 48,H,W] posterior means to [1,48,H,W] public codes, opaque zero."""
        rgb = (raw[:, :32] - self.stats.rgb_center) / self.stats.rgb_scale
        if opaque or raw.shape[1] == 32:
            return functional.pad(rgb, (0, 0, 0, 0, 0, 16))
        alpha = (raw[:, 32:] - self.opaque(raw)) / self.codec.alpha_scale.to(raw.device)
        return torch.cat((rgb, alpha), 1)

    def prepare(self, codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Normalized source [1,C,h,w] to network input, FP32 base and unpadded target extent."""
        factor = self.source.spatial_compression // 8 if self.translate else 2
        height, width = (n * factor for n in codes.shape[-2:])
        if not self.translate:
            codes = self.standardize(codes)
        bottom, right = (-n % WINDOW_SIZE // factor for n in (height, width))
        if bottom or right:
            codes = functional.pad(codes, (0, right, 0, bottom), mode="replicate")
        if not self.translate:
            return codes, align_source(codes), height, width
        source = functional.pixel_unshuffle(codes, 2) if factor == 1 else codes
        # FLUX.2 alone fits its ridge on the unpacked stride-8 grid. All other fits use stride 16.
        base = functional.conv2d(codes if self.flux else source, self.stats.kernel, self.stats.bias, padding=1)
        return source, base if self.flux else functional.pixel_shuffle(base, 2), height, width

    def sample(
        self,
        source: torch.Tensor,
        base: torch.Tensor,
        noise: torch.Tensor,
        settings: "UpscaleSettings | TranslateSettings",
        on_pass: Callable[[], None],
    ) -> torch.Tensor:
        """Corrected Euler in standardized residual space, [1,C,H,W] FP32 state."""
        device = source.device
        times = torch.linspace(1, 0, (1 if self.single_step else settings.steps) + 1, device=device)
        times = shift_sigmas(times, settings.shift)
        positive = hff_inputs(settings.hff, device)
        negative = hff_inputs(settings.negative_hff, device)
        guidance = times.new_full((1,), settings.guidance) if self.guided else None
        source = source.to(self.dtype)
        condition = base.to(self.dtype) if self.translate else align_source(source)
        residual = noise
        previous = previous_delta = None
        for time, delta in zip(times[:-1], times.diff()):
            args = (residual.to(self.dtype), time.expand(1), source, condition)
            # Translator training and evaluation use autocast for norms as well as BF16 weights.
            mixed = self.translate and device.type == "cuda" and self.dtype == torch.bfloat16
            with torch.autocast("cuda", dtype=torch.bfloat16) if mixed else nullcontext():
                velocity = self(*args, *positive, guidance).float()
                on_pass()
                if not self.single_step and settings.guidance != 1:
                    unconditional = self(*args, *negative).float()
                    velocity = unconditional + settings.guidance * (velocity - unconditional)
                    on_pass()
            update = (
                velocity
                if previous is None
                else velocity + CORRECTION * (delta / previous_delta) * (velocity - previous)
            )
            residual = residual + delta * update
            previous, previous_delta = velocity, delta
        if self.translate:
            return (base + self.stats.std * residual) * self.stats.scale + self.stats.center
        return base * self.stats.scale + self.stats.center + residual * self.stats.residual

    @torch.no_grad()
    def run(
        self,
        latents: torch.Tensor,
        settings: "UpscaleSettings | TranslateSettings",
        device: torch.device,
        on_pass: Callable[[], None],
    ) -> torch.Tensor:
        """ComfyUI [B,C,1,h,w] images to public AyVAE [B,48,H,W] on CPU."""
        if latents.ndim != 5 or latents.shape[1:3] != (self.source.channels, 1):
            raise ValueError(
                f"Expected single-frame {self.source.display_name} latents, got {tuple(latents.shape)}"
            )
        results = []
        for index, image in enumerate(latents.split(1)):
            codes = self.source.normalize(image.to(device))[:, :, 0]
            opaque = not self.translate and not bool(codes[:, 32:].any())
            source, base, height, width = self.prepare(codes)
            generator = torch.Generator().manual_seed(settings.seed + index)
            noise = torch.randn(base.shape, generator=generator).to(device)
            if settings.noise_scale is not None:
                noise.mul_(settings.noise_scale)
            if self.translate:
                noise[:, 32:] = 0
            raw = self.sample(source, base, noise, settings, on_pass)
            results.append(self.public_codes(raw[:, :, :height, :width], opaque).cpu())
        return torch.cat(results)


def load_ay_network(
    path: str,
    info: "ModelInfo",
    dtype: torch.dtype,
    resolve_vae: Callable[[], str] | None,
) -> SteppeAyTransformer:
    model = SteppeAyTransformer(info).to(dtype=dtype, memory_format=torch.channels_last)
    model.stats.float()
    model.load_state_dict(load_file(path))
    if model.output.out_features == 48:
        model.load_reference(resolve_vae() if resolve_vae else reference_path(path))
    return model.requires_grad_(False).eval()
