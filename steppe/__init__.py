"""
Steppe: generative latent upscalers. 2x spatial and / or 2x temporal upscaling of VAE latents with a small
generative model; the output is decoded directly by the VAE, no extra denoising pass of the base model.
Latent spaces: AyVAE-2D, Wan 2.1 VAE (images and videos), FLUX.2 VAE (images) and MiniMax-H3 video VAE.
Latent translators turn the latents of one VAE into the latents of another (11 image VAEs -> AyVAE, MiniMax-H3-Image -> FLUX.2).
AyVAE (Steppe 2.0) is the project's own local RGBA image VAE (8x, 48 channels), see `ayvae.py`.

    from steppe import UpscaleSettings, load_upscaler

    upscaler = load_upscaler("steppe_wan_2_1_200M_1step.safetensors")
    upscaler.model.to("cuda")
    upscaled = upscaler.upscale(raw_wan_latents, UpscaleSettings(spatial=True, hff=0.9, guidance=1.0))

    flux_upscaler = load_upscaler("steppe_flux_2_200M_1step.safetensors")  # packed, normalized FLUX.2 latents

    translator = load_translator("steppe_h3_to_flux_2_200M_1step.safetensors")
    translator.model.to("cuda")
    flux_latents = translator.translate(h3_latents, TranslateSettings())  # decode with a FLUX.2 VAE

    compile_network(upscaler.model)  # optional torch.compile, about 20% faster after a warm-up

    vae = load_ayvae("ayvae_2d.safetensors", device="cuda")
    latents = vae.encode(rgb, alpha)  # [B, 3, H, W], [B, 1, H, W] in [0...1] -> [B, 48, H / 8, W / 8]
    rgb, alpha = vae.decode(latents, effort="high", decode_alpha=True)
"""

from .acceleration import compile_network
from .ayvae import AyVAE, load_ayvae
from .catalog import CATALOG, CatalogEntry
from .hff import estimate_hff
from .latent_spaces import LATENT_SPACES, LatentSpace
from .model import ModelInfo, SteppeUpscaler, load_upscaler, load_upscaler_file
from .sampling import UpscaleSettings
from .translation import SteppeTranslator, TranslateSettings, load_translator, load_translator_file

__version__ = "2.0.0"

__all__ = [
    "AyVAE",
    "CATALOG",
    "LATENT_SPACES",
    "CatalogEntry",
    "LatentSpace",
    "ModelInfo",
    "SteppeTranslator",
    "SteppeUpscaler",
    "TranslateSettings",
    "UpscaleSettings",
    "compile_network",
    "estimate_hff",
    "load_ayvae",
    "load_translator",
    "load_translator_file",
    "load_upscaler",
    "load_upscaler_file",
]
