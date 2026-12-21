"""
AyVAE checks: bit parity of steppe.ayvae with the STDev reference wrapper on the three V1 bundles, the "ayvae_v1"
latent convention (opaque-zero), tiled vs untiled (several tile sizes), peak memory under a 4 GB card budget, and roundtrip quality on a real image. Needs a CUDA GPU, the
STDev repository (STDEV_PATH, default ../STDev) with the restored bundles in outputs/exports, and the release file
(AYVAE_PATH, default ../Steppe2HF/AyVAE-2D/ayvae_2d.safetensors).

Usage: python tests/test_ayvae.py [image.png]
"""

import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
STDEV_PATH = Path(os.environ.get("STDEV_PATH", REPOSITORY_ROOT.parent / "STDev"))
AYVAE_PATH = Path(os.environ.get("AYVAE_PATH", REPOSITORY_ROOT.parent / "Steppe2HF" / "AyVAE-2D" / "ayvae_2d.safetensors"))
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(STDEV_PATH / "src"))

from stdev.vaes.steppe_rgba_vae import SteppeRGBAVAE  # noqa: E402

from steppe.ayvae import EFFORTS, load_ayvae  # noqa: E402
from steppe.ayvae_preview import PreviewCanvas  # noqa: E402

BUNDLES = {
    "teacher": "steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors",
    "wit": "steppe_rgba_vae_wit_v1_bf16.safetensors",
    "preview": "steppe_rgba_vae_preview_v1_bf16.safetensors",
}


def smooth_noise(channels: int, height: int, width: int, generator: torch.Generator) -> torch.Tensor:
    """[1, channels, height, width] in [0...1] with structure at several scales."""
    result = torch.zeros(1, channels, height, width)
    for cells in (4, 16, 64):
        noise = torch.rand(1, channels, max(1, height // cells), max(1, width // cells), generator=generator)
        result += functional.interpolate(noise, size=(height, width), mode="bicubic", align_corners=False)
    return (result / 3).clamp(0, 1)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return -10 * math.log10(max((a - b).square().mean().item(), 1e-12))


def load_image(path: str | None, size: int) -> torch.Tensor:
    if path is None:
        return smooth_noise(3, size, size, torch.Generator().manual_seed(3))
    import numpy as np
    from PIL import Image

    image = Image.open(path).convert("RGB")
    image = image.crop((0, 0, min(image.width, size) // 64 * 64, min(image.height, size) // 64 * 64))
    return torch.from_numpy(np.asarray(image)).permute(2, 0, 1)[None].float() / 255


@torch.no_grad()
def main() -> None:
    device = "cuda"
    vae = load_ayvae(str(AYVAE_PATH), device=device)
    generator = torch.Generator().manual_seed(0)
    rgb = smooth_noise(3, 384, 520, generator).to(device)
    alpha = smooth_noise(1, 384, 520, generator).to(device)
    alpha = ((alpha - 0.3) * 4).clamp(0, 1)
    pixels = torch.cat((rgb, alpha), 1)

    for name, file_name in BUNDLES.items():
        reference = SteppeRGBAVAE(STDEV_PATH / "outputs" / "exports" / file_name, device=device)
        raw = reference.encode_raw(pixels)[:, :, 0]
        ours = torch.cat((vae.encoder.encode_rgb(rgb), vae.encoder.encode_alpha(alpha)), 1)
        assert torch.equal(raw, ours), f"{name}: encoder mismatch {(raw - ours).abs().max()}"
        expected = reference.decode_raw(raw.unsqueeze(2))
        decoded_rgb, decoded_alpha = vae.components[name](raw, True)
        assert torch.equal(expected[:, :3], decoded_rgb), f"{name}: RGB decoder mismatch"
        assert torch.equal(expected[:, 3:], decoded_alpha), f"{name}: alpha decoder mismatch"
        print(f"parity {name}: encoder and decoder bit exact")
        del reference

    for tile_size in (None, 256):
        latents = vae.encode(rgb, torch.ones_like(alpha), tile_size=tile_size)
        assert not latents[:, 32:].any(), "encode(opaque) must be zero"
        latents = vae.encode(rgb, alpha, tile_size=tile_size)
        assert latents[:, 32:].abs().max() > 0.1
        for effort in EFFORTS:
            zero = latents.clone()
            zero[:, 32:] = 0
            _, opaque = vae.decode(zero, effort, True, tile_size)
            print(f"tile {tile_size} {effort}: decode(alpha=0) opacity mean {opaque.mean():.6f} min {opaque.min():.4f}")
            assert opaque.mean() > 0.999

    latents = vae.encode(rgb, alpha, tile_size=None)
    for tile_size in (0, 64, 128, 256):
        tiled = vae.encode(rgb, alpha, tile_size=tile_size)
        difference = (latents - tiled).abs()
        print(f"encode tile {tile_size} vs untiled: latent difference mean {difference.mean():.5f} max {difference.max():.5f}")
        # exact in float32 (~1e-5); in bfloat16 other conv shapes round differently
        assert difference.mean() < 0.005 and difference.max() < 0.2, "tiled encoding must match untiled"
    for effort in EFFORTS:
        full_rgb, full_alpha = vae.decode(latents, effort, True, None)
        for tile_size in (0, 64, 256):
            tile_rgb, tile_alpha = vae.decode(latents, effort, True, tile_size, output_device="cpu")
            quality = psnr(full_rgb.cpu(), tile_rgb), psnr(full_alpha.cpu(), tile_alpha)
            print(f"decode {effort} tile {tile_size} vs untiled: RGB {quality[0]:.1f} dB, alpha {quality[1]:.1f} dB")
            assert min(quality) > 45, "tiled decoding must match untiled up to bf16 rounding"
        visible = alpha > 0.5
        print(f"  roundtrip opacity MAE {(full_alpha - alpha).abs().mean():.5f}, RGB PSNR on visible pixels "
              f"{psnr(full_rgb[visible.expand_as(full_rgb)], rgb[visible.expand_as(rgb)]):.2f} dB")

    image = load_image(sys.argv[1] if len(sys.argv) > 1 else None, 1024).to(device)
    latents = vae.encode(image)
    assert not latents[:, 32:].any()
    teacher_rgb, _ = vae.decode(latents, "high")
    altered = latents.clone()
    altered[:, 32:] = torch.randn_like(altered[:, 32:])
    assert torch.equal(teacher_rgb, vae.decode(altered, "high")[0]), "teacher RGB must ignore the opacity channels"
    for effort in EFFORTS:
        decoded, _ = vae.decode(latents, effort)
        print(f"roundtrip {effort} ({tuple(image.shape[-2:])}): PSNR {psnr(decoded, image):.2f} dB")
    check_preview(vae, latents)
    check_small_card(vae, latents.new_zeros(1, 48, 512, 512))
    print("all AyVAE checks passed")


def check_preview(vae, latents: torch.Tensor) -> None:
    """The live preview canvas filled from (small, misaligned) tiles equals the area downscale of the whole image."""
    rgb, alpha = vae.decode(latents, "medium", True, None)
    image = torch.cat((rgb, alpha), 1)[0]
    canvas = PreviewCanvas(*image.shape[-2:], 4, image.device, max_side=100)
    tiles = []
    vae.decode(latents, "medium", True, 64, observer=lambda index, tile, top, left: tiles.append(canvas.add(tile, top, left)), assemble=False)
    factor, (height, width) = canvas.factor, image.shape[-2:]
    padding = (0, canvas.columns * factor - width, 0, canvas.rows * factor - height)
    sums = functional.avg_pool2d(functional.pad(image, padding)[None], factor)[0]
    counts = functional.avg_pool2d(functional.pad(torch.ones_like(image[:1]), padding)[None], factor)[0]
    expected = (sums / counts * 255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0)
    difference = (canvas.image().int() - expected.int()).abs().max().item()
    print(f"live preview canvas from {len(tiles)} tiles (factor {factor}): max difference {difference} / 255")
    assert len(tiles) > 1 and difference <= 1


def check_small_card(vae, latents: torch.Tensor) -> None:
    """Every effort decodes 4096x4096 (16 MP) within the budget of a 4 GB card (2.8 GiB for the codec)."""
    vae.memory_budget = int(2.8 * 2**30)
    torch.manual_seed(0)
    latents = torch.randn_like(latents)
    pixels = torch.rand(1, 3, 4096, 4096)
    try:
        for effort in EFFORTS:
            for decode_alpha in (False, True):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                vae.decode(latents, effort, decode_alpha, 0, output_device="cpu")
                peak = (torch.cuda.max_memory_allocated() - base) / 2**30
                print(f"16 MP {effort} alpha={decode_alpha}: peak {peak:.2f} GiB")
                assert peak < 2.8
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        vae.encode(pixels, torch.rand(1, 1, 4096, 4096), 0)
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        print(f"16 MP encode RGBA: peak {peak:.2f} GiB")
        assert peak < 2.8
    finally:
        vae.memory_budget = None


if __name__ == "__main__":
    main()
