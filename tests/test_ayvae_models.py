"""ComfyUI integration checks for the AyVAE release. Run with ComfyUI's Python and local model files.

python -I tests/test_ayvae_models.py --comfyui ~/comfyui --image ~/comfyui/input/example.png
Optional --latents contains source-name.safetensors with samples in ComfyUI layout and normalized references.
"""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_comfyui import import_node_pack, load_image, save_image

SOURCES = {
    "flux_2": "flux2",
    "wan_2_1": "wan21",
    "ming_image": "ming",
    "h3_image": "h3image",
    "qwen_image_2_1": "qwen",
    "sdxl": "sdxl",
    "sd_1_5": "sd15",
    "sd_3_5": "sd35",
    "kvae_2d_3_0": "kvae30",
    "dinac3_96": "dinac3",
    "flux_1": "flux1",
}


def check_bands(whole: torch.Tensor, tiled: torch.Tensor) -> None:
    """Compare global and worst-row RMS to catch seams even when BF16 kernel choices differ."""
    error = (whole - tiled).square().mean((0, 1, 3)).sqrt()
    print("Band RMS mean / max", error.mean().item(), error.max().item())
    assert error.mean() < 0.01 and error.max() < 0.02


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--latents", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.comfyui))
    import nodes as comfy_nodes

    pack = import_node_pack()
    nodes = sys.modules["ComfyUI_Steppe.nodes"]
    transformer = sys.modules["ComfyUI_Steppe.steppe.flux_transformer"]
    classes = pack.NODE_CLASS_MAPPINGS
    (vae,) = classes["SteppeLoadAyVAE"]().load("ayvae_2d.safetensors", "auto")
    encoder = classes["SteppeAyVAEEncode"]()
    decoder = classes["SteppeAyVAEDecode"]()
    upscale = classes["SteppeUpscaleLatent"]()
    translate = classes["SteppeTranslateLatent"]()
    image = load_image(args.image, 512)[:, :384]
    mask = torch.linspace(-0.5, 1.5, 512).clamp(0, 1)[None, None].expand(1, 384, -1)
    (layer,) = encoder.encode(vae, image, True, True, 256, mask)
    (original,) = encoder.encode(vae, image, False, True, 256)
    assert not original["samples"][:, 32:].any()
    assert layer["samples"][:, 32:].any()
    with TemporaryDirectory() as output:
        saver = comfy_nodes.SaveImage()
        saver.output_dir = output
        for effort in ("low", "medium", "high"):
            pixels, decoded_mask = decoder.decode(vae, layer, effort, True, True, 256, preview=False)
            assert pixels.shape == (1, 384, 512, 4)
            torch.testing.assert_close(decoded_mask, 1 - pixels[..., 3])
            assert (decoded_mask - mask).abs().mean() < 0.1
            saved = saver.save_images(pixels)["ui"]["images"][0]
            with Image.open(Path(output) / saved["subfolder"] / saved["filename"]) as png:
                assert png.mode == "RGBA"
                assert png.tobytes() == (pixels[0] * 255).byte().numpy().tobytes()
            rgb, empty = decoder.decode(vae, layer, effort, False, True, 256, preview=False)
            assert rgb.shape == image.shape and not empty.any()
    opaque, empty = decoder.decode(vae, original, "high", True, True, 256, preview=False)
    assert (opaque[..., 3] == 1).all() and not empty.any()
    print("PASS AyVAE Decode → Save Image, RGB and RGBA")

    upscalers = nodes.list_models()
    translators = nodes.list_models("translate")
    assert not set(upscalers).intersection(translators)
    entries = nodes.catalog.ayvae_models()
    assert len(entries) == 26
    for entry in entries:
        assert entry.file_name in (translators if entry.source_latent_space else upscalers)
        assert Path(nodes.resolve_model_path(entry.file_name, entry.task)).is_file()
    with (
        patch.object(nodes.folder_paths, "get_full_path", return_value=None),
        patch.object(nodes.catalog, "download_model", return_value="download") as download,
    ):
        for entry in entries:
            assert nodes.resolve_model_path(entry.file_name, entry.task) == "download"
            assert download.call_args.args[0] == entry
            assert Path(download.call_args.args[1]).name == f"latent_{entry.task}_models"

    for entry in entries:
        name = entry.file_name
        if entry.source_latent_space:
            (wrapped,) = classes["SteppeLoadTranslator"]().load(name, "auto")
            network = wrapped.translator
            space = network.source_space
            if args.latents:
                inputs = load_file(args.latents / f"{SOURCES[space.name]}.safetensors")
                codes = inputs["samples"]
                torch.testing.assert_close(space.normalize(codes), inputs["normalized"], atol=2e-5, rtol=2e-5)
                height, width = inputs["normalized"].shape[-2:]
                scale = space.spatial_compression // 8
                height, width = height * scale, width * scale
            else:
                height, width = 48, 64
                scale = space.spatial_compression * space.patch_size // 8
                codes = torch.randn(1, space.channels, 1, height // scale, width // scale)
            latent = {"samples": codes, "batch_index": [7]}
            (result,) = translate.translate(wrapped, latent, -1.0, 1.0, 0, 17)
            assert result["batch_index"] == [7]
            alpha = space.name in ("ming_image", "qwen_image_2_1")
            if space.name == "flux_2" and network.is_single_step:
                with patch.object(transformer, "TOKENS_PER_CHUNK", 512):
                    (tiled,) = translate.translate(wrapped, latent, -1.0, 1.0, 0, 17)
                check_bands(result["samples"], tiled["samples"])
        else:
            (wrapped,) = classes["SteppeLoadUpscaler"]().load(name, "auto")
            height, width, alpha = 96, 128, True
            (result,) = upscale.upscale(wrapped, layer, True, False, -1.0, 1.0, 0, 17)
            if "20M" in name:
                with patch.object(transformer, "TOKENS_PER_CHUNK", 2048):
                    (tiled,) = upscale.upscale(wrapped, layer, True, False, -1.0, 1.0, 0, 17)
                check_bands(result["samples"], tiled["samples"])
                (rgb,) = upscale.upscale(wrapped, original, True, False, -1.0, 1.0, 0, 17)
                assert not rgb["samples"][:, 32:].any()
                odd = {"samples": original["samples"][:, :, :-1, :-3]}
                (odd_result,) = upscale.upscale(wrapped, odd, True, False, -1.0, 1.0, 0, 17)
                assert odd_result["samples"].shape == (1, 48, 94, 122)
        samples = result["samples"]
        assert samples.shape == (1, 48, height, width) and samples.isfinite().all()
        assert bool(samples[:, 32:].any()) == alpha
        pixels, decoded_mask = decoder.decode(vae, result, "high", True, True, 384, preview=False)
        assert pixels.shape == (1, height * 8, width * 8, 4) and pixels.isfinite().all()
        torch.testing.assert_close(decoded_mask, 1 - pixels[..., 3])
        assert decoded_mask.isfinite().all()
        if alpha and (args.latents or not entry.source_latent_space):
            expected = (
                mask
                if not entry.source_latent_space
                else 1 - load_file(args.latents / "input.safetensors")["rgba"][:, 3]
            )
            expected = torch.nn.functional.interpolate(
                expected[:, None], size=decoded_mask.shape[-2:], mode="bilinear"
            )[:, 0]
            error = (decoded_mask - expected).abs().mean().item()
            assert error < 0.1, (name, error)
        save_image(pixels, Path(name).stem + ".png")
        print("PASS", name, tuple(samples.shape), flush=True)

    # Real ComfyUI handoff from the installed FLUX.2 VAE through both Steppe stages.
    (source,) = comfy_nodes.VAELoader().load_vae("flux2-vae.safetensors")
    (encoded,) = comfy_nodes.VAEEncode().encode(source, image)
    (translator,) = classes["SteppeLoadTranslator"]().load(
        "steppe_flux_2_to_ayvae_2d_100M_1step.safetensors", "auto"
    )
    (translated,) = translate.translate(translator, encoded, -1.0, 1.0, 0, 7)
    decoded, _ = decoder.decode(vae, translated, "high", False, True, 256, preview=False)
    score = -10 * torch.log10((decoded - image).square().mean())
    assert score > 20, score
    (model,) = classes["SteppeLoadUpscaler"]().load("steppe_ayvae_2d_500M_1step.safetensors", "auto")
    (result,) = upscale.upscale(model, translated, True, False, -1.0, 1.0, 0, 7)
    pixels, _ = decoder.decode(vae, result, "medium", False, True, 256, preview=False)
    assert pixels.shape == (1, 768, 1024, 3) and pixels.isfinite().all()
    save_image(pixels, "flux2_ayvae_2x.png")
    print("PASS FLUX.2 → AyVAE → 2×", float(score), "dB before upscaling")


if __name__ == "__main__":
    main()
