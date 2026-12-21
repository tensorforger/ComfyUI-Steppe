"""
Builds the AyVAE release file `ayvae_2d.safetensors` (one file, all components) from the verified STDev V1 bf16 bundles:

    steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors   encoders + teacher RGB / opacity decoders
    steppe_rgba_vae_wit_v1_bf16.safetensors                         same encoders + WiT joint decoder
    steppe_rgba_vae_preview_v1_bf16.safetensors                     same encoders + preview joint decoder

The encoders and channel statistics of the three bundles must be identical (checked). The opacity scale of the
"ayvae_v1" latent convention is the RMS of the opaque-shifted codes, from the training moments and the interior
opaque response of the encoder. Also writes the `config.json` catalog of the model repository.

Usage:
    python scripts/export_ayvae.py --source-dir ../STDev/outputs/exports --output-dir ../Steppe2HF/AyVAE-2D
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from steppe import ayvae  # noqa: E402

VERSION = "1.0"
REPOSITORY = "TensorForger/AyVAE-2D"
FILE_NAME = "ayvae_2d.safetensors"
SOURCES = {
    "teacher": "steppe_rgba_teacher_vae_rgb_v1_vae_alpha_v1_bf16.safetensors",
    "wit": "steppe_rgba_vae_wit_v1_bf16.safetensors",
    "preview": "steppe_rgba_vae_preview_v1_bf16.safetensors",
}
# SHA-256 of the R2 objects (STDev reports/vaes/production.md)
SOURCE_DIGESTS = {
    "teacher": "15ca87961ba7f9fefbf3b46fa65ac01ae065e3a4c70cde743291f0ebdac364d7",
    "wit": "71d20bfcc5d912f09e7eea496a67d1bfcbe794def3c256c22f8dbaed9f969eed",
    "preview": "008d94861b614058802856e40255e7210dc264b44053a3994e2988e5c83dc2f7",
}
# STDev bundle prefix -> release prefix
TEACHER_PREFIXES = {
    "rgb.encoder.": "encoder.rgb.",
    "alpha.encoder.": "encoder.alpha.",
    "rgb.decoder.": "decoder.teacher.rgb.",
    "alpha.decoder.": "decoder.teacher.alpha.",
}
JOINT_ENCODER_PREFIXES = {"rgb_encoder.": "encoder.rgb.", "alpha_encoder.": "encoder.alpha."}


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_bundle(path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = json.loads(source.metadata()["stdev_steppe"])
        tensors = {key: source.get_tensor(key) for key in source.keys()}
    return metadata, tensors


def rename(tensors: dict[str, torch.Tensor], prefixes: dict[str, str]) -> dict[str, torch.Tensor]:
    renamed = {}
    for key, value in tensors.items():
        for source, target in prefixes.items():
            if key.startswith(source):
                renamed[target + key[len(source):]] = value
                break
        else:
            raise KeyError(f"Unexpected tensor {key}")
    return renamed


def merge(source_directory: Path) -> tuple[dict[str, torch.Tensor], dict]:
    bundles = {}
    for name, file_name in SOURCES.items():
        path = source_directory / file_name
        if file_digest(path) != SOURCE_DIGESTS[name]:
            raise ValueError(f"{path} does not match the verified R2 digest")
        bundles[name] = read_bundle(path)
    teacher_metadata, teacher = bundles["teacher"]
    merged = rename(teacher, TEACHER_PREFIXES)
    provenance = {"rgb": teacher_metadata["weights"]["rgb"], "alpha": teacher_metadata["weights"]["alpha"]}
    for name in ("wit", "preview"):
        metadata, tensors = bundles[name]
        if metadata["center"] != teacher_metadata["center"] or metadata["scale"] != teacher_metadata["scale"]:
            raise ValueError(f"{name} channel statistics differ from the teacher")
        if metadata["preset"] != name:
            raise ValueError(f"{SOURCES[name]} is not a {name} bundle")
        decoder = {key: value for key, value in tensors.items() if key.startswith("decoder.")}
        encoders = rename({key: value for key, value in tensors.items() if not key.startswith("decoder.")}, JOINT_ENCODER_PREFIXES)
        if encoders.keys() != {key for key in merged if key.startswith("encoder.")}:
            raise ValueError(f"{name} encoder tensors differ from the teacher")
        for key, value in encoders.items():
            if not torch.equal(value, merged[key]):
                raise ValueError(f"{name} encoder tensor {key} differs from the teacher")
        merged.update({f"decoder.{name}." + key[len("decoder."):]: value for key, value in decoder.items()})
        provenance[name] = metadata["weights"]["decoder"]
    return merged, {"statistics": teacher_metadata, "provenance": provenance}


@torch.no_grad()
def opaque_interior(merged: dict[str, torch.Tensor], device: str) -> list[float]:
    """
    returns:
        raw opacity means [16] of a constant opaque plane far from the borders (bf16 inference)
    """
    encoder = ayvae.build_component("encoder").to_empty(device="cpu")
    encoder.load_state_dict(ayvae.component_state(merged, "encoder"), strict=True)
    encoder = encoder.to(device=device, dtype=torch.bfloat16).eval()
    response = encoder.encode_alpha(torch.ones(1, 1, 1024, 1024, device=device))[0]
    interior = response[:, 40:88, 40:88].flatten(1)
    spread = (interior.max(1).values - interior.min(1).values).max().item()
    if spread > 1e-3:
        raise ValueError(f"Opaque response is not constant in the interior (spread {spread})")
    return interior.mean(1).tolist()


def catalog(parameters: dict[str, int]) -> dict:
    return {
        "format": "steppe-catalog",
        "format_version": 1,
        "project": "Steppe",
        "latent_space": ayvae.LATENT_FORMAT,
        "default_model": FILE_NAME,
        "implementation": "https://github.com/TensorForger/ComfyUI-Steppe",
        "models": {
            FILE_NAME: {
                "version": VERSION,
                "kind": "vae",
                "latent_space": ayvae.LATENT_FORMAT,
                "parameters": parameters,
                "description": (
                    "AyVAE: local RGBA image VAE, 8x compression, 48 channels (32 RGB + 16 opacity). Two encoders and "
                    "three decoders of the same latents: teacher (high), WiT (medium), preview (low)."
                ),
                "recommended_settings": {"effort": "high", "tile_size": 0},
            }
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path("../STDev/outputs/exports"))
    parser.add_argument("--output-dir", type=Path, default=Path("../Steppe2HF/AyVAE-2D"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()

    merged, sources = merge(arguments.source_dir)
    statistics = sources["statistics"]
    center, scale = statistics["center"], statistics["scale"]
    opaque = opaque_interior(merged, arguments.device)
    alpha_center, alpha_scale = center[ayvae.RGB_CHANNELS:], scale[ayvae.RGB_CHANNELS:]
    parameters = {
        name: sum(value.numel() for key, value in merged.items() if key.startswith(prefix))
        for name, prefix in ayvae.FILE_PREFIXES.items()
    }
    info = {
        "format": ayvae.FORMAT,
        "format_version": ayvae.FORMAT_VERSION,
        "name": "AyVAE",
        "version": VERSION,
        "latent_format": ayvae.LATENT_FORMAT,
        "latent_channels": ayvae.LATENT_CHANNELS,
        "rgb_channels": ayvae.RGB_CHANNELS,
        "alpha_channels": ayvae.ALPHA_CHANNELS,
        "spatial_compression": ayvae.COMPRESSION,
        "rgb_center": center[: ayvae.RGB_CHANNELS],
        "rgb_scale": scale[: ayvae.RGB_CHANNELS],
        "alpha_scale": ayvae.alpha_rms_scale(alpha_center, alpha_scale, opaque),
        "alpha_raw_center": alpha_center,
        "alpha_raw_scale": alpha_scale,
        "alpha_opaque_interior": opaque,
        "statistics": {"training": statistics["training"], "training_views": statistics["training_views"]},
        "efforts": ayvae.EFFORTS,
        # exact context of the tiled stages, in latent cells (see steppe/ayvae_tiling.py)
        "halos": {
            "encoder": {"stem": ayvae.AyVAEEncoder.STEM_HALO, "tail": ayvae.AyVAEEncoder.TAIL_HALO},
            "teacher": {"low": ayvae.TeacherDecoder.LOW_HALO, "high": ayvae.TeacherDecoder.HIGH_HALO},
            "wit": {"low": 16, "high": ayvae.JointDecoder.HIGH_HALO},
            "preview": {"high": ayvae.JointDecoder.HIGH_HALO},
        },
        "parameters": parameters,
        "provenance": sources["provenance"],
        "source_bundles": {name: {"file": SOURCES[name], "sha256": SOURCE_DIGESTS[name]} for name in SOURCES},
    }
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    output = arguments.output_dir / FILE_NAME
    ordered = {key: merged[key].contiguous() for key in sorted(merged)}
    save_file(ordered, str(output), metadata={ayvae.METADATA_KEY: json.dumps(info)})
    (arguments.output_dir / "config.json").write_text(json.dumps(catalog(parameters), indent=2) + "\n")
    print(json.dumps({"file": str(output), "tensors": len(ordered), "bytes": output.stat().st_size,
                      "sha256": file_digest(output), "parameters": parameters}, indent=2))


if __name__ == "__main__":
    main()
