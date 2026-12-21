"""
Released Steppe models (upscalers and latent translators) and their Hugging Face repositories. Every model repository also has a `config.json`
catalog (model list, versions, recommended settings); it is fetched when a model is loaded to report newer
releases.
"""

import json
import logging
from dataclasses import dataclass

logger = logging.getLogger("steppe")

CATALOG_FILE_NAME = "config.json"


TASK_UPSCALE = "upscale"
TASK_TRANSLATE = "translate"


@dataclass(frozen=True)
class CatalogEntry:
    """
    latent_space: latent space of the output (upscalers: also of the input).
    source_latent_space: input latent space of translators; empty for upscalers.
    """

    file_name: str
    repository: str
    latent_space: str
    kind: str
    version: str
    description: str
    source_latent_space: str = ""

    @property
    def task(self) -> str:
        return TASK_TRANSLATE if self.source_latent_space else TASK_UPSCALE


# Latent space, short repository name, filename prefix and display name.
AYVAE_SOURCES = (
    ("qwen_image_2_1", "Qwen-Image2.1", "qwen_image_2_1", "Qwen Image 2.1"),
    ("ming_image", "Ming0.2", "ming_0_2", "Ming Image 0.2"),
    ("wan_2_1", "Wan2.1", "wan_2_1", "Wan 2.1"),
    ("h3_image", "H3", "h3", "MiniMax-H3-Image"),
    ("sdxl", "SDXL", "sdxl", "SDXL"),
    ("flux_1", "Flux.1", "flux_1", "FLUX.1"),
    ("sd_1_5", "SD1.5", "sd_1_5", "SD 1.5"),
    ("sd_3_5", "SD3.5", "sd_3_5", "SD 3.5"),
    ("kvae_2d_3_0", "KVAE3.0", "kvae_3_0", "KVAE-2D-3.0"),
    ("dinac3_96", "dinac3-96", "dinac3_96", "dinac3_96"),
    ("flux_2", "Flux.2", "flux_2", "FLUX.2"),
)


def ayvae_models() -> tuple[CatalogEntry, ...]:
    entries = []
    for size, variant in ((500, "1step"), (500, "base"), (100, "1step"), (20, "1step")):
        steps = 6 if variant == "base" else 1
        entries.append(CatalogEntry(
            file_name=f"steppe_ayvae_2d_{size}M_{variant}.safetensors",
            repository="TensorForger/Steppe-AyVAE-2D",
            latent_space="ayvae_v1",
            kind="flow" if variant == "base" else "single_step",
            version="1.0",
            description=f"AyVAE 2× RGBA upscaler, {size}M, {steps} step{'s' if steps > 1 else ''}.",
        ))
    for source, short_name, prefix, display in AYVAE_SOURCES:
        for variant in ("1step", "base"):
            steps = "four steps" if variant == "base" else "one step"
            channels = "RGBA" if source in ("ming_image", "qwen_image_2_1") else "RGB"
            entries.append(CatalogEntry(
                file_name=f"steppe_{prefix}_to_ayvae_2d_100M_{variant}.safetensors",
                repository=f"TensorForger/Steppe-{short_name}-to-AyVAE-2D",
                latent_space="ayvae_v1",
                kind="flow" if variant == "base" else "single_step",
                version="1.0",
                description=f"{display} → AyVAE, {channels} images, {steps}.",
                source_latent_space=source,
            ))
    return tuple(entries)


CATALOG: tuple[CatalogEntry, ...] = (
    CatalogEntry(
        file_name="steppe_wan_2_1_200M_1step.safetensors",
        repository="TensorForger/Steppe-Wan2.1",
        latent_space="wan_2_1",
        kind="single_step",
        version="1.0",
        description="Default: single step, quality of the 20 step base model.",
    ),
    CatalogEntry(
        file_name="steppe_wan_2_1_200M_base.safetensors",
        repository="TensorForger/Steppe-Wan2.1",
        latent_space="wan_2_1",
        kind="flow",
        version="1.0",
        description="Multi step base model: most control (steps, CFG on hff), research; same quality as the 1-step model.",
    ),
    CatalogEntry(
        file_name="steppe_wan_2_1_20M_1step.safetensors",
        repository="TensorForger/Steppe-Wan2.1",
        latent_space="wan_2_1",
        kind="single_step",
        version="1.0",
        description="Lite: single step, 10x smaller; very large outputs, real time use.",
    ),
    CatalogEntry(
        file_name="steppe_flux_2_200M_1step.safetensors",
        repository="TensorForger/Steppe-Flux.2",
        latent_space="flux_2",
        kind="single_step",
        version="1.0",
        description="FLUX.2 default: single step, quality of the 30 step base model (images).",
    ),
    CatalogEntry(
        file_name="steppe_flux_2_200M_base.safetensors",
        repository="TensorForger/Steppe-Flux.2",
        latent_space="flux_2",
        kind="flow",
        version="1.0",
        description="FLUX.2 multi step base model: most control (steps, CFG on hff), research; same quality as the 1-step model.",
    ),
    CatalogEntry(
        file_name="steppe_flux_2_20M_1step.safetensors",
        repository="TensorForger/Steppe-Flux.2",
        latent_space="flux_2",
        kind="single_step",
        version="1.0",
        description="FLUX.2 lite: single step, 10x smaller; very large outputs, real time use (with a tiny decoder).",
    ),
    CatalogEntry(
        file_name="steppe_h3_video_259M_4step.safetensors",
        repository="TensorForger/Steppe-H3-Video",
        latent_space="h3_video",
        kind="multistep_student",
        version="1.0",
        description="MiniMax-H3 video default. Four distilled Euler steps for spatial and temporal upscaling.",
    ),
    CatalogEntry(
        file_name="steppe_h3_video_259M_base.safetensors",
        repository="TensorForger/Steppe-H3-Video",
        latent_space="h3_video",
        kind="flow",
        version="1.0",
        description="MiniMax-H3 video base model. 30 Euler steps by default for spatial and temporal upscaling.",
    ),
    CatalogEntry(
        file_name="steppe_h3_to_flux_2_200M_1step.safetensors",
        repository="TensorForger/Steppe-H3-to-Flux.2",
        latent_space="flux_2",
        kind="single_step",
        version="1.0",
        description="MiniMax-H3-Image -> FLUX.2 translator, default: single step, close to the 30 step base model.",
        source_latent_space="h3_image",
    ),
    CatalogEntry(
        file_name="steppe_h3_to_flux_2_200M_base.safetensors",
        repository="TensorForger/Steppe-H3-to-Flux.2",
        latent_space="flux_2",
        kind="flow",
        version="1.0",
        description="MiniMax-H3-Image -> FLUX.2 translator, multi step base model: best quality, most control (steps, CFG on hff).",
        source_latent_space="h3_image",
    ),
) + ayvae_models()
CATALOG_BY_FILE_NAME = {entry.file_name: entry for entry in CATALOG}


def download_model(entry: CatalogEntry, directory: str) -> str:
    """
    returns:
        local path of the model file, downloaded into `directory` if missing
    """
    from huggingface_hub import hf_hub_download

    logger.info("Steppe: downloading %s from %s", entry.file_name, entry.repository)
    return hf_hub_download(repo_id=entry.repository, filename=entry.file_name, local_dir=directory)


def fetch_repository_catalog(repository: str) -> dict | None:
    """
    returns:
        parsed `config.json` of the model repository (cached by huggingface_hub), None when offline or failing
    """
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=repository, filename=CATALOG_FILE_NAME, etag_timeout=5)
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        logger.debug("Steppe: catalog of %s unavailable: %s", repository, error)
        return None


def report_updates(repository: str, file_name: str, local_version: str | None) -> None:
    """
    Logs a notice when the repository catalog lists a newer version of a loaded model.
    """
    catalog = fetch_repository_catalog(repository)
    if catalog is None:
        return
    remote = catalog.get("models", {}).get(file_name)
    if remote is None or local_version is None:
        return
    if parse_version(remote.get("version", "0")) > parse_version(local_version):
        logger.warning(
            "Steppe: %s %s is available (local %s), delete the file to download the new version",
            file_name,
            remote["version"],
            local_version,
        )


def parse_version(version: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return (0,)
