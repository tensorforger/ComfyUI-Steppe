"""
VAE latent spaces supported by Steppe upscalers and translators: the latent layout handed over by ComfyUI /
diffusers (channels, 2x2 packing), per channel normalization statistics, frame rules, spatial compression and the
models that share the VAE. Steppe models work on normalized, unpacked latents ("model space"); `normalize` /
`denormalize` convert between the two.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LatentSpace:
    """
    channels: channels of the latents as handed over (after packing).
    patch_size: 2x2 packing of the handed over latents, channel order (C, 2, 2) as in ComfyUI and diffusers; 1 = none.
    mean, std: per channel statistics of the unpacked latents, empty = handed over latents are already normalized.
    video: the VAE encodes videos (a temporal axis exists).
    compatible_models: models sharing this VAE, for error messages and tooltips.
    spatial_compression: pixels per token of the unpacked model space latents (side length).
    """

    name: str
    display_name: str
    channels: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    temporal_compression: int | None
    patch_size: int = 1
    video: bool = True
    compatible_models: str = ""
    spatial_compression: int = 8

    @property
    def model_channels(self) -> int:
        return self.channels // (self.patch_size * self.patch_size)

    def statistics(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """
        returns:
            mean, std: [1, C, 1, 1, 1], dtype: torch.float32
        """
        mean = torch.tensor(self.mean, device=device)[None, :, None, None, None]
        std = torch.tensor(self.std, device=device)[None, :, None, None, None]
        return mean, std

    def unpack(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, C * p * p, T, H, W], channel order (C, p, p)
        returns:
            latents: [B, C, T, H * p, W * p]
        """
        patch = self.patch_size
        if patch == 1:
            return latents
        batch_size, channels, frames, height, width = latents.shape
        latents = latents.reshape(batch_size, channels // (patch * patch), patch, patch, frames, height, width)
        latents = latents.permute(0, 1, 4, 5, 2, 6, 3)
        return latents.reshape(batch_size, channels // (patch * patch), frames, height * patch, width * patch)

    def pack(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, C, T, H, W], H and W multiples of the patch size
        returns:
            latents: [B, C * p * p, T, H / p, W / p], channel order (C, p, p)
        """
        patch = self.patch_size
        if patch == 1:
            return latents
        batch_size, channels, frames, height, width = latents.shape
        latents = latents.reshape(batch_size, channels, frames, height // patch, patch, width // patch, patch)
        latents = latents.permute(0, 1, 4, 6, 2, 3, 5)
        return latents.reshape(batch_size, channels * patch * patch, frames, height // patch, width // patch)

    def normalize(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, C, T, H, W], VAE latents as handed over
        returns:
            latents: [B, C_model, T, H * p, W * p], normalized model space, dtype: torch.float32
        """
        latents = self.unpack(latents.float())
        if not self.mean:
            return latents
        mean, std = self.statistics(latents.device)
        return (latents - mean) / std

    def denormalize(self, latents: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents: [B, C_model, T, H, W], normalized model space
        returns:
            latents: [B, C, T, H / p, W / p], VAE latents as handed over, dtype: torch.float32
        """
        latents = latents.float()
        if self.mean:
            mean, std = self.statistics(latents.device)
            latents = latents * std + mean
        return self.pack(latents)


WAN_2_1 = LatentSpace(
    name="wan_2_1",
    display_name="Wan 2.1 VAE",
    channels=16,
    mean=(
        -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
        0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
    ),
    std=(
        2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
        3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916,
    ),
    temporal_compression=4,
    compatible_models=(
        "Wan 2.1, Wan 2.2 14B, Qwen-Image, Krea 2 and other models using this VAE; "
        "Wan 2.2 5B uses a different VAE (48 channels)"
    ),
)

# ComfyUI and the diffusers FLUX.2 pipelines hand over the VAE latents 2x2 packed (128 channels, 1/16 of the image)
# and batch norm normalized with the VAE's own running statistics, the space the models were trained in.
FLUX_2 = LatentSpace(
    name="flux_2",
    display_name="FLUX.2 VAE",
    channels=128,
    mean=(),
    std=(),
    temporal_compression=1,
    patch_size=2,
    video=False,
    compatible_models="FLUX.2 [dev], FLUX.2 [klein], MOSS-Image and other models using this VAE; not FLUX.1",
)

# ComfyUI hands over the MiniMax-H3-Image VAE latents normalized with the VAE's own statistics, as [B, 24, 1, h, w];
# Steppe translators read them as they are (source latent space only, no upscaler).
MINIMAX_H3_IMAGE = LatentSpace(
    name="h3_image",
    display_name="MiniMax-H3-Image VAE",
    channels=24,
    mean=(),
    std=(),
    temporal_compression=1,
    video=False,
    compatible_models="MiniMax-H3-Image and other models using the H3 image VAE (24 channels, 16x)",
    spatial_compression=16,
)

MINIMAX_H3_VIDEO = LatentSpace(
    name="h3_video",
    display_name="MiniMax-H3 Video VAE",
    channels=24,
    mean=(),
    std=(),
    temporal_compression=None,  # 5 + 17n pixel frames map to 2 + 5n latents
    compatible_models="MiniMax-H3 video models with the 24-channel video VAE",
    spatial_compression=16,
)

# Image-only handoff formats. The same channel count can correspond to several incompatible VAEs.
AYVAE = LatentSpace(
    "ayvae_v1", "AyVAE-2D", 48, (), (), 1, video=False, compatible_models="AyVAE Encode or translation to AyVAE"
)
IMAGE_SOURCES = (
    LatentSpace(
        "sdxl", "SDXL VAE", 4,
        (0.0,) * 4,
        (1 / 0.13025,) * 4,
        1, video=False, compatible_models="SDXL", spatial_compression=8,
    ),
    LatentSpace(
        "sd_1_5", "SD 1.5 VAE", 4,
        (0.0,) * 4,
        (1 / 0.18215,) * 4,
        1, video=False, compatible_models="SD 1.5", spatial_compression=8,
    ),
    LatentSpace(
        "sd_3_5", "SD 3.5 VAE", 16,
        (0.0609,) * 16,
        (1 / 1.5305,) * 16,
        1, video=False, compatible_models="SD 3.5", spatial_compression=8,
    ),
    LatentSpace(
        "flux_1", "FLUX.1 VAE", 16,
        (0.1159,) * 16,
        (1 / 0.3611,) * 16,
        1, video=False, compatible_models="FLUX.1", spatial_compression=8,
    ),
    LatentSpace(
        "dinac3_96", "dinac3_96 VAE", 96,
        (),
        (),
        1, video=False, compatible_models="dinac3_96", spatial_compression=16,
    ),
    LatentSpace(
        "ming_image", "Ming Image 0.2 VAE", 16,
        (
            -0.0586, -0.0151, -0.0631, 0.0459, -0.0352, -0.0133, -0.0111, 0.0419,
            -0.0014, -0.0881, 0.0092, 0.0833, 0.0004, -0.0075, 0.0421, 0.019,
        ),
        (
            0.1275, 0.0958, 0.1072, 0.1255, 0.0866, 0.1087, 0.1125, 0.0955,
            0.1485, 0.0929, 0.0989, 0.0901, 0.1011, 0.0909, 0.1086, 0.1081,
        ),
        1, video=False, compatible_models="Ming Image 0.2", spatial_compression=8,
    ),
    LatentSpace(
        "kvae_2d_3_0", "KVAE-2D-3.0 VAE", 32,
        (
            0.0701, 0.2181, -0.215, -0.1483, -0.262, -0.0249, -0.101, -0.0892,
            -0.0864, -0.1157, -0.5594, 0.0976, -0.019, -0.1269, 0.3131, 0.1196,
            0.297, 0.3681, -0.007, -0.1479, 0.2229, 0.3058, 0.1596, -0.0709,
            0.0925, 0.2874, 0.18, 0.1544, -0.4082, 0.7076, 0.0099, -0.4004,
        ),
        (
            0.7557, 0.8321, 0.8659, 0.8238, 0.8173, 0.8416, 0.8027, 0.9145,
            0.9441, 0.9568, 0.9708, 0.9662, 0.888, 0.9661, 0.8984, 0.8751,
            0.9853, 0.8992, 0.9992, 0.9313, 0.9727, 0.942, 0.8825, 0.9456,
            0.9265, 0.8796, 0.878, 0.8101, 0.8616, 0.9596, 1.027, 0.8046,
        ),
        1, video=False, compatible_models="KVAE-2D-3.0", spatial_compression=8,
    ),
    LatentSpace(
        "qwen_image_2_1", "Qwen Image 2.1 VAE", 64,
        (
            0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
            1.8873, -1.7177, -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
            2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
            -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
            -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
            -1.0914, -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729,
            -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
            0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
        ),
        (
            3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791,
            3.0785, 3.65, 3.9308, 3.0904, 2.8778, 3.7675, 3.732, 5.0756,
            3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
            3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467,
            3.9037, 3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125,
            3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
            3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959,
            3.8747, 3.7608, 3.5735, 3.149, 3.7662, 3.6746, 3.4563, 3.8161,
        ),
        1, video=False, compatible_models="Qwen Image 2.1", spatial_compression=16,
    ),
)
LATENT_SPACES: dict[str, LatentSpace] = {
    space.name: space for space in (WAN_2_1, FLUX_2, MINIMAX_H3_IMAGE, MINIMAX_H3_VIDEO, AYVAE, *IMAGE_SOURCES)
}


def get_latent_space(name: str) -> LatentSpace:
    if name not in LATENT_SPACES:
        raise ValueError(f"unknown latent space '{name}', supported: {', '.join(LATENT_SPACES)}")
    return LATENT_SPACES[name]
