# ComfyUI-Steppe

[Interactive gallery](https://huggingface.co/spaces/TensorForger/Steppe-2-Gallery) · [Upscale an image](https://huggingface.co/spaces/TensorForger/Steppe) · [Steppe 2 collection](https://huggingface.co/collections/TensorForger/steppe-2-6b28d25d42795f912a66bdd2) · [ComfyUI](https://github.com/TensorForger/ComfyUI-Steppe)

Steppe doubles image resolution in latent space. Run the generator once, upscale its final sample and decode. Two passes give 4× without another prompt or a high-resolution diffusion pass. For video, Steppe can also double the frame rate.

[![Introducing Steppe 2.0. Matching crops compare fine lettering and glowing cactus petals at 4× with bicubic and Steppe upscaling.](https://huggingface.co/spaces/TensorForger/Steppe-2-Gallery/resolve/main/hero/steppe_hero.jpg)](https://huggingface.co/spaces/TensorForger/Steppe-2-Gallery/resolve/main/hero/steppe_hero.png)

**896 × 1152 → 3584 × 4608.** Steppe upscaled the entire poster, including the lettering. [Input PNG](https://huggingface.co/spaces/TensorForger/Steppe-2-Gallery/resolve/main/hero/steppe_poster.png) · [500M base workflow](https://huggingface.co/spaces/TensorForger/Steppe-2-Gallery/resolve/main/hero/steppe_hero_4x.json) · [Compact workflow used for the 2 GB test](https://huggingface.co/spaces/TensorForger/Steppe-2-Gallery/resolve/main/hero/steppe_hero_compact.json)

**New in 2.0** · [AyVAE-2D](https://huggingface.co/TensorForger/AyVAE-2D) adds RGB and transparent image encoding, three decoders, four [2× upscalers](https://huggingface.co/TensorForger/Steppe-AyVAE-2D) and [11 translators](#supported-models) for existing generators. Start with an image file or a sampler output. The [1.x models](#steppe-1x) still work directly with FLUX.2, Wan 2.1 and MiniMax-H3 video latents.

[Install](#installation) · [Example workflows](example_workflows/README.md) · [Route map](#route-map) · [Supported models](#supported-models) · [Settings](#settings) · [Benchmarks](#benchmarks) · [Python](#python)

## Installation

Search for **Steppe** in ComfyUI-Manager or run `comfy node install steppe`. Restart ComfyUI after installing or updating. Use a recent ComfyUI build for the generator nodes in the examples.

<details>
<summary>Manual installation and model folders</summary>

Run these commands in ComfyUI’s Python environment.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/TensorForger/ComfyUI-Steppe
python -m pip install -r ComfyUI-Steppe/requirements.txt
```

The loaders download missing Steppe weights from Hugging Face on first use. To install them manually, place the files under `ComfyUI/models/`.

| Folder | Files |
|---|---|
| `vae/` | [ayvae_2d.safetensors](https://huggingface.co/TensorForger/AyVAE-2D/blob/main/ayvae_2d.safetensors) |
| `latent_translate_models/` | One translator per source VAE and variant |
| `latent_upscale_models/` | The upscalers you plan to use |

The AyVAE upscalers and RGBA translators read the opacity calibration from the AyVAE file. Older translators in `latent_upscale_models/` still load.

</details>

## Example workflows

Open **Templates → Extensions → Steppe** in ComfyUI or drag a downloaded JSON onto the canvas. The [workflow index](example_workflows/README.md) has all examples, sample images and matched zooms. The 2.0 graphs use just ComfyUI and Steppe. Press `.` to fit a wide graph on your screen. Look in `ComfyUI/output/Steppe/` for the results. The seeds are fixed. Fine details can vary between runs.

- **From a file** · [RGB 2×](example_workflows/ayvae_rgb_2x.json) · [RGB 4×](example_workflows/ayvae_rgb_4x.json) · [RGBA 2×](example_workflows/ayvae_rgba_2x.json) · [RGBA 4×](example_workflows/ayvae_rgba_4x.json). Select a local image in **Load Image** or try the [embroidered koi](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_koi.png) and [transparent fox](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_fox.png).
- **From a photograph** · [Portrait 2×](example_workflows/ayvae_photo_lipstick_2x.json) · [Lion 4×](example_workflows/ayvae_photo_mane_4x.json) · [SD 1.5 VAE → AyVAE 4×](example_workflows/sd_1_5_vae_to_ayvae_photo_viper_4x.json). The comparison cards include matching crops of the original photograph.
- **From a native VAE** · [Encode with the original Qwen-Image VAE](example_workflows/qwen_image_vae_to_ayvae_2x.json), then translate with the Wan 2.1 image model. Start with the [woodblock print](https://huggingface.co/TensorForger/Steppe-Wan2.1-to-AyVAE-2D/resolve/main/examples/steppe_block.png) or your own file.
- **From a generator** · [FLUX.2 Klein](example_workflows/flux_2_klein_to_ayvae_4x.json) · [FLUX.3 Image Klein](example_workflows/flux_3_klein_to_ayvae_4x.json) · [MOSS-Image](example_workflows/moss_image_to_ayvae_4x.json) · [H3-Image](example_workflows/h3_image_to_ayvae_4x.json) · [Ming-Image](example_workflows/ming_image_0_2_to_ayvae_4x.json) · [Qwen-Image 2512](example_workflows/qwen_image_2512_to_ayvae_4x.json) · [Qwen-Image 2.1](example_workflows/qwen_image_2_1_to_ayvae_4x.json) · [Anima](example_workflows/anima_base_v1_to_ayvae_4x.json). The **Source files** note links to the required generator weights. The lower branch saves a native reference for comparison.
- **Compare 1.x with 2.0** · [FLUX.2](example_workflows/flux_2_compare_steppe_1_and_2.json) · [Wan 2.1](example_workflows/wan_2_1_compare_steppe_1_and_2.json) · [H3-Image](example_workflows/h3_compare_steppe_1_and_2.json). Encode one photo, then upscale the resulting latent along both paths.
- **At the original size** · [Compare both translators](example_workflows/flux_2_klein_compare_ayvae_1x.json) or [compare the three AyVAE decoders](example_workflows/ayvae_compare_decoders_rgba.json). The branches share one input latent.

[![Ming-Image workflow in ComfyUI. The upper branch translates, upscales twice and decodes with alpha. The lower branch saves the original.](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/ming_workflow.jpg)](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/ming_workflow.jpg)

[![Ming-Image 0.2 Design, 1024 × 1344 → 4096 × 5376 with transparency. Bicubic and Steppe crops show the eye, feathers and berries.](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/kingfisher.jpg)](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/kingfisher.png)

**Ming-Image 0.2 Design → AyVAE → 4× RGBA.** [Workflow JSON](example_workflows/ming_image_0_2_to_ayvae_4x.json) · [Full comparison PNG with workflow](https://huggingface.co/TensorForger/Steppe-Ming0.2-to-AyVAE-2D/resolve/main/assets/kingfisher.png) · [Try Steppe in your browser](https://huggingface.co/spaces/TensorForger/Steppe)

## Route map

Read from left to right. Select the input VAE, follow its line and decode with the VAE at the end of the line. Dashed paths keep the original image size. Click to enlarge.

[![Steppe 2.0 routes RGB and RGBA files and eleven source VAEs to AyVAE. Steppe 1.x upscales FLUX.2, Wan 2.1 and H3 video directly and translates H3 images to FLUX.2.](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/latent_routes.png)](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/latent_routes.png)

## Supported models

**Choose by VAE.** Use the VAE loaded by your generator. Models in the same row share a translator even when their names differ. Open the first column for weights and benchmarks, or pick a tested workflow on the right.

Stride is the number of pixels per latent cell along each axis. Supply one image per batch item. A singleton frame dimension is fine. Matching channel counts alone are insufficient.

| Translator | Channels · stride | Generators and checkpoints | Output | Examples |
|---|---|---|---|---|
| [FLUX.2](https://huggingface.co/TensorForger/Steppe-Flux.2-to-AyVAE-2D) | 128 packed · 16× | **FLUX.2** · [dev](https://huggingface.co/black-forest-labs/FLUX.2-dev), [Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B), [9B KV](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B-kv), [Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), [Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)<br>**FLUX.3** · [Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein), [Image Klein Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base)<br>**MOSS-Image** · [SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), [Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)<br>[Ideogram 4](https://huggingface.co/Comfy-Org/Ideogram-4), [ERNIE-Image and Turbo](https://huggingface.co/Comfy-Org/ERNIE-Image), [Lens and Turbo](https://huggingface.co/Comfy-Org/Lens), [FIBO 2.0 Edit](https://huggingface.co/Comfy-Org/Fibo-2.0) | RGB | [MOSS 4×](example_workflows/moss_image_to_ayvae_4x.json) · [Klein 4B 4×](example_workflows/flux_2_klein_to_ayvae_4x.json) · [FLUX.3 4×](example_workflows/flux_3_klein_to_ayvae_4x.json) · [Klein 9B 2×](example_workflows/flux_2_klein_9b_to_ayvae_2x.json) · [1×](example_workflows/flux_2_klein_compare_ayvae_1x.json) · [1.x vs 2.0](example_workflows/flux_2_compare_steppe_1_and_2.json) |
| [FLUX.1](https://huggingface.co/TensorForger/Steppe-Flux.1-to-AyVAE-2D) | 16 · 8× | **FLUX.1** · [dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), [Schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell), [Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev), [Krea](https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev), [Fill](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), [Depth](https://huggingface.co/black-forest-labs/FLUX.1-Depth-dev), [Canny](https://huggingface.co/black-forest-labs/FLUX.1-Canny-dev)<br>**HiDream** · [I1 Full](https://huggingface.co/HiDream-ai/HiDream-I1-Full), [I1 Dev](https://huggingface.co/HiDream-ai/HiDream-I1-Dev), [I1 Fast](https://huggingface.co/HiDream-ai/HiDream-I1-Fast), [E1.1](https://huggingface.co/HiDream-ai/HiDream-E1-1)<br>**Kandinsky** · [5.0 T2I Lite](https://huggingface.co/kandinskylab/Kandinsky-5.0-T2I-Lite), [ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)<br>[Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image), [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), [Chroma](https://huggingface.co/lodestones/Chroma), [Lumina Image 2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0), [OmniGen2](https://huggingface.co/Comfy-Org/Omnigen2_ComfyUI_repackaged), [LongCat-Image](https://huggingface.co/Meituan-LongCat/LongCat-Image), [LongCat-Image-Edit](https://huggingface.co/Meituan-LongCat/LongCat-Image-Edit), [Ovis-Image](https://huggingface.co/Comfy-Org/Ovis-Image), [Boogu-Image](https://huggingface.co/Comfy-Org/Boogu-Image), [NewBie](https://huggingface.co/Comfy-Org/NewBie-image-Exp0.1_repackaged) | RGB | [Schnell 2×](example_workflows/flux_1_schnell_to_ayvae_2x.json) · [Z-Image 4×](example_workflows/z_image_turbo_to_ayvae_4x.json) · [1×](example_workflows/flux_1_schnell_compare_ayvae_1x.json) |
| [Wan 2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1-to-AyVAE-2D) | 16 · 8× | **Qwen-Image** · [Original](https://huggingface.co/Qwen/Qwen-Image), [2512](https://huggingface.co/Qwen/Qwen-Image-2512), [Edit](https://huggingface.co/Qwen/Qwen-Image-Edit), [Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509), [Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)<br>**Wan** · [2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers), [2.2 A14B T2V](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers), [2.2 A14B I2V](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers)<br>[Krea 2 Turbo](https://huggingface.co/Comfy-Org/Krea-2), [Anima Base 1.0](https://huggingface.co/circlestone-labs/Anima), [FireRed Image Edit 1.1](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1-ComfyUI), [JoyAI Image Edit](https://huggingface.co/Comfy-Org/JoyAI-Image-Edit) | RGB | [Qwen 2512 4×](example_workflows/qwen_image_2512_to_ayvae_4x.json) · [Krea 2 4×](example_workflows/krea_2_to_ayvae_4x.json) · [Anima 4×](example_workflows/anima_base_v1_to_ayvae_4x.json) · [VAE Encode 2×](example_workflows/qwen_image_vae_to_ayvae_2x.json) · [1×](example_workflows/krea_2_compare_ayvae_1x.json) · [1.x vs 2.0](example_workflows/wan_2_1_compare_steppe_1_and_2.json) |
| [Qwen-Image 2.1](https://huggingface.co/TensorForger/Steppe-Qwen-Image2.1-to-AyVAE-2D) | 64 · 16× | [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), [Qwen-Image 2.1 Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | RGBA | [4×](example_workflows/qwen_image_2_1_to_ayvae_4x.json) · [1×](example_workflows/qwen_image_2_1_compare_ayvae_1x.json) |
| [Ming-Image 0.2](https://huggingface.co/TensorForger/Steppe-Ming0.2-to-AyVAE-2D) | 16 · 8× | [Ming-Image 0.2 Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design), [0.2 Design-Layer](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer), [0.1 Design](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design), [Qwen-Image-Layered](https://huggingface.co/Qwen/Qwen-Image-Layered) | RGBA | [4×](example_workflows/ming_image_0_2_to_ayvae_4x.json) · [1×](example_workflows/ming_image_0_2_compare_ayvae_1x.json) |
| [MiniMax-H3-Image](https://huggingface.co/TensorForger/Steppe-H3-to-AyVAE-2D) | 24 · 16× | [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | RGB | [4×](example_workflows/h3_image_to_ayvae_4x.json) · [1×](example_workflows/h3_image_compare_ayvae_1x.json) · [1.x vs 2.0](example_workflows/h3_compare_steppe_1_and_2.json) |
| [SDXL](https://huggingface.co/TensorForger/Steppe-SDXL-to-AyVAE-2D) | 4 · 8× | [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), [Refiner](https://huggingface.co/stabilityai/stable-diffusion-xl-refiner-1.0), [SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo), [Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0), [Juggernaut XL v9](https://huggingface.co/RunDiffusion/Juggernaut-XL-v9), [Illustrious XL](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0) | RGB | [2×](example_workflows/sdxl_animagine_to_ayvae_2x.json) · [1×](example_workflows/sdxl_animagine_compare_ayvae_1x.json) |
| [SD 3.5](https://huggingface.co/TensorForger/Steppe-SD3.5-to-AyVAE-2D) | 16 · 8× | [Stable Diffusion 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium), [Large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large), [Large Turbo](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-turbo) | RGB | [4×](example_workflows/sd_3_5_medium_to_ayvae_4x.json) · [1×](example_workflows/sd_3_5_medium_compare_ayvae_1x.json) |
| [SD 1.5](https://huggingface.co/TensorForger/Steppe-SD1.5-to-AyVAE-2D) | 4 · 8× | [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [DreamShaper 8](https://huggingface.co/Lykon/dreamshaper-8), [Realistic Vision V6.0 B1](https://huggingface.co/SG161222/Realistic_Vision_V6.0_B1_noVAE), [AbsoluteReality 1.81](https://huggingface.co/Lykon/absolute-reality-1.81) | RGB | [4×](example_workflows/sd_1_5_to_ayvae_4x.json) · [1×](example_workflows/sd_1_5_compare_ayvae_1x.json) · [VAE Encode 4×](example_workflows/sd_1_5_vae_to_ayvae_photo_viper_4x.json) |
| [KVAE-2D-3.0](https://huggingface.co/TensorForger/Steppe-KVAE3.0-to-AyVAE-2D) | 32 · 8× | [Kandinsky Lab KVAE-2D-3.0](https://huggingface.co/kandinskylab/KVAE-2D-3.0) | RGB | [Python](https://huggingface.co/TensorForger/Steppe-KVAE3.0-to-AyVAE-2D#use-in-python) |
| [dinac3_96](https://huggingface.co/TensorForger/Steppe-dinac3-96-to-AyVAE-2D) | 96 whitened · 16× | [dinac3_96 v2.0](https://huggingface.co/data-archetype/dinac3_96), [dflow_2b v0.9](https://huggingface.co/data-archetype/dflow_2b/blob/main/RELEASES.md) | RGB | [Python](https://huggingface.co/TensorForger/Steppe-dinac3-96-to-AyVAE-2D#use-in-python) |

- **Qwen** has three routes. Original Qwen-Image, 2512 and Edit use Wan 2.1. Qwen-Image 2.1 has its own 64-channel translator. Qwen-Image-Layered uses the Ming VAE. Select one layer before translating.
- **Wan** uses the image route here for a single latent frame. For a sequence, use [native video upscaling](#video). Anima uses this translator with `qwen_image_vae.safetensors`. Wan 2.2 TI2V-5B uses a different 48-channel VAE.
- **FLUX.2**, **FLUX.3** and **MOSS-Image** all use the FLUX.2 translator. The input is ComfyUI’s packed, normalized 128-channel latent. FLUX.1 uses an unpacked 16-channel latent. FLUX.1 Krea dev follows FLUX.1, while Krea 2 follows Wan 2.1.
- **KVAE-2D-3.0 and dinac3_96** require external encoders. Use the raw KVAE posterior mean or whitened dinac3 v2 codes. Their model cards include Python examples. Stock ComfyUI has no native encoder for either format.

## Translate to AyVAE

Start with the final `LATENT` from the sampler. For example, with **FLUX.2 Klein** select `steppe_flux_2_to_ayvae_2d_100M_1step.safetensors` in **Load Steppe Translator**.

1. Connect the sampler and translator to **Steppe Translate Latent**. This changes the latent format while preserving image size.
2. For 2×, add **Steppe Upscale Latent** and **Load Steppe Upscaler** with `steppe_ayvae_2d_500M_1step.safetensors`. For 4×, connect a second upscale node and reuse the same loader. To keep the original size, skip this step.
3. Connect the last latent and **Load AyVAE** to **AyVAE Decode**, then **Save Image**. For Ming and Qwen-Image 2.1, enable `decode_alpha` to keep transparency.

Each source has a **one-step** translator and a **base** translator. The base uses four corrected Euler steps. Both produce the same AyVAE format. Compare them on your own subjects, particularly faces, small type and translucent edges.

[![A MOSS-Image snow leopard at 960 × 1280, enlarged to 3840 × 5120. Bicubic and Steppe crops show the eye, whiskers and fur.](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/snow_leopard.jpg)](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/snow_leopard.png)

**MOSS-Image → FLUX.2 translator → AyVAE → 4× RGB.** [Workflow JSON](example_workflows/moss_image_to_ayvae_4x.json) · [Full comparison PNG with workflow](https://huggingface.co/TensorForger/Steppe-Flux.2-to-AyVAE-2D/resolve/main/assets/snow_leopard.png)

## Start from an image

Connect **Load Image → AyVAE Encode → Steppe Upscale Latent → AyVAE Decode → Save Image**. Connect **Load AyVAE** to both codec nodes and **Load Steppe Upscaler** to the upscaling node.

For **RGB** leave `encode_alpha` and `decode_alpha` off. For **RGBA** enable both and connect **MASK** from **Load Image** to the encoder’s **mask** input. The output image already contains straight alpha. Save it directly as PNG. The separate ComfyUI mask uses white for transparent pixels.

[![Butterfly on a blade of grass. Each row compares a bicubic enlargement, the Steppe result and the original photograph.](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/skipper.jpg)](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/skipper.png)

**RGB photograph → AyVAE → 2×.** The workflow takes a 656 × 880 downsample. The last column shows the original 1312 × 1760 crop for comparison. [Workflow JSON](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/skipper.json) · [Input PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_skipper.png) · [Axis-V1 source](https://huggingface.co/datasets/refine-axis/axis-v1_1k/blob/main/Cinematic_Photo/cinematic_049.jpg) by refine-axis · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Workflow JSON | Image | Scale | Model and decoder | Sample |
|---|---|---|---|---|
| [Fox cub in a wool scarf](example_workflows/ayvae_rgba_2x.json) | RGBA | 2× | 500M one-step · High | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_fox.png) |
| [The record collector](example_workflows/ayvae_rgb_2x.json) | RGB | 2× | 500M one-step · High | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_baritone.png) |
| [A koi embroidered on denim](example_workflows/ayvae_rgb_4x.json) | RGB | 4× | 500M one-step · High | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_koi.png) |
| [A festival dragon in thread](example_workflows/ayvae_rgba_4x.json) | RGBA | 4× | 500M one-step · High | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_dragon.png) |
| [Squash blossom tempura](example_workflows/ayvae_rgb_fast_4x.json) | RGB | 4× | 20M one-step · Medium | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_tempura.png) |
| [A wind-up television crab](example_workflows/ayvae_rgba_compact_2x.json) | RGBA | 2× | 100M one-step · High | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_crab.png) |
| [A raven with a brass key](example_workflows/ayvae_rgb_base_2x.json) | RGB | 2× | 500M base · High | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_rook.png) |
| [The ship on the globe](example_workflows/ayvae_compare_hff_guidance_4x.json) | RGB | 4× | Compare HFF and guidance | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_control_atlas.png) |
| [Sea slug on pink coral](example_workflows/ayvae_compare_upscalers_2x.json) | RGB | 2× | Compare all four upscalers | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_models_coral.png) |
| [Portrait in red lipstick](example_workflows/ayvae_photo_lipstick_2x.json) | RGB | 2× | 500M one-step · High | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_lipstick.png) |
| [A lion in the sun](example_workflows/ayvae_photo_mane_4x.json) | RGB | 4× | 500M one-step · High | [PNG](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_mane.png) |
| [Portrait in the mountains](example_workflows/ayvae_compare_decoders_rgb.json) | RGB | 1× | Low / Medium / High | [PNG](https://huggingface.co/TensorForger/AyVAE-2D/resolve/main/examples/steppe_cloth.png) |
| [Bumblebee with stained-glass wings](example_workflows/ayvae_compare_decoders_rgba.json) | RGBA | 1× | Low / Medium / High | [PNG](https://huggingface.co/TensorForger/AyVAE-2D/resolve/main/examples/steppe_bee.png) |

AyVAE center-crops to multiples of eight. Each 8 × 8 region becomes a cell with 32 color and 16 opacity channels. Zero opacity codes mean fully opaque. RGB-only translators supply zeros there. Check transparent contours on both light and dark backgrounds, especially with Qwen-Image 2.1.

## Settings

| AyVAE upscaler | Size | Steps | When to use it |
|---|---:|---:|---|
| [`steppe_ayvae_2d_500M_1step.safetensors`](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/blob/main/steppe_ayvae_2d_500M_1step.safetensors) | 1.01 GB | 1 | Start here for final images |
| [`steppe_ayvae_2d_500M_base.safetensors`](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/blob/main/steppe_ayvae_2d_500M_base.safetensors) | 1.00 GB | 6 | Lowest patch FID in the 2× benchmark |
| [`steppe_ayvae_2d_100M_1step.safetensors`](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/blob/main/steppe_ayvae_2d_100M_1step.safetensors) | 205 MB | 1 | Smaller model with similar detail |
| [`steppe_ayvae_2d_20M_1step.safetensors`](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/blob/main/steppe_ayvae_2d_20M_1step.safetensors) | 41 MB | 1 | Fast previews or a large second pass |

- **Decoder** · Select **High** for detail, **Medium** for speed or **Low** for a preview. All three read the same latent. Keep `tiled` on and `tile_size=0` to adapt to free VRAM. With `preview` enabled, the node shows a quick preview, then fills in detail as it decodes.
- **Steps and shift** · Leave both at 0 for the recommended schedule. The AyVAE base upscaler takes six steps and the base translators take four, both at shift 1.25. Distilled models use one call.
- **Detail** · Start at `hff=-1` for no explicit sharpness target. **Steppe Measure HFF** measures high-frequency detail on a reference image at the target resolution. Try 0.8 for fur or stitching. For 4× try 0.8 on the first pass, 0.7 on the second and a different seed for each.
- **Guidance** · Start at 1. One-step AyVAE upscalers take guidance as an input. One-step AyVAE translators ignore it. Base models use classifier-free guidance with a second network evaluation when guidance exceeds 1. Use an explicit HFF target to see the effect.
- **Advanced nodes** · Adjust `negative_hff`, `shift` and `noise_scale`. Keep the default noise for the release recipes. On the loaders, `dtype=auto` selects BF16 when supported. `compile` can speed up repeated runs at the same size after a warmup.

Steppe generates the missing detail. Lettering, small faces and repeated patterns can change. Inspect a native decode before choosing your settings.

[![Detail settings on a printed globe. Compare A and B for HFF, then B and C for guidance.](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/hff_globe.jpg)](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/hff_globe.png)

**Same seed, different detail.** After a shared 2× pass, all three branches upscale again. A and B raise HFF from 0.25 to 0.90 at guidance 1. B and C hold HFF at 0.90 and raise guidance to 1.6. Look at the rigging and paper grain.

[Compare HFF and guidance](example_workflows/ayvae_compare_hff_guidance_4x.json) · [Globe input](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_control_atlas.png) · [Compare all four upscalers](example_workflows/ayvae_compare_upscalers_2x.json) · [Coral input](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/examples/steppe_models_coral.png)

## Steppe 1.x

The original upscalers keep the native VAE. Connect **Sampler → Steppe Upscale Latent → VAE Decode** and choose the matching model in **Load Steppe Upscaler**. Use **VAE Decode (Tiled)** for large outputs.

- [Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2) and [Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1) have a 200M one-step default, a smaller 20M one-step model and a 200M base. The base defaults are 30 steps at shift 2 for FLUX.2 and 20 steps at shift 4 for Wan.
- [H3-Image → FLUX.2](https://huggingface.co/TensorForger/Steppe-H3-to-Flux.2) converts a MiniMax-H3-Image sample for the FLUX.2 decoder. Choose **Load Steppe Translator**, then **Steppe Translate Latent**. Decode directly with `flux2-vae_small` or add Steppe-Flux.2 first.
- [Steppe-H3-Video](https://huggingface.co/TensorForger/Steppe-H3-Video) works with the 24-channel [MiniMax-H3 video VAE](https://huggingface.co/MiniMaxAI/MiniMax-H3). The H3 image VAE also has 24 channels and uses a separate translator.

| Input | Workflow JSON | Decode with |
|---|---|---|
| FLUX.2, FLUX.3 or MOSS-Image | [Klein 4B · 4×](example_workflows/flux_2_klein_steppe_image_upscale_4x.json) · [MOSS · 4×](example_workflows/moss_image_steppe_image_upscale_4x.json) | FLUX.2 VAE, small decoder or [TAEF2](https://github.com/madebyollin/taesd) |
| MiniMax-H3-Image | [H3 → FLUX.2 · 1×](example_workflows/h3_image_to_flux_2_steppe_image_translate.json) | FLUX.2 VAE |
| Wan 2.1 / Qwen-Image | [Krea 2 · 4×](example_workflows/krea_2_steppe_image_upscale_4x.json) · [Wan 2.1 video · 2× space and time](example_workflows/wan_2.1_steppe_video_upscale_spatiotemporal.json) | Wan 2.1 VAE, Qwen-Image VAE or [LightTAE](https://huggingface.co/lightx2v/Autoencoders/blob/main/lighttaew2_1.safetensors) |
| MiniMax-H3 video | [H3 video · 2× space and time](example_workflows/h3_video_steppe_upscale_spatiotemporal.json) | MiniMax-H3 video VAE or [TAEH3](https://github.com/madebyollin/taehv) |

For the optional tiny VAEs, place the files in `ComfyUI/models/vae_approx/`. Load `taef2` after installing both `taef2_encoder.pth` and `taef2_decoder.pth`. For Wan or H3 video, select `lighttaew2_1.safetensors` or `taeh3.pth` respectively.

The original image comparison workflows use [rgthree-comfy](https://github.com/rgthree/rgthree-comfy).

## Video

https://github.com/user-attachments/assets/5ac3da99-5d0a-496e-b78e-5911f3075968

*Wan 2.1 1.3B · 640 × 512 at 16 fps → 1280 × 1024 at 32 fps in one pass.*

Enable `spatial` for 2× width and height, `temporal` for 2× frame rate or both. **Save at twice the input fps** when using temporal upscaling. For T input latent frames, Wan outputs 2T − 1 and H3 outputs 2T − 2. H3 encodes the first five video frames as two latent frames, then each group of 17 as five. A 22-frame clip expands from 7 to 12 latent frames and decodes to 39 video frames. Another pass gives 73.

With H3 audio and video output, use the video branch of **Separate AV Latent**. Select `steppe_h3_video_259M_4step.safetensors` (1–4 steps, default 4) or the base (30 steps, shift 2). Leave `h3_tiling=auto` to adapt to free VRAM. `full` holds the entire grid in VRAM. `tiled` keeps intermediate features in system RAM. For long clips, try `temporal_window` of 8–16 source latents in **Steppe Upscale Latent (Advanced)**. H3 aligns windows to five-latent chunks.

## Benchmarks

**2× from AyVAE.** Each method starts with the same latent from a 512 × 512 image. Patch FID compares native 256 × 256 regions of the 1024 × 1024 output with 1,000 [Axis-V1](https://huggingface.co/datasets/refine-axis/axis-v1_1k) reference photographs. Latency includes upscaling and decoding, batch one on an RTX 5090. Encoding and translation are separate.

| Method | Decoder | Patch FID ↓ | Median latency ↓ |
|---|---|---:|---:|
| 500M one-step | Medium | 1.584 | 115.5 ms |
| 500M one-step | High | 1.456 | 185.8 ms |
| 500M base | High | 1.364 | 719.3 ms |
| Decode → SPAN | High | 6.108 | 23.6 ms |
| Decode → bicubic | High | 7.675 | 19.2 ms |

[Full 2× benchmark](https://huggingface.co/TensorForger/Steppe-AyVAE-2D#benchmark) · [AyVAE reconstruction at 1×](https://huggingface.co/TensorForger/AyVAE-2D#benchmark) · [Native FLUX.2](https://huggingface.co/TensorForger/Steppe-Flux.2#benchmark) · [Native Wan 2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1#benchmark)

**Large images.** In a separate tiled test on an RTX 5090 limited to 3.5 GiB, an 8192 × 8192 image took 2.6 s to encode in RGB and 0.58 s to decode with Medium. High took 6.3 s for RGB or 12.7 s for RGBA. These times cover only the codec.

### Steppe 1.x and 2.0

For each source VAE, both versions start from the same encoding of each 512 × 512 photo. Timing includes translation where needed, a single 2× upscale and decoding to RGB. The 1.x H3 path goes through FLUX.2. All 2.0 paths go through AyVAE.

[![Time to RGB and patch FID for 34 upscaler and decoder combinations. Each panel starts from one VAE space.](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/steppe_routes_benchmark.jpg)](https://raw.githubusercontent.com/tensorforger/tensorforger/main/assets/steppe2/steppe_routes_benchmark.png)

**Patch FID / median latency** on 1,000 Axis-V1 photos, RTX 5090. Lower is better for both. Select a source for the paired workflow.

| Source | 1.x · 200M + Full | 2.0 · 100M + Medium | 2.0 · 500M + High |
|---|---:|---:|---:|
| [FLUX.2](example_workflows/flux_2_compare_steppe_1_and_2.json) | 1.751 / 168.8 ms | 2.259 / 43.8 ms | 2.045 / 193.9 ms |
| [Wan 2.1](example_workflows/wan_2_1_compare_steppe_1_and_2.json) | 4.179 / 174.1 ms | 3.195 / 43.9 ms | 2.990 / 193.8 ms |
| [MiniMax-H3-Image](example_workflows/h3_compare_steppe_1_and_2.json) | 3.950 / 180.8 ms | 6.653 / 43.9 ms | 6.387 / 193.5 ms |

**FLUX.2** gets its lowest patch FID with the 1.x 200M upscaler and the small FLUX.2 decoder (1.711 patch FID in 133.3 ms). With **Wan 2.1**, 2.0 100M and Medium improve both measures over 1.x 200M and Full. For **H3**, 1.x through FLUX.2 Small scores 3.863 patch FID in 144.3 ms. The 2.0 path with 100M and Medium is faster and has a higher patch FID.

[All 34 configurations and methodology](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/blob/main/BENCHMARK.md#steppe-1x-and-20) · [Measurements CSV](https://huggingface.co/TensorForger/Steppe-AyVAE-2D/resolve/main/routes.csv)

## Python

The `steppe` package runs independently of ComfyUI. Install PyTorch for your device, then install the package.

```bash
python -m pip install "steppe[standalone] @ git+https://github.com/TensorForger/ComfyUI-Steppe"
```

For example, start from `flux_latents` in ComfyUI’s FLUX.2 format `[B, 128, H/16, W/16]`. The loaders accept a local file or a release filename. This example uses the Hugging Face cache.

```python
from huggingface_hub import hf_hub_download
from steppe import TranslateSettings, UpscaleSettings, load_ayvae, load_translator, load_upscaler

vae = load_ayvae(hf_hub_download("TensorForger/AyVAE-2D", "ayvae_2d.safetensors"), device="cuda")
translator = load_translator("steppe_flux_2_to_ayvae_2d_100M_1step.safetensors")
upscaler = load_upscaler("steppe_ayvae_2d_500M_1step.safetensors")
translator.model.to("cuda")
upscaler.model.to("cuda")

codes = translator.translate(flux_latents, TranslateSettings(seed=917))
large = upscaler.upscale(codes, UpscaleSettings(seed=132))
rgb, _ = vae.decode(large, effort="high")
```

For an image file, start with `codes = vae.encode(rgb, alpha)`. Supply straight RGB `[B, 3, H, W]` and optional opacity `[B, 1, H, W]` in [0, 1], with height and width divisible by eight. Use `decode_alpha=True` to return opacity. See the [RGBA example](https://huggingface.co/TensorForger/Steppe-AyVAE-2D#python).

## License

The [code](LICENSE), [AyVAE-2D](https://huggingface.co/TensorForger/AyVAE-2D) and [Steppe-AyVAE-2D](https://huggingface.co/TensorForger/Steppe-AyVAE-2D) use MIT. See [NOTICE](NOTICE) for the KVAE-2D-3.0 attribution and other sources. The translator weights follow their source VAE licenses. Check the linked model card, LICENSE and NOTICE for each model.

The Qwen-Image 2.1 translator is **Built with Qwen**. The SD 3.5 translator is **Powered by Stability AI**. H3 image translators are **Powered by MiniMax-H3-Image** and use the [MiniMax-H3-Image Community License](https://huggingface.co/TensorForger/Steppe-H3-to-AyVAE-2D/blob/main/LICENSE). [H3 video weights](https://huggingface.co/TensorForger/Steppe-H3-Video/blob/main/LICENSE) have a separate license. Axis-V1 photos by refine-axis under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
