# Diffusion Image Studio

Generate and edit 512 × 512 images locally with Stable Diffusion 1.5. These three Python scripts explore how much of a scene survives a prompt change and how to constrain an edit to a small area.

| Lakeside cabin · seed 222 | Futuristic skyline · seed 42 |
|---|---|
| ![Watercolor cabin beside a lake at sunrise](examples/cabin.webp) | ![City at sunset with purple reflections](examples/city.webp) |

## How much does strength change the scene?

The two images below start from the same cabin. Both runs use a winter prompt, Euler A, seed 222, guidance 7.5 and 30 configured steps.

| Strength 0.35 | Strength 0.65 |
|---|---|
| ![Original composition with subtle changes](examples/winter-035.webp) | ![White rooftop with a changed skyline](examples/winter-065.webp) |

At 0.35 the sun stays round and the roof stays dark. At 0.65 a white band appears on the roof, while the outline of the sun and the trees also change. For a small edit, the next experiment limits the editable region.

## Local editing with a roof mask

| Mask preview | Result · strength 0.85 |
|---|---|
| ![Pink overlay on the cabin roof](examples/mask.webp) | ![Edited cabin roof with the rest of the scene preserved](examples/roof.webp) |

The script crops a 128 × 128 patch, processes it at 512 × 512 and blends the result back through the mask. The surrounding landscape stays intact. The model distorted the roofline and did not produce convincing snow. The polygon is specific to this cabin, so other scenes require new coordinates.

## Run on Windows

Tested on an RTX 4050 Laptop GPU (6 GB), Python 3.12.10 and PyTorch 2.10.0+cu128. The scripts use FP16 and CPU offloading. From the repository root in Command Prompt:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python generate.py
```

The first run downloads [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5). The default cache is in the parent directory under `hf-cache\hub`. Set `HF_HUB_CACHE` to reuse a different cache. Model weights are excluded. Check the model card for its license and limitations.

Once the cache is complete, try the following offline. The bundled WebP files let you run each editing example independently. Original PNGs may yield slightly different results.

```cmd
set "HF_HUB_OFFLINE=1"
python generate.py --prompt "A futuristic city in Indonesia at sunset, cinematic lighting, highly detailed architecture, realistic photography" --steps 30 --seed 42
python img2img.py examples\cabin.webp --strength 0.35 0.65
python inpaint.py examples\winter-035.webp --preview
python inpaint.py examples\winter-035.webp
```

Images are saved under `outputs`. Add `--low-vram` for sequential offloading if memory is limited. In the recorded runs, peak PyTorch allocations were 2.32 GiB for the cabin generation and 2.48 GiB for the roof edit. These readings exclude memory outside the PyTorch allocator.

## Background

Gilbert Christian Rumtotmey · Informatics, UPN “Veteran” Jawa Timur

This local adaptation grew out of a Dicoding image generation project. The original notebooks explored prompt settings, scheduler comparisons, image editing and a Streamlit demo. This repository contains the standalone CLI experiments. The original coursework, deployment credentials and recordings are excluded.
