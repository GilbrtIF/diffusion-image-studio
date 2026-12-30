"""Uji Text-to-Image lokal, adaptasi notebook BFGAI Gilbert."""
import argparse
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="A small wooden cabin by a mountain lake at dawn, watercolor illustration, soft mist, warm light")
    parser.add_argument("--negative", default="blurry, low quality, text, watermark")
    parser.add_argument("--scheduler", choices=["euler_a", "dpm++", "ddim"], default="euler_a")
    parser.add_argument("--seed", type=int, default=222)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--cfg", type=float, default=7.5)
    parser.add_argument("--low-vram", action="store_true", help="Pindahkan submodul secara bergantian ke GPU (lebih lambat)")
    args = parser.parse_args()
    if not args.prompt.strip() or not 1 <= args.steps <= 150 or not 1 <= args.cfg <= 20 or not 0 <= args.seed < 2**32:
        parser.error("Isi prompt, steps 1–150, cfg 1–20 dan seed 0–4294967295.")
    return args


def generate(args):
    # Select the cache before importing Hugging Face libraries.
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT.parent / "hf-cache" / "hub"))
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA tidak terdeteksi. Jalankan dengan Python dari .venv proyek.")
    from diffusers import (
        DDIMScheduler,
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        StableDiffusionPipeline,
    )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Cache model:", os.environ["HF_HUB_CACHE"])
    print("Memuat model. Eksekusi pertama memerlukan internet.")
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, variant="fp16", torch_dtype=torch.float16,
        use_safetensors=True, cache_dir=os.environ["HF_HUB_CACHE"],
    )
    schedulers = {
        "euler_a": EulerAncestralDiscreteScheduler,
        "dpm++": DPMSolverMultistepScheduler,
        "ddim": DDIMScheduler,
    }
    pipe.scheduler = schedulers[args.scheduler].from_config(pipe.scheduler.config)
    if args.low_vram:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()
    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt, negative_prompt=args.negative,
            guidance_scale=args.cfg, num_inference_steps=args.steps,
            generator=torch.Generator(device="cpu").manual_seed(args.seed),
            width=512, height=512, num_images_per_prompt=1,
        )
    if result.nsfw_content_detected and result.nsfw_content_detected[0]:
        raise SystemExit("Gambar disaring. Coba prompt lain.")
    folder = ROOT / "outputs"
    folder.mkdir(exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}_{args.scheduler}_{args.seed}.png"
    result.images[0].save(path)
    print("Gambar tersimpan:", path)
    print(f"Puncak alokasi PyTorch: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    generate(arguments())
