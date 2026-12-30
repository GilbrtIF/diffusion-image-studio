"""Compare SD 1.5 strengths offline. Place beside generate.py."""
import argparse
import os
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--strength", nargs="+", type=float, default=[0.35, 0.65])
    parser.add_argument("--prompt", default=(
        "Watercolor painting of a small wooden cabin beside a calm mountain lake "
        "in winter, snow-covered fir trees, snowy peaks, warm golden sunrise, reflections"
    ))
    parser.add_argument("--seed", type=int, default=222)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--low-vram", action="store_true")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"File tidak ditemukan: {args.source}")
    if not 1 <= args.steps <= 150 or not args.prompt.strip():
        parser.error("Isi prompt dan pilih 1 sampai 150 langkah.")
    if any(not 0 < s <= 1 or s * args.steps < 1 for s in args.strength):
        parser.error("Strength harus > 0 dan <= 1, dengan minimal satu langkah efektif.")
    with Image.open(args.source) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image.size != (512, 512):
        parser.error("Uji awal ini memakai PNG atau WebP berukuran 512 x 512.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    cache = os.environ.setdefault("HF_HUB_CACHE", str(root.parent / "hf-cache" / "hub"))
    from generate import MODEL
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline, EulerAncestralDiscreteScheduler

    if not torch.cuda.is_available():
        raise SystemExit("CUDA tidak tersedia. Gunakan Python dari .venv proyek.")
    print("Memuat model lokal dari", cache)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL, cache_dir=cache, local_files_only=True, use_safetensors=True,
        variant="fp16", torch_dtype=torch.float16,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    if args.low_vram:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()

    folder = root / "outputs" / "img2img"
    folder.mkdir(parents=True, exist_ok=True)
    for strength in args.strength:
        print(f"Strength {strength}, seed {args.seed}")
        with torch.inference_mode():
            result = pipe(
                prompt=args.prompt, image=image.copy(), strength=strength,
                negative_prompt="blurry, low quality, text, watermark",
                generator=torch.Generator(device="cpu").manual_seed(args.seed),
                num_inference_steps=args.steps, guidance_scale=7.5,
            )
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            print("Hasil disaring. Coba prompt lain.")
            continue
        target = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}_seed{args.seed}_strength{strength}.png"
        with target.open("xb") as output:
            result.images[0].save(output, format="PNG")
        print("Gambar tersimpan:", target)
    print(f"Puncak alokasi PyTorch: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
