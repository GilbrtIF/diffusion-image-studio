"""Local SD 1.5 roof-mask experiment on the 512px cabin scene."""
import argparse
import os
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
BOX = (152, 284, 280, 412)
ROOF = [(179, 337), (182, 332), (239, 332), (247, 335),
        (255, 344), (251, 349), (241, 344), (181, 345)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--seed", type=int, default=222)
    parser.add_argument("--strength", type=float, default=0.85)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--low-vram", action="store_true")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Gambar tidak ditemukan: {args.image}")
    if not 0.05 <= args.strength <= 1:
        parser.error("Strength harus antara 0.05 dan 1.")
    with Image.open(args.image) as source:
        if source.size != (512, 512):
            parser.error("Gunakan gambar kabin 512 x 512 dari uji strength 0.35.")
        image = source.convert("RGB")
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).polygon(ROOF, fill=255)
    out = ROOT / "outputs" / "inpainting"
    out.mkdir(exist_ok=True, parents=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.preview:
        preview = image.copy()
        preview.paste((255, 60, 100), mask=mask.point(lambda x: round(x * 0.65)))
        path = out / f"{stamp}_preview.png"
        preview.save(path)
        print("Area merah muda akan diedit:", path)
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    cache = os.environ.setdefault("HF_HUB_CACHE", str(ROOT.parent / "hf-cache" / "hub"))
    from generate import MODEL
    import torch
    from diffusers import StableDiffusionInpaintPipeline, EulerAncestralDiscreteScheduler

    if not torch.cuda.is_available():
        raise SystemExit("Jalankan dengan Python CUDA di .venv proyek.")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        MODEL, cache_dir=cache, local_files_only=True, variant="fp16",
        torch_dtype=torch.float16, use_safetensors=True,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    if args.low_vram:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()
    patch = image.crop(BOX)
    with torch.inference_mode():
        result = pipe(
            prompt="Watercolor painting of a wooden lakeside cabin, thick fresh white snow covering the roof, soft blue shadows, winter landscape",
            negative_prompt="text, watermark, blurry, extra houses",
            image=patch.resize((512, 512), Image.Resampling.LANCZOS),
            mask_image=mask.crop(BOX).resize((512, 512), Image.Resampling.NEAREST),
            width=512, height=512, num_inference_steps=30, guidance_scale=7.5,
            strength=args.strength, generator=torch.Generator(device="cpu").manual_seed(args.seed),
        )
    if result.nsfw_content_detected and result.nsfw_content_detected[0]:
        raise SystemExit("Gambar disaring. Tidak ada hasil disimpan.")
    replacement = result.images[0].resize(patch.size, Image.Resampling.LANCZOS)
    blend = mask.crop(BOX).filter(ImageFilter.GaussianBlur(0.8))
    blend = Image.composite(blend, Image.new("L", patch.size), mask.crop(BOX))
    image.paste(replacement, BOX[:2], blend)
    path = out / f"{stamp}_roof_{args.seed}.png"
    image.save(path)
    print("Gambar tersimpan:", path)
    print(f"Puncak alokasi PyTorch: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
