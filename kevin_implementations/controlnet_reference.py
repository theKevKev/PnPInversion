"""Run a pretrained ControlNet reference comparison on pose-eligible PIE-Bench edits."""

import argparse
import csv
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch

from utils.utils import load_512


BASE_MODEL = "CompVis/stable-diffusion-v1-4"
CONTROL_MODELS = {
    "pose": "lllyasviel/control_v11p_sd15_openpose",
    "depth": "lllyasviel/control_v11f1p_sd15_depth",
}
DEPTH_EXTRACTOR = "Intel/dpt-hybrid-midas"
POSE_EXTRACTOR = "lllyasviel/Annotators"
HUMAN_EXAMPLES = ("622000000001", "122000000002", "222000000001")
METHODS = ("ddim+p2p", "directinversion+p2p", "controlnet-pose", "controlnet-depth")
METRICS = ("ssim_unedit_part", "lpips_unedit_part", "clip_similarity_target_image")


def source_image(data, item):
    return Image.fromarray(load_512(str(data / "annotation_images" / item["image_path"])))


def prompt(item, name):
    return item[name].replace("[", "").replace("]", "")


def prepare(data, run, image_ids):
    from controlnet_aux import OpenposeDetector
    from transformers import pipeline

    all_items = json.loads((data / "mapping_file.json").read_text())
    cohort = run / "cohort"
    cohort.mkdir(parents=True, exist_ok=True)
    image_folder = cohort / "annotation_images"
    if not image_folder.exists():
        image_folder.symlink_to(data.resolve() / "annotation_images", target_is_directory=True)
    selected = {}
    detector = OpenposeDetector.from_pretrained(POSE_EXTRACTOR)
    (run / "pose").mkdir(exist_ok=True)
    (run / "depth").mkdir(exist_ok=True)
    for image_id in image_ids:
        item = all_items[image_id]
        path = run / "pose" / f"{image_id}.png"
        if not path.is_file():
            pose = detector(source_image(data, item), detect_resolution=512, image_resolution=512)
            if not np.asarray(pose).any():
                print(f"Excluded {image_id}: no detected body pose", flush=True)
                continue
            pose.save(path)
        selected[image_id] = item
        print(f"Pose {image_id} saved", flush=True)
    del detector
    if not selected:
        raise RuntimeError("None of the requested images has a detected pose.")

    missing_depth = [image_id for image_id in selected if not (run / "depth" / f"{image_id}.png").is_file()]
    if missing_depth:
        depth = pipeline("depth-estimation", model=DEPTH_EXTRACTOR, device="cpu")
        for image_id in missing_depth:
            control = depth(source_image(data, selected[image_id]))["depth"].convert("RGB")
            control.save(run / "depth" / f"{image_id}.png")
            print(f"Depth {image_id} saved", flush=True)
    (cohort / "mapping_file.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(f"Prepared {len(selected)} matched images in {cohort}", flush=True)


def generate(run, modality, device, steps):
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetImg2ImgPipeline

    data = run / "cohort"
    items = json.loads((data / "mapping_file.json").read_text())
    output = run / f"controlnet-{modality}" / "annotation_images"
    pending = {key: item for key, item in items.items() if not (output / item["image_path"]).is_file()}
    if not pending:
        return
    dtype = torch.float16 if device.type in {"mps", "cuda"} else torch.float32
    print(f"Loading {modality} ControlNet on {device} with {dtype}", flush=True)
    weights = {"variant": "fp16"} if dtype == torch.float16 else {}
    controlnet = ControlNetModel.from_pretrained(
        CONTROL_MODELS[modality], torch_dtype=dtype, use_safetensors=True, **weights
    )
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        BASE_MODEL, controlnet=controlnet, torch_dtype=dtype,
        safety_checker=None, requires_safety_checker=False, **weights,
    )
    pipe.scheduler = DDIMScheduler.from_config(
        pipe.scheduler.config, clip_sample=False, set_alpha_to_one=False
    )
    pipe.to(device)
    if device.type == "mps":
        pipe.enable_attention_slicing()
    strength = 0.75
    schedule_steps = ceil(steps / strength)
    for image_id, item in pending.items():
        started = perf_counter()
        image = source_image(data, item)
        with Image.open(run / modality / f"{image_id}.png") as control:
            result = pipe(
                prompt=prompt(item, "editing_prompt"),
                image=image,
                control_image=control.convert("RGB"),
                strength=strength,
                num_inference_steps=schedule_steps,
                guidance_scale=7.5,
                controlnet_conditioning_scale=1.0,
                generator=torch.Generator(device="cpu").manual_seed(1234),
            ).images[0]
        path = output / item["image_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        result.save(path)
        print(f"{modality} {image_id} saved in {perf_counter() - started:.1f}s", flush=True)


def compare(run, methods=METHODS):
    from evaluation.evaluate import calculate_metric, mask_decode
    from evaluation.matrics_calculator import MetricsCalculator

    data = run / "cohort"
    items = json.loads((data / "mapping_file.json").read_text())
    matched = {
        key: item for key, item in items.items()
        if all((run / method / "annotation_images" / item["image_path"]).is_file() for method in methods)
    }
    if not matched:
        raise RuntimeError("No image currently has completed output from every requested method.")
    if len(matched) != len(items):
        print(f"Scoring {len(matched)} of {len(items)} images with all requested outputs.", flush=True)
    calculator = MetricsCalculator("cpu", include_structure_distance=False)
    rows = []
    for image_id, item in matched.items():
        source = source_image(data, item)
        mask = np.repeat(mask_decode(item["mask"])[:, :, None], 3, axis=2)
        columns = [("Source", source)]
        for modality in CONTROL_MODELS:
            with Image.open(run / modality / f"{image_id}.png") as control:
                columns.append((modality, control.convert("RGB")))
        for method in methods:
            with Image.open(run / method / "annotation_images" / item["image_path"]) as saved:
                width, height = saved.size
                edited = saved.crop((width - 512, height - 512, width, height)).convert("RGB")
            columns.append((method, edited))
            values = [
                calculate_metric(
                    calculator, metric, source, edited, mask, mask,
                    prompt(item, "original_prompt"), prompt(item, "editing_prompt"),
                ) for metric in METRICS
            ]
            rows.append([image_id, method, *values])

        size = 256
        panel = Image.new("RGB", (size * len(columns), size + 44), "white")
        draw = ImageDraw.Draw(panel)
        draw.text((8, 5), prompt(item, "editing_prompt"), fill="black")
        for index, (label, image) in enumerate(columns):
            draw.text((index * size + 8, 24), label, fill="black")
            panel.paste(image.resize((size, size)), (index * size, 44))
        panel.save(run / f"comparison-{image_id}.jpg", quality=95)

    with (run / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("image_id", "method", *METRICS))
        writer.writerows(rows)
    with (run / "metrics_mean.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("method", "images", *METRICS))
        for method in methods:
            values = [row[2:] for row in rows if row[1] == method]
            aggregates = []
            for metric in zip(*values):
                valid = [value for value in metric if value is not None and isfinite(value)]
                aggregates.append(mean(valid) if valid else None)
            writer.writerow((method, len(values), *aggregates))
            print(method, aggregates, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate", "compare"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/PIE-Bench_v1"))
    parser.add_argument("--image-ids", nargs="+", default=HUMAN_EXAMPLES)
    parser.add_argument("--modality", choices=tuple(CONTROL_MODELS))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=12, help="Number of denoising steps for ControlNet.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "prepare":
        prepare(args.data, args.run, args.image_ids)
    elif args.stage == "generate":
        if args.modality is None:
            parser.error("--modality is required for generate")
        if args.steps < 1:
            parser.error("--steps must be positive")
        generate(args.run, args.modality, torch.device(args.device), args.steps)
    else:
        compare(args.run)


if __name__ == "__main__":
    main()
