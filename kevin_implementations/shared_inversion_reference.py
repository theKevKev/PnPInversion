"""Compare released editing pipelines from one saved SD v1.4 inversion per image."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from safetensors.torch import load_file, save_file
import torch

from .controlnet_reference import (
    BASE_MODEL, CONTROL_MODELS, METHODS, compare, prompt, source_image,
)


ZERO_CONTROL = "ddim-target-only"


def fingerprints(pipe):
    result = {}
    for name in ("unet", "vae", "text_encoder"):
        digest = hashlib.sha256()
        parameters = dict(getattr(pipe, name).named_parameters())
        if name == "vae":
            # Use the legacy names for equivalent attention layers in recent Diffusers.
            aliases = ((".to_q.", ".query."), (".to_k.", ".key."),
                       (".to_v.", ".value."), (".to_out.0.", ".proj_attn."))
            for key in tuple(parameters):
                for current, legacy in aliases:
                    if current in key:
                        parameters[key.replace(current, legacy)] = parameters.pop(key)
                        break
        for key, tensor in sorted(parameters.items()):
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        result[name] = digest.hexdigest()
    return result


def save_edit(run, method, item, image):
    path = run / method / "annotation_images" / item["image_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.jpg")
    image.save(temporary)
    temporary.replace(path)


def missing_edit(run, method, item):
    return not (run / method / "annotation_images" / item["image_path"]).is_file()


def run_baselines(run, items, steps, device):
    from models.p2p.attention_control import make_controller, register_attention_control
    from models.p2p.inversion import DirectInversion, NullInversion
    from models.p2p.p2p_guidance_forward import p2p_guidance_forward, direct_inversion_p2p_guidance_forward
    from models.p2p_editor import P2PEditor
    from utils.utils import latent2image
    import numpy as np

    pipe = P2PEditor([], torch.device("cpu"), num_ddim_steps=steps, dtype=torch.float16).ldm_stable
    settings = {
        "backbone": BASE_MODEL,
        "parameters_sha256": fingerprints(pipe),
        "scheduler": dict(pipe.scheduler.config),
        "timesteps": pipe.scheduler.timesteps.tolist(),
        "alphas_cumprod": pipe.scheduler.alphas_cumprod.tolist(),
        "guidance": 7.5,
    }
    config_path = run / "shared_setup.json"
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise RuntimeError("Existing outputs use a different backbone or schedule. Choose a new run directory.")
    config_path.write_text(json.dumps(settings, indent=2) + "\n")
    pipe.to(device)
    (run / "latents").mkdir(exist_ok=True)
    for image_id, item in items.items():
        ddim_pending = missing_edit(run, METHODS[0], item)
        direct_pending = missing_edit(run, METHODS[1], item)
        if not (ddim_pending or direct_pending):
            continue
        print(f"Baseline image {image_id}", flush=True)
        prompts = [prompt(item, "original_prompt"), prompt(item, "editing_prompt")]
        inversion = NullInversion(pipe, num_ddim_steps=steps)
        inversion.init_prompt(prompts[0])
        register_attention_control(pipe, None)
        latent_path = run / "latents" / f"{image_id}.safetensors"
        if not latent_path.exists():
            _, trajectory = inversion.ddim_inversion(np.array(source_image(run / "cohort", item)))
            temporary = latent_path.with_suffix(".tmp")
            save_file({"trajectory": torch.stack(trajectory).cpu().contiguous()}, temporary)
            temporary.replace(latent_path)
        trajectory = load_file(latent_path)["trajectory"].to(device)
        z_t = trajectory[-1]
        words = item["blended_word"].split()
        blend = ((words[0],), (words[1],)) if words else None
        equalizer = {"words": (words[1],), "values": (2,)} if words else None
        controller_options = {
            "pipeline": pipe, "prompts": prompts, "is_replace_controller": False,
            "cross_replace_steps": {"default_": 0.4}, "self_replace_steps": 0.6,
            "blend_words": blend, "equilizer_params": equalizer,
            "num_ddim_steps": steps, "device": device,
        }
        if ddim_pending:
            # DDIM uses the same empty-prompt embedding at every step.
            latents, _ = p2p_guidance_forward(
                pipe, prompts, make_controller(**controller_options),
                latent=z_t.clone(), num_inference_steps=steps, guidance_scale=settings["guidance"],
                uncond_embeddings=[inversion.context[:1]] * steps,
            )
            save_edit(run, METHODS[0], item, Image.fromarray(latent2image(pipe.vae, latents)[-1]))
            print(f"{METHODS[0]} {image_id} saved", flush=True)
        if direct_pending:
            direct = DirectInversion(pipe, num_ddim_steps=steps)
            direct.init_prompt(prompts)
            register_attention_control(pipe, None)
            offsets = direct.offset_calculate(trajectory, 0, 0.0, settings["guidance"])
            latents, _ = direct_inversion_p2p_guidance_forward(
                pipe, prompts, make_controller(**controller_options),
                latent=z_t.clone(), num_inference_steps=steps, guidance_scale=settings["guidance"],
                noise_loss_list=offsets,
            )
            save_edit(run, METHODS[1], item, Image.fromarray(latent2image(pipe.vae, latents)[-1]))
            print(f"{METHODS[1]} {image_id} saved", flush=True)


def run_control(run, items, modality, device):
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline

    zero = modality == "zero"
    method = ZERO_CONTROL if zero else f"controlnet-{modality}"
    modality = "depth" if zero else modality
    pending = {key: item for key, item in items.items() if missing_edit(run, method, item)}
    if not pending:
        return
    settings = json.loads((run / "shared_setup.json").read_text())
    controlnet = ControlNetModel.from_pretrained(
        CONTROL_MODELS[modality], torch_dtype=torch.float16, use_safetensors=True, variant="fp16",
    )
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE_MODEL, controlnet=controlnet, torch_dtype=torch.float16,
        variant="fp16", safety_checker=None, requires_safety_checker=False,
    )
    if fingerprints(pipe) != settings["parameters_sha256"]:
        raise RuntimeError("The ControlNet pipeline's base parameters differ from the baseline.")
    pipe.scheduler = DDIMScheduler.from_config(settings["scheduler"], timestep_spacing="leading")
    steps = len(settings["timesteps"])
    pipe.scheduler.set_timesteps(steps)
    torch.testing.assert_close(
        pipe.scheduler.alphas_cumprod, torch.tensor(settings["alphas_cumprod"]), rtol=0, atol=0,
    )
    if pipe.scheduler.timesteps.tolist() != settings["timesteps"] or pipe.scheduler.init_noise_sigma != 1:
        raise RuntimeError("The ControlNet pipeline would alter the timestep grid or starting latent.")
    print("Verified identical base weights, timestep grid, and unit latent scaling.", flush=True)
    pipe.to(device)
    if device.type == "mps":
        pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    for image_id, item in pending.items():
        latent = load_file(run / "latents" / f"{image_id}.safetensors")["trajectory"][-1]
        with Image.open(run / modality / f"{image_id}.png") as control:
            edited = pipe(
                prompt=prompt(item, "editing_prompt"),
                image=control.convert("RGB"),
                latents=latent,
                height=512,
                width=512,
                num_inference_steps=steps,
                guidance_scale=settings["guidance"],
                controlnet_conditioning_scale=0.0 if zero else 1.0,
            ).images[0]
        save_edit(run, method, item, edited)
        print(f"{method} {image_id} saved", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baselines", "pose", "depth", "zero", "compare"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "compare":
        compare(args.run, (*METHODS, ZERO_CONTROL))
        return
    items = json.loads((args.run / "cohort" / "mapping_file.json").read_text())
    device = torch.device(args.device)
    if args.stage == "baselines":
        run_baselines(args.run, items, args.steps, device)
    else:
        run_control(args.run, items, args.stage, device)


if __name__ == "__main__":
    main()
