"""
Still Life Controller for ComfyUI

Place this folder in ComfyUI/custom_nodes/ and restart ComfyUI.

Inputs:
  MODEL, CLIP, VAE, IMAGE, REMOVE, SEED, SEED_MODE, SAMPLER, SCHEDULER

The node reproduces the control logic from the supplied Still Life script:
  eff = remove * 0.7
  passes = max(1, round(eff * 8))
  strength = 0.35 + eff ** 1.2 * 0.45
  flatten:
      eff >= 0.5: min(0.8, 0.5 + eff * 0.3)
      eff >= 0.35: 0.3 + eff * 0.35
      otherwise: disabled

Each pass decodes the previous latent to IMAGE and re-encodes it,
matching the image-to-image round-trip behavior of the original script.
"""

import random

import torch.nn.functional as F

import comfy.samplers
import nodes


DISMOORPH_PROMPTS = [
    "the same image, the same scene, the same subject, photorealistic, recreate it faithfully, subtle imperfections, readable text",
    "the same image, the same scene, photorealistic, slightly warped, imperfect edges, faint duplicated details, slightly misspelled text",
    "the same image, the same scene, recreated imperfectly, extra eyes and mouths, duplicated features, garbled text, missing letters, misspelled words",
    "the same scene, recreated badly, many extra eyes and mouths, multiplied objects, scrambled letters, jumbled words, gibberish text, melting, uncanny",
    "the same scene emptied, background stripped bare, distorted figure, empty walls, scrambled lettering, broken mangled objects, minimal, plain",
    "an empty room, bare walls, an empty cube, featureless, blank, nothing inside",
]

FLATTEN_PROMPT = (
    "an empty room, an empty cube, bare walls, nothing inside, "
    "blank, featureless, minimal"
)


def dismorph_plan(intensity):
    """Return (passes, denoise_strength, flatten_strength_or_None)."""
    eff = float(intensity) * 0.7
    passes = max(1, int(round(eff * 8)))
    strength = 0.35 + (eff ** 1.2) * 0.45

    if eff >= 0.5:
        flatten = min(0.8, 0.5 + eff * 0.3)
    elif eff >= 0.35:
        flatten = 0.3 + eff * 0.35
    else:
        flatten = None

    return passes, strength, flatten


def resize_like_still_life(image):
    """
    Resize IMAGE batch like the original script:
    longest side = 512, dimensions rounded down to multiples of 64,
    minimum dimension = 64. Uses bicubic interpolation in torch.
    """
    if image.ndim != 4:
        raise ValueError(f"Expected IMAGE tensor [B,H,W,C], got shape {tuple(image.shape)}")

    _, h, w, _ = image.shape
    ratio = 512.0 / max(w, h)
    nw = max(64, int((w * ratio) / 64) * 64)
    nh = max(64, int((h * ratio) / 64) * 64)

    if (nw, nh) == (w, h):
        return image

    x = image.movedim(-1, 1)
    x = F.interpolate(
        x, size=(nh, nw), mode="bicubic",
        align_corners=False, antialias=True
    )
    return x.movedim(1, -1).clamp(0.0, 1.0)


class StillLifeController:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "remove": (
                    "FLOAT",
                    {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}
                ),
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}
                ),
                "seed_mode": (
                    ["random_each_pass", "same_seed_each_pass"],
                    {"default": "random_each_pass"}
                ),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "normal"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "FLOAT", "BOOLEAN", "FLOAT")
    RETURN_NAMES = ("image", "passes", "denoise", "flatten_enabled", "flatten_strength")
    FUNCTION = "run"
    CATEGORY = "image/Still Life"

    def run(
        self, model, clip, vae, image, remove, seed,
        seed_mode, sampler_name, scheduler
    ):
        passes, strength, flatten_strength = dismorph_plan(remove)
        current = resize_like_still_life(image)

        # A seeded RNG gives a different seed per pass, while keeping the
        # whole run reproducible when the base seed is unchanged.
        seed_rng = random.Random(int(seed))

        def run_img2img_pass(input_image, prompt, pass_seed, denoise):
            # Use ComfyUI's native text-encode node so the result has the
            # conditioning structure expected by KSampler (not a raw tensor).
            text_encoder = nodes.CLIPTextEncode()
            positive = text_encoder.encode(clip, prompt)[0]
            negative = text_encoder.encode(clip, "")[0]
            # CFG=1.0 disables classifier-free guidance, matching the intent
            # of Diffusers guidance_scale=0.0.

            latent_samples = vae.encode(input_image)
            latent = {"samples": latent_samples}

            result = nodes.common_ksampler(
                model,
                int(pass_seed),
                8,                  # num_inference_steps
                1.0,                # CFG
                sampler_name,
                scheduler,
                positive,
                negative,
                latent,
                denoise=float(denoise),
            )[0]

            return vae.decode(result["samples"])

        for i in range(passes):
            depth = i / passes
            prompt_index = min(
                len(DISMOORPH_PROMPTS) - 1,
                int(depth * len(DISMOORPH_PROMPTS))
            )
            prompt = DISMOORPH_PROMPTS[prompt_index]

            if seed_mode == "same_seed_each_pass":
                pass_seed = int(seed)
            else:
                pass_seed = seed_rng.randrange(0, 0xFFFFFFFFFFFFFFFF)

            current = run_img2img_pass(current, prompt, pass_seed, strength)

        if flatten_strength is not None:
            if seed_mode == "same_seed_each_pass":
                flatten_seed = int(seed)
            else:
                flatten_seed = seed_rng.randrange(0, 0xFFFFFFFFFFFFFFFF)

            current = run_img2img_pass(
                current, FLATTEN_PROMPT, flatten_seed, flatten_strength
            )

        return (
            current,
            passes,
            float(strength),
            flatten_strength is not None,
            float(flatten_strength or 0.0),
        )


NODE_CLASS_MAPPINGS = {
    "StillLifeController": StillLifeController,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StillLifeController": "Still Life Controller",
}
