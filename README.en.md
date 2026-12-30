# Still Life Controller for ComfyUI

🌐 [Русский](README.md) | [English](README.en.md)

The original [Still-Life-Generator](https://github.com/spiz333/Still-Life-Generator) was created by **spiz333**. Its functionality has been implemented as a controller for ComfyUI, so the generator can be used directly inside a workflow.

![Controller and output example](assets/workflow.png)

## 📦 What to download

You need a model in `.safetensors` checkpoint format.
The [model we picked](https://huggingface.co/stabilityai/sd-turbo) seems to do a better job at generating Still Life memes than the one used by the original generator. Feel free to use any other model you like.

Place it in:

```text
ComfyUI/models/checkpoints/
```

## 🧩 Installing the controller

Place the `comfyui-still-life-controller` folder in:

```text
ComfyUI/custom_nodes/
```

The controller should appear under **image → Still Life → Still Life Controller**.

## 🔌 Connecting the workflow

1. Add `Load Checkpoint` and select a model.
2. Add `Load Image` and select an image.
3. Add an image resize node and set it to 512 pixels. The controller does not resize images.
4. Add `Still Life Controller`.
5. Connect `MODEL`, `CLIP`, and `VAE` from `Load Checkpoint` to the matching controller inputs.
6. Connect the resized image output to the controller's `image` input.
7. Connect the controller's `image` output to `Preview Image` or `Save Image`.

The repeated passes and sampler are already inside the controller, so you do not need to build them separately in the workflow.

## ⚙️ Settings

- `remove` — processing strength from `0` to `1`. Higher values mean more passes and more visible changes.
- `seed` — base seed.
- `seed_mode` — `random_each_pass` uses a separate seed for each pass; `same_seed_each_pass` repeats the same seed.
- `sampler_name` and `scheduler` — sampler settings.

On a GTX 1660, processing took about **10 seconds with the resize node set to 512 pixels**. This is an estimate: runtime depends on the number of passes and the size set by the separate resize node.
Without a resize node, processing time depends on the image size.

## ⚠️ Important

This is not a standalone generator: the controller runs inside ComfyUI and uses the connected model. You need to know a little about ComfyUI to use it — it's not hard.
