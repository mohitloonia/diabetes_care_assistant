"""Grad-CAM: which parts of the retina photo pushed the model towards "refer"?

Idea (Selvaraju et al., 2017):
1. Take the last convolution layer's output: 1280 small maps (12 x 12 for a
   384-pixel image), each showing where one learned pattern appears.
2. Ask how much the referral score would change if each map got stronger
   (its gradient). Average that over the map: this is the map's importance.
3. Add the maps up, weighted by importance, keep only the positive part
   (areas that raise the score), and stretch the result over the image.
"""

import threading

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from torch import nn

from diabetes_care.retina.model import referral_probability


# The website shares one model between all visitors, and Grad-CAM temporarily changes it (hooks and
# gradients). Without this lock, two photos at the same moment could swap heatmaps.
ONE_AT_A_TIME = threading.Lock()


def gradcam(model: nn.Module, image_tensor: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
    """Heatmap and logits for one image; safe when several people use the app at once."""
    with ONE_AT_A_TIME:
        return compute_gradcam(model, image_tensor)


def compute_gradcam(model: nn.Module, image_tensor: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
    """Heatmap (values 0-1, same size as the last-layer maps) and the model's logits.

    image_tensor: one prepared image, shape (1, 3, H, W).
    """
    model.eval()
    saved = {}

    def keep_maps(module, inputs, output):
        saved["maps"] = output
        output.register_hook(lambda grad: saved.update(grads=grad))  # runs during backward()

    hook = model.features[-1].register_forward_hook(keep_maps)  # last conv block of EfficientNet
    try:
        logits = model(image_tensor)
        model.zero_grad()
        referral_probability(logits).sum().backward()
    finally:
        hook.remove()  # always remove, or every later prediction would keep adding hooks

    maps, grads = saved["maps"][0], saved["grads"][0]           # (1280, h, w) each
    importance = grads.mean(dim=(1, 2))                          # one number per map
    heatmap = torch.relu((importance[:, None, None] * maps).sum(dim=0))
    heatmap = heatmap / heatmap.max() if heatmap.max() > 0 else heatmap
    return heatmap.detach().cpu().numpy(), logits.detach()


def overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.4) -> Image.Image:
    """Colour the heatmap (blue = low, red = high) and lay it over the photo."""
    heat = Image.fromarray(np.uint8(heatmap * 255)).resize(image.size, Image.Resampling.BILINEAR)
    coloured = colormaps["jet"](np.asarray(heat) / 255.0)[:, :, :3]  # drop the alpha channel
    coloured = Image.fromarray(np.uint8(coloured * 255))
    return Image.blend(image.convert("RGB"), coloured, alpha)
