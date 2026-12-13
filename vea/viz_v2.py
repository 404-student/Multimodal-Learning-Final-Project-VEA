"""Attention heatmaps with fixed absolute bins shared by all layers and images.

Values are head-averaged attention weights from the complete input sequence.
Image tokens are never renormalized to sum to one, and layer maxima do not
change the color scale. The default yellow bin starts at a weight of 0.05 (5%).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from vea.layout import PromptLayout

__all__ = [
    "DEFAULT_ATTENTION_LEVELS",
    "layer_attention_stats",
    "show_attention_overlay",
    "show_layer_grid",
]

# Raw weights, not percentages. Edit these once to change the shared scale.
DEFAULT_ATTENTION_LEVELS = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 1.0)


def _image_attention(attention: np.ndarray, layout: PromptLayout) -> np.ndarray:
    attention = np.asarray(attention)
    if attention.ndim != 2 or attention.shape[1] != layout.n_input_tokens:
        raise ValueError("attention must have shape (n_layers, n_input_tokens)")
    start, end = layout.image_span
    if not 0 <= start < end <= attention.shape[1]:
        raise ValueError("invalid image token span")
    weights = attention[:, start:end]
    if weights.shape[1] != len(layout.patch_coords):
        raise ValueError("image token count must match patch coordinates")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("attention weights must be finite and nonnegative")
    return weights


def layer_attention_stats(attention: np.ndarray, layout: PromptLayout) -> list[dict]:
    """Raw image mass and maximum patch weight, with 1-based layer numbers."""
    weights = _image_attention(attention, layout)
    return [
        {
            "layer": layer + 1,
            "image_attention_mass": float(row.sum(dtype=np.float64)),
            "max_patch_attention": float(row.max()),
        }
        for layer, row in enumerate(weights)
    ]


def show_attention_overlay(
    image: Image.Image,
    attention_map: np.ndarray,
    alpha: float = 0.65,
    cmap: str = "viridis",
    title: str = "",
    ax=None,
    *,
    levels: Sequence[float] = DEFAULT_ATTENTION_LEVELS,
):
    """Overlay raw weights using discrete fixed bins; return the plot axis.

    Boundaries include 0 and 1. Every interval is left-inclusive and
    right-exclusive, except that weight 1 belongs to the last interval.
    """
    from matplotlib import colormaps
    from matplotlib.colors import BoundaryNorm

    boundaries = np.asarray(levels, dtype=float)
    if (
        boundaries.ndim != 1 or boundaries.size < 2
        or not np.isfinite(boundaries).all() or (np.diff(boundaries) <= 0).any()
        or boundaries[0] != 0 or boundaries[-1] != 1
    ):
        raise ValueError("levels must be finite, strictly increasing boundaries from 0 to 1")
    weights = np.asarray(attention_map)
    if weights.shape != (image.height, image.width):
        raise ValueError("attention map must match the image size")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("attention weights must be finite and nonnegative")
    if ax is None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(5, 4))
        FigureCanvasAgg(figure)
        ax = figure.subplots()
    colors = colormaps[cmap].resampled(len(boundaries) - 1)
    norm = BoundaryNorm(boundaries, ncolors=colors.N, clip=True)
    ax.imshow(image)
    ax.imshow(weights, cmap=colors, norm=norm, alpha=alpha, interpolation="nearest")
    ax.set(xticks=[], yticks=[], title=title)
    return ax


def show_layer_grid(
    image: Image.Image,
    attention: np.ndarray,
    layout: PromptLayout,
    layers: Sequence[int],
    boxes: Sequence[Sequence[float]] = (),
    *,
    levels: Sequence[float] = DEFAULT_ATTENTION_LEVELS,
    cmap: str = "viridis",
):
    """One row of the image and selected layers, with a shared absolute legend.

    Boxes use model-input coordinates. Subplot labels report the sum of raw
    image-token weights and the peak patch weight, expressed as percentages.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from vea.highlight import patch_scores_to_pixel_map
    from vea.viz import draw_boxes, show_image

    weights = _image_attention(attention, layout)
    if not layers or any(not 0 <= layer < weights.shape[0] for layer in layers):
        raise ValueError("layers must contain valid layer indices")
    height, width = layout.image_hw
    if image.size != (width, height):
        raise ValueError("image size must match the attention layout")
    stats = layer_attention_stats(attention, layout)
    figure = Figure(figsize=(3 * (len(layers) + 1), 4.2), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(layers) + 1, squeeze=False)[0]
    show_image(image, boxes=boxes, title="Image", ax=axes[0])
    for ax, layer in zip(axes[1:], layers, strict=True):
        pixel_map = patch_scores_to_pixel_map(
            weights[layer], layout.patch_coords, layout.image_hw
        )
        show_attention_overlay(
            image, pixel_map, ax=ax, title=f"Layer {layer + 1}", levels=levels, cmap=cmap
        )
        draw_boxes(ax, boxes)
        ax.set_xlabel(
            f"Image mass: {stats[layer]['image_attention_mass'] * 100:.2f}%\n"
            f"Peak patch: {stats[layer]['max_patch_attention'] * 100:.4g}%",
            fontsize=9,
        )
    colorbar = figure.colorbar(
        axes[-1].images[1], ax=axes[1:].tolist(), orientation="horizontal",
        fraction=0.12, pad=0.12, shrink=0.9, spacing="uniform", ticks=list(levels),
    )
    colorbar.set_ticklabels([f"{value * 100:g}%" for value in levels])
    colorbar.set_label("Raw attention per image token (head mean; fixed bins)")
    return figure
