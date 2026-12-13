"""Absolute attention colors must be comparable across layers and samples."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image


def make_layout():
    return SimpleNamespace(
        image_span=(1, 5), n_input_tokens=6, image_hw=(4, 4), grid_size=(2, 2),
        patch_coords=[(0, 0, 2, 2), (2, 0, 4, 2), (0, 2, 2, 4), (2, 2, 4, 4)],
    )


def test_equal_weights_keep_the_same_color_despite_different_layer_maxima():
    from vea.viz_v2 import show_layer_grid

    attention = np.array([
        [0.8, 0.001, 0.002, 0.0001, 0.0002, 0.1967],
        [0.35, 0.001, 0.5, 0.0001, 0.0002, 0.1487],
    ], dtype=np.float32)
    figure = show_layer_grid(Image.new("RGB", (4, 4)), attention, make_layout(), [0, 1])
    other_sample = show_layer_grid(
        Image.new("RGB", (4, 4)), attention[:1], make_layout(), [0]
    )
    try:
        weak = figure.axes[1].images[1]
        strong = figure.axes[2].images[1]
        np.testing.assert_array_equal(weak.to_rgba(0.001), strong.to_rgba(0.001))
        np.testing.assert_array_equal(
            weak.to_rgba(0.001), other_sample.axes[1].images[1].to_rgba(0.001)
        )
        assert not np.array_equal(weak.to_rgba(0.002), strong.to_rgba(0.5))
        assert weak.get_array()[0, 0] == pytest.approx(0.001)
        assert strong.get_array()[0, 0] == pytest.approx(0.001)
        assert figure.axes[1].get_xlabel().startswith("Image mass: 0.33%")
        assert figure.axes[2].get_xlabel().startswith("Image mass: 50.13%")
        assert len(figure.axes) == 4  # original, two heatmaps, shared colorbar
        assert "Raw attention" in figure.axes[-1].get_xlabel()
    finally:
        figure.clear()
        other_sample.clear()


def test_constant_nonzero_attention_is_preserved_and_weak_peaks_are_not_yellow():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from vea.viz_v2 import show_attention_overlay

    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    weights = np.full((4, 4), 0.0001, dtype=np.float32)
    show_attention_overlay(Image.new("RGB", (4, 4)), weights, ax=ax)
    try:
        overlay = ax.images[1]
        np.testing.assert_allclose(overlay.get_array(), 0.0001)
        assert not np.array_equal(overlay.to_rgba(0.0001), overlay.to_rgba(0.1))
        assert overlay.get_interpolation() == "nearest"
        np.testing.assert_allclose(weights, 0.0001)
    finally:
        figure.clear()


def test_image_mass_excludes_text_tokens_and_is_not_renormalized():
    from vea.viz_v2 import layer_attention_stats

    attention = np.array([[0.8, 0.01, 0.02, 0.03, 0.04, 0.1]], dtype=np.float32)
    stats = layer_attention_stats(attention, make_layout())
    assert stats[0]["layer"] == 1
    assert stats[0]["image_attention_mass"] == pytest.approx(0.1)
    assert stats[0]["max_patch_attention"] == pytest.approx(0.04)


def test_invalid_color_boundaries_are_rejected():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from vea.viz_v2 import show_attention_overlay

    figure = Figure()
    FigureCanvasAgg(figure)
    try:
        with pytest.raises(ValueError, match="increasing"):
            show_attention_overlay(
                Image.new("RGB", (4, 4)), np.zeros((4, 4)),
                levels=(0, 0.2, 0.1, 1), ax=figure.subplots(),
            )
    finally:
        figure.clear()
