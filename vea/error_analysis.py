"""Base QA evaluation, attention inspection, and logit lens for every sample.

Inference reuses run_qa's Base method, including its prompt and decoding settings.
Reference answers and evidence boxes are used only after generation, for scoring
and annotations on diagnostic figures.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from vea.config import PROMPTS, GenerationConfig, resolve_method
from vea.data import VQASample

if TYPE_CHECKING:
    from vea.layout import PromptLayout
    from vea.models import LoadedModel

__all__ = [
    "DEFAULT_ATTENTION_LAYERS",
    "DEFAULT_MAX_NEW_TOKENS",
    "display_layers",
    "layer_attention_stats",
    "evaluate_plain_sample",
    "plot_attention_layers",
    "save_error_case",
    "summarize_results",
    "analyze_dataset",
]

# Human-readable decoder layer numbers, matching the figure's 1-based axis.
DEFAULT_ATTENTION_LAYERS = (19, 22, 23)
DEFAULT_MAX_NEW_TOKENS = GenerationConfig().max_new_tokens

_RESULT_FIELDS = (
    "sample_id", "dataset", "split", "model", "model_id", "method", "image_path",
    "question", "qa_prompt", "true_answer", "answers", "model_answer", "n_ans_tokens",
    "possibly_truncated", "is_correct", "em", "f1m", "f1", "pr", "re",
    "case_dir", "error_dir",
)


def layer_attention_stats(attention: np.ndarray, layout: PromptLayout) -> list[dict]:
    """Raw image mass and its share of total image attention across layers.

    Heads are already averaged by extract_prompt_attention. With the same head
    count in every layer, that factor cancels in the cross-layer AP ratio.
    If all image weights are zero, shares are reported as zero.
    """
    attention = np.asarray(attention)
    if attention.ndim != 2 or attention.shape[0] == 0:
        raise ValueError("attention must contain at least one layer in a 2D array")
    if attention.shape[1] != layout.n_input_tokens:
        raise ValueError("attention width must match the prompt token count")
    start, end = layout.image_span
    if not 0 <= start < end <= attention.shape[1]:
        raise ValueError("invalid image token span")
    weights = attention[:, start:end]
    if weights.shape[1] != len(layout.patch_coords):
        raise ValueError("image token count must match patch coordinates")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("image attention weights must be finite and nonnegative")
    masses = weights.sum(axis=1, dtype=np.float64)
    total = float(masses.sum())
    shares = masses / total if total > 0 else np.zeros_like(masses)
    return [
        {
            "layer": layer + 1,
            "image_attention_mass": float(masses[layer]),
            "image_attention_share_across_layers": float(shares[layer]),
            "max_patch_attention": float(weights[layer].max()),
        }
        for layer in range(attention.shape[0])
    ]


def display_layers(attention: np.ndarray, layout: PromptLayout) -> list[int]:
    """Zero-based indices for the fixed, 1-based layers 19, 22, and 23."""
    stats = layer_attention_stats(attention, layout)
    if len(stats) < max(DEFAULT_ATTENTION_LAYERS):
        raise ValueError(
            f"attention visualization requires decoder layers {DEFAULT_ATTENTION_LAYERS}, "
            f"but this model has only {len(stats)} layers"
        )
    return [layer - 1 for layer in DEFAULT_ATTENTION_LAYERS]


def evaluate_plain_sample(
    sample: VQASample,
    loaded: LoadedModel,
    generation: GenerationConfig | None = None,
) -> dict:
    """Run the same original-image Base evaluation as scripts/run_qa.py.

    No answer shortening or answer extraction is applied. ``possibly_truncated``
    is conservative: reaching the budget also includes an EOS at its last token.
    """
    from vea.pipeline import evaluate_sample

    generation = generation or GenerationConfig()
    row = evaluate_sample(
        sample, resolve_method("base"), loaded, None, PROMPTS, generation=generation
    )
    return {
        **row,
        "split": sample.split,
        "model_id": loaded.spec.hf_id,
        "image_path": str(sample.image_path.resolve()),
        "qa_prompt": PROMPTS["qa"].format(question=sample.question),
        "answers": sample.answers,
        "possibly_truncated": row["n_ans_tokens"] >= generation.max_new_tokens,
        "is_correct": row["em"] == 1.0,
        "case_dir": "",
        "error_dir": "",
    }


def plot_attention_layers(
    image: Image.Image,
    attention: np.ndarray,
    layout: PromptLayout,
    boxes: Sequence[Sequence[float]] = (),
):
    """Show the image and layers 19, 22, and 23 in one row using viz.py."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from vea.highlight import normalize, patch_scores_to_pixel_map
    from vea.viz import draw_boxes, show_attention_overlay, show_image

    layers = display_layers(attention, layout)
    stats = layer_attention_stats(attention, layout)
    height, width = layout.image_hw
    if image.size != (width, height):
        raise ValueError("image size must match the attention layout")
    figure = Figure(figsize=(3 * (len(layers) + 1), 3.4), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(layers) + 1)
    show_image(image, boxes=boxes, title="Image", ax=axes[0])
    start, end = layout.image_span
    for ax, layer in zip(axes[1:], layers, strict=True):
        pixel_map = patch_scores_to_pixel_map(
            attention[layer, start:end], layout.patch_coords, layout.image_hw
        )
        show_attention_overlay(
            image, normalize(pixel_map), ax=ax, title=f"Layer {layer + 1}"
        )
        draw_boxes(ax, boxes)
        ax.set_xlabel(
            f"Image AP (across layers): "
            f"{stats[layer]['image_attention_share_across_layers']:.2%}\n"
            f"Image mass: {stats[layer]['image_attention_mass']:.2%}",
            fontsize=9,
        )
    return figure


def save_error_case(
    sample: VQASample,
    row: dict,
    input_image: Image.Image,
    attention: np.ndarray,
    layout: PromptLayout,
    *,
    projected_boxes: list[list[int]],
    out_of_bounds: list[bool],
    output_dir: Path,
    generation: GenerationConfig | None = None,
    logit_lens: dict | None = None,
) -> Path:
    """Save a diagnostic bundle for either a correct or an incorrect answer."""
    generation = generation or GenerationConfig()
    layers = display_layers(attention, layout)
    if logit_lens is not None and logit_lens["n_layers"] != attention.shape[0]:
        raise ValueError("logit lens and attention must describe the same decoder layers")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    image_name = "image" + (sample.image_path.suffix or ".img")
    shutil.copyfile(sample.image_path, output_dir / image_name)
    input_image.save(output_dir / "model_input.png")
    with Image.open(sample.image_path) as original:
        original_size = list(original.size)
    # Preserve raw weights so future plotting changes do not need another VLM run.
    np.savez_compressed(
        output_dir / "attention.npz", attention=attention,
        image_span=layout.image_span, image_hw=layout.image_hw,
        grid_size=layout.grid_size, patch_coords=layout.patch_coords,
    )

    record = {
        **row,
        "sample_id": sample.sample_id,
        "dataset": sample.dataset,
        "split": sample.split,
        "question": sample.question,
        "answers": sample.answers,
        "image_path": str(sample.image_path.resolve()),
        "bboxs": sample.boxes,
        "bbox_format": "xyxy",
        "bbox_coordinate_space": "original_image_pixels",
        "original_image_size": original_size,
        "model_input_image_size": list(input_image.size),
        "bboxs_model_input": projected_boxes,
        "bboxs_out_of_bounds": out_of_bounds,
        "generation": asdict(generation),
        "attention": {
            "source": "last_prompt_token",
            "query_token_index": layout.n_input_tokens - 1,
            "n_layers": int(attention.shape[0]),
            "displayed_layers": [layer + 1 for layer in layers],
            "layer_selection": "fixed_layers",
            "layer_numbering": "1-based",
            "head_reduction": "mean",
            "visualization_module": "vea.viz",
            "normalization": "per_layer_min_max",
            "color_scale": "per_layer_relative",
            "colormap": "coolwarm",
            "color_value_unit": "min_max_normalized_attention",
            "image_ap_definition": "image_attention_mass / sum of image_attention_mass "
                                   "over all layers; zero shares if the sum is zero",
            "layer_statistics": layer_attention_stats(attention, layout),
            "denoised": False,
            "smoothed": False,
            "image_token_span": list(layout.image_span),
            "grid_size_cols_rows": list(layout.grid_size),
            "note": "Recomputed on the identical prompt after generation; "
                    "describes the first answer token, not the full answer sequence.",
        },
        "files": {
            "original_image": image_name,
            "model_input_image": "model_input.png",
            "attention_figure": "layer-attention-maps.png",
            "raw_attention": "attention.npz",
        },
    }
    if logit_lens is not None:
        from vea.logit_lens import plot_logit_lens

        lens = {**logit_lens, "marked_layers": [layer + 1 for layer in layers]}
        (output_dir / "logit-lens.json").write_text(
            json.dumps(lens, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        figure = plot_logit_lens(lens, marked_layers=lens["marked_layers"])
        try:
            figure.savefig(output_dir / "logit-lens.png", dpi=150, bbox_inches="tight")
        finally:
            figure.clear()
        record["logit_lens"] = {key: value for key, value in lens.items() if key != "layers"}
        record["files"].update({
            "logit_lens_data": "logit-lens.json", "logit_lens_figure": "logit-lens.png",
        })
    (output_dir / "sample.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    visible_boxes = [
        box for box, outside in zip(projected_boxes, out_of_bounds, strict=True) if not outside
    ]
    figure = plot_attention_layers(input_image, attention, layout, boxes=visible_boxes)
    try:
        figure.savefig(output_dir / "layer-attention-maps.png", dpi=150, bbox_inches="tight")
    finally:
        figure.clear()
    return output_dir


def summarize_results(rows: Sequence[dict]) -> dict:
    """Mean upstream EM and per-sample F1, using the same scoring as run_qa."""
    n_samples = len(rows)
    n_correct = sum(row["em"] == 1.0 for row in rows)
    accuracy = n_correct / n_samples if n_samples else 0.0
    f1 = sum(row["f1"] for row in rows) / n_samples if n_samples else 0.0
    return {
        "n_samples": n_samples,
        "n_correct": n_correct,
        "n_incorrect": n_samples - n_correct,
        "accuracy": accuracy,
        "accuracy_percent": accuracy * 100,
        "em": accuracy,
        "f1": f1,
        "f1_percent": f1 * 100,
        "n_possibly_truncated": sum(bool(row.get("possibly_truncated")) for row in rows),
        "correctness_criterion": "qa_metrics.em_match == 1, as in run_qa Base: "
                                 "normalized substring inclusion, not strict exact match.",
    }


def analyze_dataset(
    loaded: LoadedModel,
    samples: Iterable[VQASample],
    output_dir: Path,
    generation: GenerationConfig | None = None,
    *,
    include_logit_lens: bool = True,
) -> dict:
    """Evaluate a dataset and collect a diagnostic bundle for every sample.

    Rows are flushed before collecting attention so an interrupted diagnostic
    pass leaves the generated answers on disk. Reusing a nonempty directory is
    refused to prevent mixing sample bundles from different runs.
    """
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {output_dir}; use a new --output-dir"
        )

    from vea.adapters import get_adapter
    from vea.attention import extract_prompt_attention
    from vea.layout import build_layout
    from vea.models import build_inputs

    generation = generation or GenerationConfig()
    adapter = get_adapter(loaded.processor)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "errors").mkdir(exist_ok=True)
    (output_dir / "correct").mkdir(exist_ok=True)
    rows = []
    with (output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=_RESULT_FIELDS)
        writer.writeheader()
        for sample in samples:
            row = evaluate_plain_sample(sample, loaded, generation)
            category = "correct" if row["is_correct"] else "errors"
            row["case_dir"] = f"{category}/{sample.sample_id:06d}"
            row["error_dir"] = "" if row["is_correct"] else row["case_dir"]
            writer.writerow({**row, "answers": json.dumps(row["answers"], ensure_ascii=False)})
            file.flush()
            rows.append(row)
            # Rebuild the same request; the generated answer and annotations are
            # never appended to the attention probe's model inputs.
            image = sample.load_image()
            inputs = build_inputs(loaded.processor, image, sample.question, PROMPTS["qa"])
            layout = build_layout(inputs, image, loaded.processor, sample.question, adapter)
            inputs = inputs.to(loaded.device)
            lens = None
            if include_logit_lens:
                from vea.logit_lens import extract_prompt_diagnostics

                attention, lens = extract_prompt_diagnostics(
                    loaded.model, loaded.processor.tokenizer, inputs, sample.answers,
                )
            else:
                attention = extract_prompt_attention(loaded.model, inputs)
            projected, outside = adapter.project_boxes(image, loaded.processor, sample.boxes)
            save_error_case(
                sample, row, adapter.render_input_image(image, loaded.processor),
                attention, layout, projected_boxes=projected, out_of_bounds=outside,
                output_dir=output_dir / row["case_dir"], generation=generation,
                logit_lens=lens,
            )

    summary = summarize_results(rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary
