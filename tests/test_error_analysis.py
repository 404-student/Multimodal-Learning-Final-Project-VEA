"""Plain QA diagnostics, including coordinate alignment and durable reports."""

from __future__ import annotations

import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from vea.data import VQASample


def make_layout():
    return SimpleNamespace(
        image_span=(1, 5),
        n_input_tokens=6,
        image_hw=(4, 4),
        grid_size=(2, 2),
        patch_coords=[(0, 0, 2, 2), (2, 0, 4, 2), (0, 2, 2, 4), (2, 2, 4, 4)],
    )


def test_display_layers_selects_layers_19_22_23_instead_of_maximum_or_last():
    from vea.error_analysis import display_layers

    attention = np.zeros((28, 6))
    attention[-1, 1:5] = 1  # The maximum-image-AP layer must not be selected.
    assert display_layers(attention, make_layout()) == [18, 21, 22]


def test_layer_selection_rejects_a_model_without_layer_23():
    from vea.error_analysis import display_layers

    with pytest.raises(ValueError, match="23"):
        display_layers(np.ones((22, 6)), make_layout())


def test_image_ap_is_normalized_over_layers_and_excludes_text_tokens():
    from vea.error_analysis import layer_attention_stats

    attention = np.array([
        [0.7, 0.3, 0, 0, 0, 0],
        [0.4, 0.15, 0.15, 0.15, 0.15, 0],
        [0.9, 0.025, 0.025, 0.025, 0.025, 0],
    ])
    stats = layer_attention_stats(attention, make_layout())
    assert [row["image_attention_mass"] for row in stats] == pytest.approx([0.3, 0.6, 0.1])
    assert [row["image_attention_share_across_layers"] for row in stats] == pytest.approx(
        [0.3, 0.6, 0.1]
    )


def test_layer_selection_rejects_an_empty_stack():
    from vea.error_analysis import display_layers

    with pytest.raises(ValueError, match="layer"):
        display_layers(np.empty((0, 6)), make_layout())


def test_summary_counts_em_hits_and_keeps_partial_f1():
    from vea.error_analysis import summarize_results

    rows = [
        {"em": 1.0, "f1": 1.0, "possibly_truncated": False},
        {"em": 0.0, "f1": 0.5, "possibly_truncated": True},
        {"em": 0.0, "f1": 0.0, "possibly_truncated": False},
    ]
    summary = summarize_results(rows)
    assert summary["n_samples"] == 3
    assert summary["n_correct"] == 1
    assert summary["n_incorrect"] == 2
    assert summary["accuracy"] == pytest.approx(1 / 3)
    assert summary["accuracy_percent"] == pytest.approx(100 / 3)
    assert summary["f1"] == pytest.approx(0.5)
    assert summary["n_possibly_truncated"] == 1


def test_empty_summary_is_defined():
    from vea.error_analysis import summarize_results

    summary = summarize_results([])
    assert summary["n_samples"] == summary["n_correct"] == summary["n_incorrect"] == 0
    assert summary["accuracy"] == summary["f1"] == 0.0


def test_figure_has_one_row_and_maps_each_patch_without_smoothing():
    from vea.error_analysis import plot_attention_layers

    attention = np.zeros((28, 6), dtype=np.float32)
    attention[18, 1:5] = [0.0, 0.01, 0.02, 0.03]
    attention[21, 1:5] = [0.03, 0.02, 0.01, 0.0]
    attention[22, 1:5] = [0.03, 0.0, 0.01, 0.02]
    attention[-1, 1:5] = 1
    original = attention.copy()
    figure = plot_attention_layers(
        Image.new("RGB", (4, 4)), attention, make_layout(), boxes=[[0, 0, 2, 2]]
    )
    try:
        assert [ax.get_title() for ax in figure.axes] == [
            "Image", "Layer 19", "Layer 22", "Layer 23",
        ]
        expected_maps = [
            [[0, 0, 1 / 3, 1 / 3], [0, 0, 1 / 3, 1 / 3],
             [2 / 3, 2 / 3, 1, 1], [2 / 3, 2 / 3, 1, 1]],
            [[1, 1, 2 / 3, 2 / 3], [1, 1, 2 / 3, 2 / 3],
             [1 / 3, 1 / 3, 0, 0], [1 / 3, 1 / 3, 0, 0]],
            [[1, 1, 0, 0], [1, 1, 0, 0],
             [1 / 3, 1 / 3, 2 / 3, 2 / 3], [1 / 3, 1 / 3, 2 / 3, 2 / 3]],
        ]
        for ax, expected in zip(figure.axes[1:], expected_maps, strict=True):
            np.testing.assert_allclose(ax.images[1].get_array(), expected, rtol=1e-6)
        assert figure.axes[1].images[1].get_cmap().name == "coolwarm"
        assert all(len(ax.patches) == 1 for ax in figure.axes)
        np.testing.assert_array_equal(attention, original)
    finally:
        figure.clear()


def test_error_bundle_preserves_the_image_full_answer_and_both_box_spaces(tmp_path):
    from vea.error_analysis import save_error_case

    source = tmp_path / "source.png"
    Image.new("RGB", (8, 8), "white").save(source)
    sample = VQASample(
        sample_id=7, question="What is shown?", answers=["apple", "an apple"],
        image_path=source, boxes=[[2, 2, 6, 6]], dataset="example", split="test",
    )
    row = {"model": "stub", "model_answer": "This is a pear.\nIt is green.", "em": 0, "f1": 0}
    destination = tmp_path / "errors" / "000007"
    save_error_case(
        sample, row, Image.new("RGB", (4, 4), "white"),
        np.ones((28, 6), dtype=np.float32), make_layout(),
        projected_boxes=[[1, 1, 3, 3]], out_of_bounds=[False],
        output_dir=destination,
    )

    assert (destination / "image.png").read_bytes() == source.read_bytes()
    with Image.open(destination / "model_input.png") as image:
        assert image.size == (4, 4)
    with Image.open(destination / "layer-attention-maps.png") as image:
        assert image.width > image.height * 2
    record = json.loads((destination / "sample.json").read_text(encoding="utf-8"))
    assert record["question"] == "What is shown?"
    assert record["model_answer"] == "This is a pear.\nIt is green."
    assert record["answers"] == ["apple", "an apple"]
    assert record["bboxs"] == [[2, 2, 6, 6]]
    assert record["bboxs_model_input"] == [[1, 1, 3, 3]]
    assert record["original_image_size"] == [8, 8]
    assert record["generation"] == {
        "max_new_tokens": 50, "num_beams": 1, "do_sample": False, "seed": 42,
    }
    assert record["attention"]["displayed_layers"] == [19, 22, 23]
    assert record["attention"]["layer_selection"] == "fixed_layers"
    assert "max_image_attention_layer" not in record["attention"]
    assert record["attention"]["query_token_index"] == 5
    assert record["attention"]["visualization_module"] == "vea.viz"
    assert record["attention"]["normalization"] == "per_layer_min_max"
    assert record["attention"]["color_scale"] == "per_layer_relative"
    assert record["attention"]["layer_statistics"][0]["image_attention_mass"] == 4.0
    assert record["attention"]["layer_statistics"][0][
        "image_attention_share_across_layers"
    ] == pytest.approx(1 / 28)
    with np.load(destination / "attention.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["attention"], np.ones((28, 6)))


def test_existing_reports_are_not_overwritten(tmp_path):
    from vea.error_analysis import analyze_dataset

    report = tmp_path / "predictions.csv"
    report.write_text("previous run", encoding="utf-8")
    with pytest.raises(FileExistsError, match="output"):
        analyze_dataset(None, [], tmp_path)
    assert report.read_text(encoding="utf-8") == "previous run"


def test_dataset_exports_a_complete_bundle_for_correct_and_incorrect_answers(tmp_path, monkeypatch):
    from tests.test_logit_lens import example_report

    from vea import error_analysis
    from vea import logit_lens

    source = tmp_path / "source.png"
    Image.new("RGB", (4, 4), "white").save(source)
    samples = [
        VQASample(0, "Which brand?", ["nokia"], source, [], "stub"),
        VQASample(1, "Which fruit?", ["apple"], source, [], "stub"),
    ]
    adapter = SimpleNamespace(
        project_boxes=lambda *args: ([], []),
        render_input_image=lambda image, processor: image,
    )
    inputs = SimpleNamespace(to=lambda device: {})
    # Replace only the inference boundaries; run the real analysis loop, file
    # export, raw-attention serialization, and heatmap rendering on the CPU.
    for module, members in {
        "vea.adapters": {"get_adapter": lambda processor: adapter},
        "vea.models": {"build_inputs": lambda *args: inputs},
        "vea.layout": {"build_layout": lambda *args: make_layout()},
        "vea.attention": {
            "extract_prompt_attention": lambda *args: np.full((28, 6), 1 / 6),
        },
    }.items():
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**members))

    def evaluate(sample, loaded, generation):
        return {
            "sample_id": sample.sample_id, "answers": sample.answers,
            "model_answer": "nokia", "is_correct": sample.sample_id == 0,
            "em": float(sample.sample_id == 0), "f1": float(sample.sample_id == 0),
            "error_dir": "",
        }

    monkeypatch.setattr(error_analysis, "evaluate_plain_sample", evaluate)
    monkeypatch.setattr(
        logit_lens, "extract_prompt_diagnostics",
        lambda *args: (np.full((28, 6), 1 / 6), example_report(n_layers=28)),
    )
    output = tmp_path / "analysis"
    summary = error_analysis.analyze_dataset(
        SimpleNamespace(processor=SimpleNamespace(tokenizer=None), model=None, device="cpu"),
        samples, output,
    )
    assert summary["n_correct"] == summary["n_incorrect"] == 1
    with (output / "predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["case_dir"] for row in rows] == ["correct/000000", "errors/000001"]
    for row in rows:
        case = output / row["case_dir"]
        assert {path.name for path in case.iterdir()} == {
            "image.png", "model_input.png", "sample.json",
            "attention.npz", "layer-attention-maps.png",
            "logit-lens.png", "logit-lens.json",
        }
        record = json.loads((case / "sample.json").read_text(encoding="utf-8"))
        assert record["is_correct"] == (row["is_correct"] == "True")
        assert record["attention"]["displayed_layers"] == [19, 22, 23]
        assert record["logit_lens"]["peak_layer"] == 2
        assert record["logit_lens"]["marked_layers"] == [19, 22, 23]
        curve = json.loads((case / "logit-lens.json").read_text(encoding="utf-8"))
        assert curve["marked_layers"] == [19, 22, 23]
        assert "max_image_attention_layer" not in curve
        assert [layer["target_rank"] for layer in curve["layers"]] == [2, 1] + [2] * 26


def test_base_qa_matches_run_qa_and_exports_every_answer(tmp_path, monkeypatch):
    # Reuse the repository's CPU VLM double when the real inference dependencies
    # are installed. The IO and plotting tests above need no model packages.
    import torch

    if not hasattr(torch, "Tensor"):
        pytest.skip("PyTorch is not installed")
    pytest.importorskip("transformers")
    pytest.importorskip("qa_metrics")
    from tests import test_pipeline_integration as integration

    monkeypatch.setattr(integration, "N_LAYERS", 28)

    from vea.config import PROMPTS, resolve_method
    from vea.error_analysis import analyze_dataset
    from vea.models import LoadedModel
    from vea.pipeline import evaluate_sample

    processor = integration.Qwen2_5_VLProcessor()
    model = integration.StubModel(answer="nokia")
    model._processor = processor
    loaded = LoadedModel(SimpleNamespace(name="stub", hf_id="stub/stub"), model, processor)
    prompts = []
    generation_calls = []
    original_template = processor.apply_chat_template
    original_generate = model.generate

    def capture_prompt(messages, **kwargs):
        prompts.append(messages[0]["content"][1]["text"])
        return original_template(messages, **kwargs)

    def capture_generation(**kwargs):
        generation_calls.append(
            (kwargs["max_new_tokens"], kwargs["num_beams"], kwargs["do_sample"])
        )
        return original_generate(**kwargs)

    monkeypatch.setattr(processor, "apply_chat_template", capture_prompt)
    monkeypatch.setattr(model, "generate", capture_generation)
    source = tmp_path / "source.png"
    Image.new("RGB", (112, 112), "white").save(source)
    samples = [
        VQASample(0, "Which brand?", ["nokia"], source, [], "stub"),
        VQASample(1, "Which fruit?", ["apple"], source, [], "stub"),
    ]
    output = tmp_path / "analysis"
    # This legacy VLM double has attention but no language-model readout head.
    summary = analyze_dataset(loaded, samples, output, include_logit_lens=False)
    baseline_rows = [
        evaluate_sample(sample, resolve_method("base"), loaded, None, PROMPTS)
        for sample in samples
    ]

    assert summary["n_correct"] == summary["n_incorrect"] == 1
    assert summary["accuracy"] == 0.5
    assert sorted(path.name for path in (output / "errors").iterdir()) == ["000001"]
    assert sorted(path.name for path in (output / "correct").iterdir()) == ["000000"]
    assert set(prompts) == {
        PROMPTS["qa"].format(question="Which brand?"),
        PROMPTS["qa"].format(question="Which fruit?"),
    }
    assert set(generation_calls) == {(50, 1, False)}
    with (output / "predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert rows[1]["model_answer"] == "nokia"
    assert rows[0]["case_dir"] == "correct/000000"
    assert rows[0]["error_dir"] == ""
    assert rows[1]["case_dir"] == rows[1]["error_dir"] == "errors/000001"
    for row, baseline in zip(rows, baseline_rows, strict=True):
        for field in ("method", "model_answer", "n_ans_tokens", "em", "f1", "pr", "re"):
            assert row[field] == str(baseline[field])
        assert row["qa_prompt"] == PROMPTS["qa"].format(question=row["question"])
    assert json.loads((output / "summary.json").read_text(encoding="utf-8"))["n_samples"] == 2
