"""Per-question profiling must leave the existing const decoder unchanged."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest


def test_every_question_gets_its_own_profile_and_unchanged_qa_options(monkeypatch):
    import vea.per_sample_knockout_qa as module
    from vea.config import PROMPTS, GenerationConfig, VeaConfig
    from vea.contrastive_qa import ContrastiveConfig
    from vea.knockout_profiling import make_profile

    loaded = SimpleNamespace(spec=SimpleNamespace(name="example-model"))
    config = VeaConfig(layer_top_fraction=0.1)
    contrastive = ContrastiveConfig(alpha=2, beta=0.2, attention_threshold=0.01)
    generation = GenerationConfig(max_new_tokens=7, do_sample=False, seed=17)
    profiled, attended, answered = [], [], []

    def profile(model, samples, config, *, score_metric):
        assert model is loaded and len(samples) == 1
        sample = samples[0]
        profiled.append((sample.sample_id, config, score_metric))
        deltas = [0.2, 0.1, 0.8] if sample.sample_id == 0 else [-0.1, 0.9, 0.3]
        return make_profile([{
            "status": "ok", "target": {"answer": "red", "token_id": 4, "text": "red"},
            "layer_effects": [
                {"delta_logit": value, "delta_logprob": value / 2} for value in deltas
            ],
        }], model=loaded.spec.name, dataset="example", score_metric=score_metric,
            top_fraction=config.layer_top_fraction)

    class Attributor:
        def __init__(self, model, layers, config):
            assert model is loaded
            self.layers = layers

        def attend(self, sample, prompt):
            assert prompt == PROMPTS["qa"]
            attended.append((sample.sample_id, self.layers))
            return (sample.sample_id, "attention")

    def evaluate(sample, model, attributor, *, config, generation, attribution):
        answered.append((sample.sample_id, attributor.layers, config, generation, attribution))
        return {"method": "contrastive", "model_answer": "red", "em": 1.0, "f1": 1.0,
                "attention_layers": str(attributor.layers)}

    monkeypatch.setattr(module, "profile_knockout_layers", profile)
    monkeypatch.setattr(module, "Attributor", Attributor)
    monkeypatch.setattr(module, "evaluate_contrastive_sample", evaluate)
    rows = [module.evaluate_per_sample_contrastive_sample(
        SimpleNamespace(sample_id=index, dataset="example"), loaded,
        vea_config=config, config=contrastive, generation=generation, score_metric="logprob",
    ) for index in range(2)]

    assert profiled == [(0, config, "logprob"), (1, config, "logprob")]
    assert attended == [(0, [2]), (1, [1])]
    assert answered == [
        (0, [2], contrastive, generation, (0, "attention")),
        (1, [1], contrastive, generation, (1, "attention")),
    ]
    assert all(row["method"] == "contrastive" for row in rows)
    assert all(row["selection_mode"] == "per_sample" for row in rows)
    assert all(row["selection_score_metric"] == "logprob" for row in rows)
    assert all(row["selection_uses_ground_truth"] is True for row in rows)
    assert rows[0]["selection_target_token_id"] == 4
    np.testing.assert_allclose(json.loads(rows[0]["selection_layer_scores"]), [0.1, 0.05, 0.4])


@pytest.fixture
def tiny_sample(tmp_path, monkeypatch):
    import torch
    from PIL import Image
    from test_contrastive_qa import tiny_multimodal_qwen
    from vea.data import VQASample
    from vea.models import LoadedModel

    model, inputs, base_processor = tiny_multimodal_qwen()

    class Inputs(dict):
        def to(self, device):
            return Inputs({key: value.to(device) for key, value in self.items()})

    class Tokenizer:
        image_token_id = 28
        eos_token_id = None

        def __call__(self, text, **kwargs):
            return {"input_ids": [4] if text == "red" else [4, 5]}

        def decode(self, ids, **kwargs):
            return "red" if list(ids) == [4] else "what word?"

    class Qwen2_5_VLProcessor:
        tokenizer = Tokenizer()
        image_token = "<|image_pad|>"
        image_processor = SimpleNamespace(
            patch_size=2, merge_size=2, min_pixels=64, max_pixels=64, do_convert_rgb=True,
        )
        batch_decode = base_processor.batch_decode

        def apply_chat_template(self, messages, **kwargs):
            return Inputs({key: value.clone() for key, value in inputs.items()})

    def score(references, prediction):
        assert references == ["red"] and prediction
        return {"em": 0.0, "f1m": 0.0, "f1": 0.0, "pr": 0.0, "re": 0.0}

    monkeypatch.setitem(sys.modules, "vea.metrics", SimpleNamespace(
        score_answer=score, score_attribution=lambda *args, **kwargs: {},
    ))
    image = tmp_path / "image.png"
    Image.new("RGB", (8, 8), "white").save(image)
    loaded = LoadedModel(
        SimpleNamespace(name="qwen2.5-vl-7b", hf_id="offline/tiny-qwen"),
        model, Qwen2_5_VLProcessor(),
    )
    sample = VQASample(0, "what word?", ["red"], image, [[0, 0, 4, 4]], "example")
    torch.set_num_threads(1)
    return loaded, sample


@pytest.mark.parametrize("sampling", [False, True])
def test_real_tiny_model_matches_singleton_profile_then_existing_const(tiny_sample, sampling):
    from vea.config import PROMPTS, GenerationConfig, VeaConfig
    from vea.contrastive_qa import ContrastiveConfig, evaluate_contrastive_sample
    from vea.knockout_profiling import profile_knockout_layers
    from vea.per_sample_knockout_qa import evaluate_per_sample_contrastive_sample
    from vea.pipeline import Attributor

    loaded, sample = tiny_sample
    config, contrastive = VeaConfig(max_pixels=64), ContrastiveConfig()
    generation = GenerationConfig(max_new_tokens=3, do_sample=sampling, seed=42)
    profile = profile_knockout_layers(loaded, [sample], config=config)
    attributor = Attributor(loaded, layers=profile.layers, config=config)
    attribution = attributor.attend(sample, PROMPTS["qa"])
    expected = evaluate_contrastive_sample(
        sample, loaded, attributor, config=contrastive, generation=generation,
        attribution=attribution,
    )
    # HF installs persistent output-capturing hooks when attention is requested.
    # The new profiler must preserve those while removing its own local hooks.
    hooks_before = [dict(block._forward_hooks) for block in loaded.model.model.language_model.layers]
    actual = evaluate_per_sample_contrastive_sample(
        sample, loaded, vea_config=config, config=contrastive, generation=generation,
    )
    assert all(actual[key] == value for key, value in expected.items())
    np.testing.assert_allclose(json.loads(actual["selection_layer_scores"]), profile.layer_scores)
    assert actual["selection_target_token_id"] == 4
    assert not loaded.model.model.language_model._forward_pre_hooks
    assert [dict(block._forward_hooks) for block in loaded.model.model.language_model.layers] == hooks_before
    assert all(not hasattr(block.self_attn, "_vea_profile_knockout")
               for block in loaded.model.model.language_model.layers)


@pytest.mark.parametrize("changes", [{"boxes": []}, {"boxes": [[0, 0, 0, 0]]}, {"answers": [" "]}])
def test_unusable_sample_names_the_question_instead_of_falling_back(tiny_sample, changes):
    from vea.config import VeaConfig
    from vea.per_sample_knockout_qa import evaluate_per_sample_contrastive_sample

    loaded, sample = tiny_sample
    sample = replace(sample, sample_id=7, **changes)
    with pytest.raises(ValueError, match=r"example.*sample_id=7"):
        evaluate_per_sample_contrastive_sample(sample, loaded, vea_config=VeaConfig(max_pixels=64))


def test_cli_runs_each_question_without_profile_and_saves_selection_and_qa(tiny_sample, tmp_path, monkeypatch):
    import scripts.run_per_sample_knockout_qa as entry
    import vea.models as models

    loaded, sample = tiny_sample
    loads = []

    def load(*args, **kwargs):
        loads.append(kwargs)
        return loaded

    monkeypatch.setattr(models, "load_model", load)
    dataset = tmp_path / "data" / "example"
    (dataset / "images").mkdir(parents=True)
    (dataset / "images" / "image.png").write_bytes(sample.image_path.read_bytes())
    (dataset / "metadata.json").write_text(json.dumps([
        {"question": sample.question, "answer": "red", "image": "image.png", "bboxs": boxes}
        for boxes in ([[0, 0, 4, 4]], [[4, 4, 8, 8]])
    ]), encoding="utf-8")
    output = tmp_path / "qa"
    assert entry.main([
        "--model", loaded.spec.name, "--datasets", "example",
        "--data-root", str(dataset.parent), "--output-dir", str(output),
        "--device", "cpu", "--dtype", "float32", "--max-pixels", "64",
        "--max-new-tokens", "3", "--greedy",
    ]) == 0
    assert len(loads) == 1 and loads[0]["eager_attention"] is True
    with (output / f"{loaded.spec.name}__example.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert [row["sample_id"] for row in rows] == ["0", "1"]
    for row in rows:
        assert row["method"] == "contrastive" and row["selection_mode"] == "per_sample"
        assert len(json.loads(row["attention_layers"])) == 1
        assert len(json.loads(row["selection_layer_scores"])) == 3
        assert row["selection_target_token_id"] == "4"
        assert row["sampling"] == "False" and row["n_ans_tokens"] == "3"
    summary = json.loads((output / f"{loaded.spec.name}__example__summary.json").read_text("utf-8"))
    assert "profile" not in summary
    assert summary["n_samples"] == 2
    assert summary["methods"]["contrastive"]["n_em_correct"] == 0
    assert summary["layer_selection"]["mode"] == "per_sample"
    assert summary["layer_selection"]["uses_ground_truth_answers"] is True
    assert summary["layer_selection"]["uses_ground_truth_boxes"] is True
    assert sum(summary["layer_selection"]["layer_selection_counts"].values()) == 2
    assert summary["decoding"]["alpha"] == 3 and summary["decoding"]["beta"] == 0.1
    assert summary["decoding"]["sampling"] is False


@pytest.mark.parametrize("fraction", ["0", "nan", "1.1"])
def test_invalid_fraction_is_rejected_before_loading_weights(monkeypatch, fraction):
    import scripts.run_per_sample_knockout_qa as entry
    import vea.models as models

    def unexpected_load(*args, **kwargs):
        pytest.fail("invalid selection settings must not load model weights")

    monkeypatch.setattr(models, "load_model", unexpected_load)
    with pytest.raises(SystemExit) as error:
        entry.main(["--model", "qwen2.5-vl-7b", "--layer-top-fraction", fraction])
    assert error.value.code == 2
