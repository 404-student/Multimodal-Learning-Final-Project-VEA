"""Layer-local causal readouts must never contaminate downstream layers."""

from __future__ import annotations

import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def example_record(deltas, sample_id=0):
    return {
        "status": "ok", "sample_id": sample_id,
        "layer_effects": [
            {"layer": i + 1, "delta_logit": value, "delta_logprob": value / 2}
            for i, value in enumerate(deltas)
        ],
    }


def test_selection_uses_largest_signed_scores_and_rounds_up_ten_percent():
    from vea.knockout_profiling import select_layers

    scores = np.zeros(28)
    scores[[2, 14, 17, 27]] = [-100, 5, 4, 3]
    assert select_layers(scores, fraction=0.1) == [14, 17, 27]
    assert select_layers([1, 1, 1], fraction=0.1) == [0]
    with pytest.raises(ValueError, match="finite"):
        select_layers([1, float("nan")])


def test_profile_averages_paired_differences_and_excludes_unusable_samples():
    from vea.knockout_profiling import make_profile

    profile = make_profile(
        [example_record([0, 2, -10]), example_record([2, 4, -20], 1),
         {"status": "skipped", "sample_id": 2, "reason": "no_evidence"}],
        model="stub", dataset="example", top_fraction=0.1,
    )
    assert profile.n_samples == 2
    assert profile.n_requested == 3
    assert profile.layer_scores == [1, 3, -15]
    assert profile.layers == [1]
    other = make_profile(
        [example_record([0, 2, -10])], model="stub", dataset="example", score_metric="logprob",
    )
    assert other.layer_scores == [0, 1, -5]
    with pytest.raises(ValueError, match="usable"):
        make_profile([], model="stub", dataset="example")


def test_new_profile_preserves_score_meaning_and_exports_diagnostics(tmp_path):
    from vea.knockout_profiling import load_knockout_profile, make_profile, save_knockout_profile

    profile = make_profile(
        [example_record([0.1, 0.5, -0.2])], model="stub", dataset="example",
    )
    path = save_knockout_profile(profile, tmp_path / "stub.json")
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["method"] == "logit_lens_knockout"
    assert "layer_auroc" not in stored
    assert stored["layer_scores"] == [0.1, 0.5, -0.2]
    restored = load_knockout_profile(path)
    assert restored.layers == [1]
    assert restored.score_metric == "logit"
    assert (tmp_path / "stub__samples.jsonl").is_file()
    assert (tmp_path / "stub__layers.csv").is_file()
    assert (tmp_path / "stub__scores.png").stat().st_size > 1000
    with pytest.raises(FileExistsError):
        save_knockout_profile(profile, path)


def test_existing_cache_is_rejected_before_any_model_forward_or_cache_mutation():
    from vea.knockout_profiling import probe_layer_effects

    with pytest.raises(ValueError, match="cache-free"):
        probe_layer_effects(
            SimpleNamespace(training=False),
            {"input_ids": np.array([[0, 1]]), "past_key_values": object()},
            [0], target_token_id=1,
        )


def tiny_qwen(patch_size=2):
    import torch

    if not hasattr(torch, "Tensor"):
        pytest.skip("PyTorch is not installed")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(7)
    config = transformers.Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=16, hidden_size=32, intermediate_size=64,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            rope_parameters={"rope_type": "default", "mrope_section": [1, 1, 2]},
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
            patch_size=patch_size, temporal_patch_size=1, spatial_merge_size=2,
            out_hidden_size=32, fullatt_block_indexes=[0],
        ),
        image_token_id=12, video_token_id=13, vision_start_token_id=14, vision_end_token_id=15,
    )
    model = transformers.Qwen2_5_VLForConditionalGeneration._from_config(
        config, attn_implementation="eager",
    ).eval()
    return model, {"input_ids": torch.tensor([[0, 4, 5, 6]])}


def test_later_layers_receive_exactly_the_clean_inputs_and_local_scores_match_manual_masks():
    import torch

    model, inputs = tiny_qwen()
    from vea.knockout_profiling import probe_layer_effects

    stack = model.model.language_model
    clean_inputs, observed_inputs, clean_states = [], [], []

    def capture_input(destination):
        def hook(module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            destination.append(hidden.detach().clone())
        return hook

    handles = [block.register_forward_pre_hook(capture_input(clean_inputs), with_kwargs=True)
               for block in stack.layers]
    for block in stack.layers:
        handles.append(block.register_forward_hook(
            lambda module, args, output: clean_states.append(output.detach().clone())
        ))
    with torch.no_grad():
        baseline = model(**inputs, use_cache=False)
    for handle in handles:
        handle.remove()

    handles = [block.register_forward_pre_hook(capture_input(observed_inputs), with_kwargs=True)
               for block in stack.layers]
    report = probe_layer_effects(model, inputs, [1], target_token_id=2)
    for handle in handles:
        handle.remove()
    assert len(observed_inputs) == len(stack.layers)
    for observed, clean in zip(observed_inputs, clean_inputs, strict=True):
        torch.testing.assert_close(observed, clean, rtol=0, atol=0)
    assert report["forward_check"]["passed"]
    assert report["knockout_propagated"] is False

    # Independently mask each layer's attention inputs in an otherwise ordinary
    # full-model forward and read that layer's output, before later layers run.
    for index, block in enumerate(stack.layers):
        local = []

        def mask_keys(module, args, kwargs):
            mask = kwargs["attention_mask"].clone()
            mask[..., -1, 1] = float("-inf")
            return args, {**kwargs, "attention_mask": mask}

        h1 = block.self_attn.register_forward_pre_hook(mask_keys, with_kwargs=True)
        h2 = block.register_forward_hook(
            lambda module, args, output: local.append(output.detach().clone())
        )
        with torch.no_grad():
            model(**inputs, use_cache=False)
            keep = model.lm_head(stack.norm(clean_states[index][:, -1:]))[0, -1, 2].item()
            removed = model.lm_head(stack.norm(local[0][:, -1:]))[0, -1, 2].item()
        h1.remove()
        h2.remove()
        row = report["layer_effects"][index]
        assert row["keep_logit"] == pytest.approx(keep, abs=1e-6)
        assert row["knockout_logit"] == pytest.approx(removed, abs=1e-6)
        assert row["delta_logit"] == pytest.approx(keep - removed, abs=1e-6)
        assert row["masked_weight_after_max"] == 0
    with torch.no_grad():
        restored = model(**inputs, use_cache=False)
    torch.testing.assert_close(restored.logits, baseline.logits, rtol=0, atol=0)
    assert all(block.self_attn.config._attn_implementation == "eager" for block in stack.layers)


def test_empty_mask_is_identity_and_cleanup_runs_after_a_readout_exception():
    import torch

    model, inputs = tiny_qwen()
    from vea.knockout_profiling import probe_layer_effects

    report = probe_layer_effects(model, inputs, [], target_token_id=2)
    assert all(row["delta_logit"] == 0 for row in report["layer_effects"])
    with torch.no_grad():
        before = model(**inputs, use_cache=False).logits
    with pytest.raises(ValueError, match="target"):
        probe_layer_effects(model, inputs, [1], target_token_id=1000)

    def fail_replay(module, args):
        if hasattr(module, "_vea_profile_knockout"):
            raise RuntimeError("intentional replay exception")

    handle = model.model.language_model.layers[0].self_attn.register_forward_pre_hook(fail_replay)
    with pytest.raises(RuntimeError, match="intentional replay exception"):
        probe_layer_effects(model, inputs, [1], target_token_id=2)
    handle.remove()
    with torch.no_grad():
        after = model(**inputs, use_cache=False).logits
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    for block in model.model.language_model.layers:
        assert not block._forward_hooks
        assert not hasattr(block.self_attn, "_vea_profile_knockout")


def test_profile_cli_runs_a_real_tiny_multimodal_model_and_writes_new_format(tmp_path, monkeypatch):
    import torch

    model, _ = tiny_qwen(patch_size=14)
    from PIL import Image

    import scripts.profile_knockout_layers as entry
    import vea.models as models
    from vea.knockout_profiling import load_knockout_profile

    class Tokenizer:
        image_token_id = 12

        def __call__(self, text, **kwargs):
            return {"input_ids": [4] if text == "red" else [4, 5]}

        def decode(self, ids, **kwargs):
            return "red" if list(ids) == [4] else "token"

    class Inputs(dict):
        def to(self, device):
            return Inputs({key: value.to(device) for key, value in self.items()})

    class Qwen2_5_VLProcessor:
        image_token = "<|image_pad|>"

        def __init__(self):
            self.calls = 0
            self.tokenizer = Tokenizer()
            self.image_processor = SimpleNamespace(
                patch_size=14, merge_size=2, min_pixels=112 * 112, max_pixels=112 * 112,
            )

        def apply_chat_template(self, messages, **kwargs):
            self.calls += 1
            return Inputs(
                input_ids=torch.tensor([[0, 14] + [12] * 16 + [15, 4, 5, 6]]),
                mm_token_type_ids=torch.tensor([[0, 0] + [1] * 16 + [0, 0, 0, 0]]),
                pixel_values=torch.ones((64, 3 * 14 * 14)),
                image_grid_thw=torch.tensor([[1, 8, 8]]),
            )

    processor = Qwen2_5_VLProcessor()
    spec = SimpleNamespace(name="qwen2.5-vl-7b", hf_id="offline/tiny-qwen")
    loaded = models.LoadedModel(spec, model, processor)
    monkeypatch.setattr(models, "load_model", lambda *args, **kwargs: loaded)
    data = tmp_path / "data" / "example"
    (data / "images").mkdir(parents=True)
    Image.new("RGB", (112, 112), "white").save(data / "images" / "sample.png")
    (data / "metadata.json").write_text(json.dumps([
        {"question": "what word?", "answers": ["red"], "image": "sample.png",
         "bboxs": [[0, 0, 56, 56]]},
        {"question": "what word?", "answers": ["red"], "image": "sample.png", "bboxs": []},
    ]), encoding="utf-8")
    output = tmp_path / "profile"
    assert entry.main([
        "--model", spec.name, "--datasets", "example", "--data-root", str(data.parent),
        "--output-dir", str(output), "--device", "cpu", "--dtype", "float32",
        "--max-pixels", str(112 * 112),
    ]) == 0
    profile = load_knockout_profile(output / f"{spec.name}.json")
    assert profile.n_samples == 1 and profile.n_requested == 2
    assert profile.n_layers == 3 and len(profile.layers) == 1
    assert processor.calls == 1
    records = [json.loads(line) for line in
               (output / f"{spec.name}__samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert records[0]["knockout_propagated"] is False
    assert records[1]["status"] == "skipped"
    assert len(records[0]["evidence_token_indices"]) == 4


def test_explicit_vea_comparisons_keep_original_qa_defaults(tmp_path, monkeypatch):
    import torch

    if not hasattr(torch, "Tensor"):
        pytest.skip("PyTorch is not installed")
    pytest.importorskip("pandas")
    import scripts.run_knockout_qa as entry
    import vea.models as models
    from vea.config import PROMPTS
    from vea.knockout_profiling import make_profile, save_knockout_profile

    model_name = "qwen2.5-vl-7b"
    profile = make_profile(
        [example_record([0.1, 0.5, -0.2])], model=model_name, dataset="example",
    )
    profile_path = save_knockout_profile(profile, tmp_path / "profile.json")
    loaded = SimpleNamespace(spec=SimpleNamespace(name=model_name), n_layers=3)
    monkeypatch.setattr(models, "load_model", lambda *args, **kwargs: loaded)
    selected, probes, evaluations = [], [], []

    class Attributor:
        def __init__(self, model, layers, config):
            selected.extend(layers)

        def attend(self, sample, template):
            probes.append((sample.sample_id, template))
            return "shared-attribution"

    def evaluate(sample, method, model, attributor, prompts, *, generation, attribution):
        evaluations.append((method.name, generation.max_new_tokens, attribution, prompts))
        return {"method": method.name, "model_answer": "red", "em": 1.0, "f1": 1.0}

    monkeypatch.setitem(sys.modules, "vea.pipeline", SimpleNamespace(
        Attributor=Attributor, evaluate_sample=evaluate,
    ))
    data = tmp_path / "data" / "example"
    (data / "images").mkdir(parents=True)
    (data / "metadata.json").write_text(json.dumps([
        {"question": "what word?", "answers": ["red"], "image": "unused.png", "bboxs": []},
    ]), encoding="utf-8")
    output = tmp_path / "qa"
    assert entry.main([
        "--model", model_name, "--profile", str(profile_path),
        "--methods", "base", "inst", "vea",
        "--datasets", "example", "--data-root", str(data.parent), "--output-dir", str(output),
    ]) == 0
    assert selected == [1]
    assert probes == [(0, PROMPTS["qa"])]
    assert [row[:3] for row in evaluations] == [
        ("base", 50, "shared-attribution"), ("inst", 50, "shared-attribution"),
        ("vea", 50, "shared-attribution"),
    ]
    assert all(row[3] is PROMPTS for row in evaluations)
    with (output / f"{model_name}__example.csv").open(encoding="utf-8", newline="") as file:
        assert [row["method"] for row in csv.DictReader(file)] == ["base", "inst", "vea"]
