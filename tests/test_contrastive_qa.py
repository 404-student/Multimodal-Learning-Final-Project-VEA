"""Check contrastive probabilities and actual multimodal decoder interventions."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_bias_keeps_only_strictly_below_mean_on_selected_layers():
    from vea.contrastive_qa import build_visual_bias

    attention = np.array([
        [0.3, 0.1, 0.2, 0.3, 0.1],
        [0.0, 0.9, 0.0, 0.0, 0.1],
        [0.3, 0.1, 0.2, 0.3, 0.1],
    ])
    layout = SimpleNamespace(image_span=(1, 4))
    bias = build_visual_bias(attention, layout, [0, 2])
    np.testing.assert_allclose(bias.scores, [0.1, 0.2, 0.3])
    assert bias.threshold == pytest.approx(0.2)
    assert bias.keep_mask.tolist() == [True, False, False]
    assert bias.image_span == (1, 4)
    # Text attention and unselected layers must not change the threshold.
    attention[1] = 100
    attention[[0, 2], 0] = 100
    assert build_visual_bias(attention, layout, [0, 2]).keep_mask.tolist() == [
        True, False, False,
    ]


def test_contrastive_probability_and_truncation_use_the_original_distribution():
    from vea.contrastive_qa import contrastive_logits

    # With alpha=3, the relative weights of the first two candidates are
    # (0.5^4 / 0.25^3) : (0.4^4 / 0.5^3) = 4 : 0.2048.
    # The third is exactly at beta*max(p), so it must remain eligible.
    clean = torch.tensor([0.5, 0.4, 0.05, 0.049, 0.001]).log()
    biased = torch.tensor([0.25, 0.5, 0.1, 0.149999, 0.000001]).log()
    scores = contrastive_logits(clean, biased, alpha=3, beta=0.1)
    probabilities = scores.softmax(-1)
    assert torch.isfinite(scores[:3]).all()
    assert torch.isneginf(scores[3:]).all()
    assert probabilities[0].item() == pytest.approx(4 / 4.21105, rel=1e-5)
    assert probabilities[1].item() == pytest.approx(0.2048 / 4.21105, rel=1e-5)
    assert probabilities[2].item() == pytest.approx(0.00625 / 4.21105, rel=1e-5)
    assert probabilities[3:].tolist() == [0.0, 0.0]
    # Normalization constants cancel, including large different branch offsets.
    offset_clean = torch.tensor([5.0, 4.0, 2.0, 1.0])
    offset_biased = torch.tensor([3.0, 5.0, 1.0, 2.0])
    original = contrastive_logits(offset_clean, offset_biased).softmax(-1)
    shifted = contrastive_logits(offset_clean + 100, offset_biased - 100).softmax(-1)
    torch.testing.assert_close(shifted, original, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("alpha,beta", [(-1, 0.1), (math.nan, 0.1), (3, 0), (3, 1.1)])
def test_invalid_contrastive_settings_are_rejected(alpha, beta):
    from vea.contrastive_qa import ContrastiveConfig

    with pytest.raises(ValueError):
        ContrastiveConfig(alpha=alpha, beta=beta)


def tiny_multimodal_qwen():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(19)
    config = transformers.Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=32, hidden_size=32, intermediate_size=64,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
            rope_parameters={"rope_type": "default", "mrope_section": [1, 1, 2]},
            bos_token_id=0, eos_token_id=None, pad_token_id=0,
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
            patch_size=2, temporal_patch_size=1, spatial_merge_size=2,
            out_hidden_size=32, fullatt_block_indexes=[0],
        ),
        image_token_id=28, video_token_id=29, vision_start_token_id=30, vision_end_token_id=31,
    )
    model = transformers.Qwen2_5_VLForConditionalGeneration._from_config(
        config, attn_implementation="eager",
    ).eval()
    model.generation_config.eos_token_id = None
    # A random untrained model otherwise often emits image placeholders as text.
    with torch.no_grad():
        model.lm_head.weight[28:] = 0
    inputs = {
        "input_ids": torch.tensor([[0, 30, 28, 28, 28, 28, 31, 4, 5, 6]]),
        "attention_mask": torch.ones((1, 10), dtype=torch.long),
        "mm_token_type_ids": torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0, 0, 0]]),
        "pixel_values": torch.arange(192, dtype=torch.float32).reshape(16, 12) / 200,
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
    }

    class Processor:
        tokenizer = SimpleNamespace(eos_token_id=None)

        def batch_decode(self, ids, **kwargs):
            return [" ".join(str(token) for token in row.tolist()) for row in ids]

    return model, inputs, Processor()


def test_cached_branches_match_full_forwards_and_zero_only_high_attention_embeddings():
    from vea.config import GenerationConfig
    from vea.contrastive_qa import ContrastiveConfig, VisualBias, generate_contrastive_answer

    model, inputs, processor = tiny_multimodal_qwen()
    bias = VisualBias((2, 6), np.array([0.1, 0.3, 0.2, 0.4]),
                      np.array([True, False, True, False]), 0.25)
    decoder = model.model.language_model
    embeddings, logits, caches = [], [], []

    def capture_inputs(module, args, kwargs):
        embeddings.append((args[0] if args else kwargs["hidden_states"]).detach().clone())

    def capture_outputs(module, args, output):
        logits.append(output.logits[:, -1].detach().clone())
        caches.append(getattr(output, "cache", None) or getattr(output, "past_key_values", None))

    h1 = decoder.layers[0].register_forward_pre_hook(capture_inputs, with_kwargs=True)
    h2 = model.register_forward_hook(capture_outputs)
    try:
        answer, count = generate_contrastive_answer(
            model, processor, inputs, bias,
            config=ContrastiveConfig(alpha=3, beta=0.1),
            generation=GenerationConfig(max_new_tokens=3, do_sample=False),
        )
    finally:
        h1.remove()
        h2.remove()
    generated = [int(token) for token in answer.split()]
    assert count == 3
    assert len(embeddings) == 6
    assert [tensor.shape[1] for tensor in embeddings] == [10, 10, 1, 1, 1, 1]
    assert all(caches[2 * step] is not caches[2 * step + 1] for step in range(3))
    assert caches[0] is caches[2] is caches[4]
    assert caches[1] is caches[3] is caches[5]
    torch.testing.assert_close(embeddings[1][:, [0, 1, 2, 4, 6, 7, 8, 9]],
                               embeddings[0][:, [0, 1, 2, 4, 6, 7, 8, 9]], rtol=0, atol=0)
    assert torch.count_nonzero(embeddings[1][:, [3, 5]]) == 0
    assert torch.count_nonzero(embeddings[0][:, [3, 5]]) > 0
    assert not decoder._forward_pre_hooks

    # Reference calculation replays the whole prefix without any KV cache.
    # It independently masks decoder inputs and applies the probability formula.
    for step in range(3):
        reference = dict(inputs)
        reference["input_ids"] = torch.cat((
            inputs["input_ids"], torch.tensor([generated[:step]], dtype=torch.long),
        ), dim=-1)
        reference["attention_mask"] = torch.ones_like(reference["input_ids"])
        reference["mm_token_type_ids"] = torch.cat((
            inputs["mm_token_type_ids"], torch.zeros((1, step), dtype=torch.long),
        ), dim=-1)
        with torch.no_grad():
            clean = model(**reference, use_cache=False).logits[:, -1]

        def manual_mask(module, args, kwargs):
            value = kwargs["inputs_embeds"].clone()
            value[:, [3, 5]] = 0
            return args, {**kwargs, "inputs_embeds": value}

        handle = decoder.register_forward_pre_hook(manual_mask, with_kwargs=True)
        try:
            with torch.no_grad():
                biased = model(**reference, use_cache=False).logits[:, -1]
        finally:
            handle.remove()
        torch.testing.assert_close(logits[2 * step], clean, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(logits[2 * step + 1], biased, rtol=1e-4, atol=1e-6)
        log_p, log_p_biased = clean.log_softmax(-1), biased.log_softmax(-1)
        scores = 4 * log_p - 3 * log_p_biased
        scores[log_p < log_p.max(-1, keepdim=True).values + math.log(0.1)] = -torch.inf
        assert generated[step] == scores.argmax(-1).item()


def test_sampling_is_seeded_and_eos_terminates_both_branches():
    from vea.config import GenerationConfig
    from vea.contrastive_qa import VisualBias, generate_contrastive_answer

    model, inputs, processor = tiny_multimodal_qwen()
    bias = VisualBias((2, 6), np.ones(4), np.array([True, False, True, False]), 1)
    config = GenerationConfig(max_new_tokens=4, do_sample=True, seed=37)
    first = generate_contrastive_answer(model, processor, inputs, bias, generation=config)
    torch.manual_seed(999)
    second = generate_contrastive_answer(model, processor, inputs, bias, generation=config)
    assert first == second
    assert first[1] == 4
    different_seed = GenerationConfig(max_new_tokens=4, do_sample=True, seed=38)
    assert first != generate_contrastive_answer(
        model, processor, inputs, bias, generation=different_seed,
    )
    model.generation_config.eos_token_id = list(range(32))
    assert generate_contrastive_answer(model, processor, inputs, bias, generation=config)[1] == 1


def test_mask_hook_is_removed_when_biased_prefill_fails():
    from vea.contrastive_qa import VisualBias, generate_contrastive_answer

    model, inputs, processor = tiny_multimodal_qwen()
    bias = VisualBias((2, 6), np.ones(4), np.ones(3, dtype=bool), 1)
    decoder = model.model.language_model
    with pytest.raises(ValueError, match="mask length"):
        generate_contrastive_answer(model, processor, inputs, bias)
    assert not decoder._forward_pre_hooks


def test_cli_runs_real_contrastive_decoding_and_records_settings(tmp_path, monkeypatch):
    import csv
    import json
    import sys

    from PIL import Image

    import scripts.run_knockout_qa as entry
    import vea.models as models
    from vea.knockout_profiling import make_profile, save_knockout_profile

    model, inputs, base_processor = tiny_multimodal_qwen()

    class Inputs(dict):
        def to(self, device):
            return Inputs({key: value.to(device) for key, value in self.items()})

    class Tokenizer:
        image_token_id = 28
        eos_token_id = None

        def __call__(self, text, **kwargs):
            return {"input_ids": [4, 5]}

        def decode(self, ids, **kwargs):
            return "what word?"

    class Qwen2_5_VLProcessor:
        tokenizer = Tokenizer()
        image_token = "<|image_pad|>"
        image_processor = SimpleNamespace(
            patch_size=2, merge_size=2, min_pixels=64, max_pixels=64, do_convert_rgb=True,
        )
        batch_decode = base_processor.batch_decode

        def apply_chat_template(self, messages, **kwargs):
            return Inputs({key: value.clone() for key, value in inputs.items()})

    spec = SimpleNamespace(name="qwen2.5-vl-7b", hf_id="offline/tiny-qwen")
    loaded = models.LoadedModel(spec, model, Qwen2_5_VLProcessor())
    monkeypatch.setattr(models, "load_model", lambda *args, **kwargs: loaded)
    # Keep model, attribution, sampling, and output writing real. This external
    # metric boundary avoids NLTK corpus downloads in an offline unit test and
    # also checks the reference/prediction argument contract.
    def score_answer(references, prediction):
        assert isinstance(references, list) and references == ["red"]
        assert isinstance(prediction, str) and prediction
        return {"em": 0.0, "f1m": 0.0, "f1": 0.0, "pr": 0.0, "re": 0.0}

    monkeypatch.setitem(sys.modules, "vea.metrics", SimpleNamespace(
        score_answer=score_answer, score_attribution=lambda *args, **kwargs: {},
    ))
    data = tmp_path / "data" / "example"
    (data / "images").mkdir(parents=True)
    Image.new("RGB", (8, 8), "white").save(data / "images" / "image.png")
    (data / "metadata.json").write_text(json.dumps([
        {"question": "what word?", "answers": ["red"], "image": "image.png", "bboxs": []},
    ]), encoding="utf-8")
    profile = make_profile([{
        "status": "ok", "layer_effects": [
            {"delta_logit": value, "delta_logprob": value} for value in (0.1, 0.5, -0.2)
        ],
    }], model=spec.name, dataset="example")
    path = save_knockout_profile(profile, tmp_path / "profile.json")
    output = tmp_path / "qa"
    assert entry.main([
        "--model", spec.name, "--profile", str(path), "--datasets", "example",
        "--data-root", str(data.parent), "--output-dir", str(output),
        "--device", "cpu", "--dtype", "float32", "--max-pixels", "64",
        "--max-new-tokens", "3",
    ]) == 0
    with (output / f"{spec.name}__example.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    row = rows[0]
    assert row["method"] == "contrastive"
    assert row["n_ans_tokens"] == "3"
    assert row["contrastive_alpha"] == "3.0" and row["contrastive_beta"] == "0.1"
    assert row["attention_threshold_rule"] == "image_mean"
    assert row["attention_layers"] == "[1]"
    assert row["sampling"] == "True" and row["seed"] == "42"
    assert int(row["n_kept_visual_tokens"]) + int(row["n_zeroed_visual_tokens"]) == 4
    summary = json.loads((output / f"{spec.name}__example__summary.json").read_text("utf-8"))
    assert summary["n_samples"] == 1
    assert summary["methods"]["contrastive"]["n_em_correct"] == 0
    assert summary["methods"]["contrastive"]["em_percent"] == 0
    assert summary["decoding"]["alpha"] == 3
    assert summary["decoding"]["beta"] == 0.1
    assert not model.model.language_model._forward_pre_hooks
