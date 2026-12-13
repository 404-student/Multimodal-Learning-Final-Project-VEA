"""Published VCD/ICD disturbances under the repository's shared decoder."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from test_per_sample_knockout_qa import tiny_sample


@pytest.mark.parametrize("step", [0, 500, 999])
def test_noise_matches_official_sigmoid_diffusion_without_modifying_pixels(step):
    from vea.contrastive_baselines import add_diffusion_noise

    pixels = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4) / 20
    original = pixels.clone()
    noise = torch.randn(pixels.shape, generator=torch.Generator().manual_seed(17))
    betas = torch.sigmoid(torch.linspace(-6, 6, 1000)) * (0.005 - 0.00001) + 0.00001
    alpha_bar = (1 - betas).cumprod(0)[step]
    expected = alpha_bar.sqrt() * pixels + (1 - alpha_bar).sqrt() * noise
    actual = add_diffusion_noise(pixels, step, generator=torch.Generator().manual_seed(17))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(pixels, original, rtol=0, atol=0)
    assert actual.dtype == pixels.dtype and actual.shape == pixels.shape


def test_icd_only_prepends_its_role_to_the_existing_qa_prompt():
    from vea.config import PROMPTS
    from vea.contrastive_baselines import DEFAULT_ICD_PREFIX, icd_prompt_template

    question = "what is pictured?"
    assert DEFAULT_ICD_PREFIX.startswith("You are a confused object detector")
    assert icd_prompt_template().format(question=question) == (
        DEFAULT_ICD_PREFIX + "\n" + PROMPTS["qa"].format(question=question)
    )
    assert icd_prompt_template("Role {literal}").format(question=question).startswith("Role {literal}\n")
    with pytest.raises(ValueError, match="prefix"):
        icd_prompt_template(" ")


def _insert_text(inputs):
    expanded = dict(inputs)
    added = torch.tensor([[7, 8, 9]], device=inputs["input_ids"].device)
    expanded["input_ids"] = torch.cat((inputs["input_ids"][:, :7], added, inputs["input_ids"][:, 7:]), -1)
    expanded["attention_mask"] = torch.ones_like(expanded["input_ids"])
    expanded["mm_token_type_ids"] = torch.cat((
        inputs["mm_token_type_ids"][:, :7], torch.zeros_like(added), inputs["mm_token_type_ids"][:, 7:],
    ), -1)
    return expanded


def _full_forward_reference(model, processor, clean, biased, config, generation):
    from vea.contrastive_qa import contrastive_logits

    generated = clean["input_ids"][:, :0]
    generator = torch.Generator().manual_seed(generation.seed)
    for _ in range(generation.max_new_tokens):
        logits = []
        for branch in (clean, biased):
            inputs = dict(branch)
            inputs["input_ids"] = torch.cat((branch["input_ids"], generated), -1)
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            inputs["mm_token_type_ids"] = torch.cat((
                branch["mm_token_type_ids"], torch.zeros_like(generated),
            ), -1)
            with torch.no_grad():
                logits.append(model(**inputs, use_cache=False).logits[:, -1].float())
        scores = contrastive_logits(logits[0], logits[1], alpha=config.alpha, beta=config.beta)
        token = (torch.multinomial(scores.softmax(-1), 1, generator=generator)
                 if generation.do_sample else scores.argmax(-1, keepdim=True))
        generated = torch.cat((generated, token), -1)
        if token.item() in model.generation_config.eos_token_id:
            break
    return processor.batch_decode(generated, skip_special_tokens=True)[0].strip(), generated.shape[1]


@pytest.mark.parametrize("kind", ["vcd", "icd"])
@pytest.mark.parametrize("sampling", [False, True])
def test_paired_cache_matches_full_forwards_with_distinct_pixels_or_prompt_lengths(kind, sampling):
    from test_contrastive_qa import tiny_multimodal_qwen
    from vea.config import GenerationConfig
    from vea.contrastive_qa import ContrastiveConfig, generate_paired_contrastive_answer

    torch.set_num_threads(1)
    model, clean, processor = tiny_multimodal_qwen()
    # Stop on placeholder tokens in this untrained model instead of feeding
    # image placeholders back as ordinary generated text.
    model.generation_config.eos_token_id = [28, 29, 30, 31]
    biased = dict(clean)
    if kind == "vcd":
        biased["pixel_values"] = clean["pixel_values"] * 0.3 + 0.2
    else:
        biased = _insert_text(clean)
    original_clean = {key: value.clone() for key, value in clean.items()}
    config = ContrastiveConfig()
    generation = GenerationConfig(max_new_tokens=4, do_sample=sampling, seed=42)
    expected = _full_forward_reference(model, processor, clean, biased, config, generation)
    actual = generate_paired_contrastive_answer(
        model, processor, clean, biased, config=config, generation=generation,
    )
    assert actual == expected
    for key in clean:
        torch.testing.assert_close(clean[key], original_clean[key], rtol=0, atol=0)


@pytest.mark.parametrize("cached_branch", ["clean", "biased"])
def test_paired_decoding_rejects_existing_branch_caches(cached_branch):
    from vea.contrastive_qa import generate_paired_contrastive_answer

    clean = {"input_ids": torch.tensor([[1, 2]])}
    biased = {"input_ids": torch.tensor([[1, 2, 3]])}
    (clean if cached_branch == "clean" else biased)["cache"] = object()
    model = SimpleNamespace(training=False, config=SimpleNamespace(is_encoder_decoder=False))
    with pytest.raises(ValueError, match="fresh prompt"):
        generate_paired_contrastive_answer(model, SimpleNamespace(), clean, biased)


def _capture_prompts(loaded, monkeypatch):
    from vea.contrastive_baselines import DEFAULT_ICD_PREFIX

    prompts = []
    original = loaded.processor.apply_chat_template

    def process(messages, **kwargs):
        prompt = messages[0]["content"][1]["text"]
        prompts.append(prompt)
        inputs = original(messages, **kwargs)
        return _insert_text(inputs) if prompt.startswith(DEFAULT_ICD_PREFIX) else inputs

    monkeypatch.setattr(loaded.processor, "apply_chat_template", process)
    loaded.model.generation_config.eos_token_id = [28, 29, 30, 31]
    return prompts


def test_vcd_noise_and_sampling_are_reproducible_without_changing_global_rng(tiny_sample, monkeypatch):
    from vea.config import GenerationConfig
    from vea.contrastive_baselines import evaluate_cd_baseline_sample

    loaded, sample = tiny_sample
    _capture_prompts(loaded, monkeypatch)
    sample = replace(sample, sample_id=5, boxes=[])
    generation = GenerationConfig(max_new_tokens=3, do_sample=True, seed=42)
    before = torch.random.get_rng_state().clone()
    first = evaluate_cd_baseline_sample(sample, loaded, "vcd", generation=generation)
    torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)
    torch.manual_seed(999)
    second = evaluate_cd_baseline_sample(sample, loaded, "vcd", generation=generation)
    assert first == second
    assert first["vcd_noise_seed"] == 47 and first["vcd_noise_step"] == 500


def test_cli_runs_vcd_and_icd_without_profiles_boxes_or_attribution(tiny_sample, tmp_path, monkeypatch):
    import scripts.run_knockout_qa as entry
    import vea.models as models
    import vea.pipeline as pipeline
    from vea.config import PROMPTS
    from vea.contrastive_baselines import DEFAULT_ICD_PREFIX

    loaded, sample = tiny_sample
    prompts = _capture_prompts(loaded, monkeypatch)
    loads = []

    def load(*args, **kwargs):
        loads.append(kwargs)
        return loaded

    def unexpected(*args, **kwargs):
        pytest.fail("VCD and ICD must not read layer profiles or compute attention attribution")

    monkeypatch.setattr(models, "load_model", load)
    monkeypatch.setattr(entry, "load_knockout_profile", unexpected)
    monkeypatch.setattr(pipeline, "Attributor", unexpected)
    data = tmp_path / "data" / "example"
    (data / "images").mkdir(parents=True)
    (data / "images" / "image.png").write_bytes(sample.image_path.read_bytes())
    (data / "metadata.json").write_text(json.dumps([
        {"question": sample.question, "answer": "red", "image": "image.png", "bboxs": []},
    ]), encoding="utf-8")
    output = tmp_path / "results"
    assert entry.main([
        "--model", loaded.spec.name, "--methods", "vcd", "icd", "--datasets", "example",
        "--data-root", str(data.parent), "--output-dir", str(output),
        "--device", "cpu", "--dtype", "float32", "--max-pixels", "64",
        "--max-new-tokens", "3", "--greedy",
    ]) == 0
    assert len(loads) == 1 and loads[0]["eager_attention"] is True
    base = PROMPTS["qa"].format(question=sample.question)
    assert prompts == [base, base, DEFAULT_ICD_PREFIX + "\n" + base]
    with (output / f"{loaded.spec.name}__example.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["method"] for row in rows] == ["vcd", "icd"]
    assert all(row["sampling"] == "False" and row["contrastive_alpha"] == "3.0" for row in rows)
    assert rows[0]["vcd_noise_step"] == "500" and rows[0]["vcd_noise_seed"] == "42"
    assert rows[1]["biased_qa_prompt"] == DEFAULT_ICD_PREFIX + "\n" + base
    assert int(rows[1]["biased_prompt_tokens"]) > int(rows[1]["clean_prompt_tokens"])
    summary = json.loads((output / f"{loaded.spec.name}__example__summary.json").read_text("utf-8"))
    assert summary["profile"] is None and summary["layers"] is None
    assert summary["methods"]["vcd"]["n_samples"] == summary["methods"]["icd"]["n_samples"] == 1
    assert summary["decoding"]["vcd_noise_step"] == 500
    assert summary["decoding"]["icd_prefix"] == DEFAULT_ICD_PREFIX
    assert summary["decoding"]["mask_applies_to"] == []


def test_baseline_results_are_unchanged_when_run_alongside_const(tiny_sample, tmp_path, monkeypatch):
    import scripts.run_knockout_qa as entry
    import vea.models as models
    from vea.knockout_profiling import make_profile, save_knockout_profile

    loaded, sample = tiny_sample
    _capture_prompts(loaded, monkeypatch)
    monkeypatch.setattr(models, "load_model", lambda *args, **kwargs: loaded)
    profile = make_profile([{
        "status": "ok", "layer_effects": [
            {"delta_logit": value, "delta_logprob": value} for value in (0.1, 0.5, -0.2)
        ],
    }], model=loaded.spec.name, dataset="example")
    profile_path = save_knockout_profile(profile, tmp_path / "profile.json")
    data = tmp_path / "data" / "example"
    (data / "images").mkdir(parents=True)
    (data / "images" / "image.png").write_bytes(sample.image_path.read_bytes())
    (data / "metadata.json").write_text(json.dumps([
        {"question": sample.question, "answer": "red", "image": "image.png", "bboxs": []},
    ]), encoding="utf-8")
    common = [
        "--model", loaded.spec.name, "--datasets", "example", "--data-root", str(data.parent),
        "--device", "cpu", "--dtype", "float32", "--max-pixels", "64", "--max-new-tokens", "3",
    ]
    outputs = []
    for name, methods in [("baselines", ["vcd", "icd"]), ("combined", ["contrastive", "vcd", "icd"])]:
        output = tmp_path / name
        extra = ["--profile", str(profile_path)] if name == "combined" else []
        assert entry.main([*common, "--methods", *methods, *extra, "--output-dir", str(output)]) == 0
        with (output / f"{loaded.spec.name}__example.csv").open(encoding="utf-8", newline="") as file:
            outputs.append({row["method"]: row for row in csv.DictReader(file)})
        summary = json.loads((output / f"{loaded.spec.name}__example__summary.json").read_text("utf-8"))
        assert summary["decoding"]["mask_applies_to"] == (["contrastive"] if name == "combined" else [])
    for method in ("vcd", "icd"):
        for key, value in outputs[0][method].items():
            other = outputs[1][method][key]
            if key in ("clean_prompt_tokens", "biased_prompt_tokens"):
                # An extra method has no values for these optional columns,
                # so pandas serializes their integer counts as floats.
                assert float(other) == float(value)
            else:
                assert other == value
    assert not loaded.model.model.language_model._forward_pre_hooks


@pytest.mark.parametrize("args,error_message", [
    (["--methods", "vcd", "--vcd-noise-step", "1000"], "noise step"),
    (["--methods", "icd", "--icd-prefix", " "], "prefix"),
    (["--methods", "contrastive"], "--profile"),
])
def test_invalid_baseline_settings_or_missing_required_profile_fail_before_loading(
    monkeypatch, capsys, args, error_message,
):
    import scripts.run_knockout_qa as entry
    import vea.models as models

    monkeypatch.setattr(models, "load_model", lambda *a, **k: pytest.fail("must validate first"))
    with pytest.raises(SystemExit) as error:
        entry.main(["--model", "qwen2.5-vl-7b", *args])
    assert error.value.code == 2
    assert error_message in capsys.readouterr().err
