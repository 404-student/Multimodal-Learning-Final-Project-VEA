"""Contrastive QA against a fixed, low-attention-only visual input.

Visual features are masked after multimodal merging, before the text decoder.
The original and biased branches retain separate KV caches and share exactly
the same generated answer prefix. No generation-config logits processors are
applied: sampling follows the explicit contrastive and plausibility formulas.
"""

from __future__ import annotations

import inspect
import math
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch

from vea.attention import evidence_scores
from vea.config import GenerationConfig

__all__ = [
    "ContrastiveConfig", "VisualBias", "build_visual_bias", "contrastive_logits",
    "generate_paired_contrastive_answer", "generate_contrastive_answer", "evaluate_contrastive_sample",
]


@dataclass(frozen=True)
class ContrastiveConfig:
    alpha: float = 3.0
    beta: float = 0.1
    attention_threshold: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("contrastive alpha must be finite and nonnegative")
        if not math.isfinite(self.beta) or not 0 < self.beta <= 1:
            raise ValueError("contrastive beta must be in (0, 1]")
        threshold = self.attention_threshold
        if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
            raise ValueError("attention threshold must be finite and nonnegative")


@dataclass(frozen=True)
class VisualBias:
    image_span: tuple[int, int]
    scores: np.ndarray = field(repr=False)
    keep_mask: np.ndarray = field(repr=False)
    threshold: float


def build_visual_bias(attention, layout, layers, threshold=None) -> VisualBias:
    """Keep image tokens strictly below their mean (or an explicit raw threshold).

    ``attention`` is already head-averaged; ``evidence_scores`` averages only the
    selected layers. Neither ground-truth boxes nor answers enter this mask.
    """
    scores = evidence_scores(attention, layout, layers)
    if not scores.size or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("image attention must be a nonempty, finite, nonnegative vector")
    threshold = float(scores.mean()) if threshold is None else float(threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("attention threshold must be finite and nonnegative")
    return VisualBias(layout.image_span, scores, scores < threshold, threshold)


def contrastive_logits(clean_logits, biased_logits, *, alpha=3.0, beta=0.1):
    """Combine log probabilities, then mask candidates using the clean branch."""
    ContrastiveConfig(alpha=alpha, beta=beta)
    if clean_logits.shape != biased_logits.shape or not clean_logits.numel():
        raise ValueError("both branches must have the same nonempty vocabulary shape")
    clean = clean_logits.float().log_softmax(dim=-1)
    biased = biased_logits.float().log_softmax(dim=-1)
    if not torch.isfinite(clean).all() or not torch.isfinite(biased).all():
        raise ValueError("model logits must yield finite log probabilities")
    cutoff = clean.amax(dim=-1, keepdim=True) + math.log(beta)
    scores = (1 + alpha) * clean - alpha * biased
    return scores.masked_fill(clean < cutoff, float("-inf"))


def _text_decoder(model):
    for path in (
        "model.language_model", "model", "language_model.model",
        "language_model", "model.language_model.model",
    ):
        decoder = model
        for part in path.split("."):
            decoder = getattr(decoder, part, None)
        if getattr(decoder, "layers", None) is not None:
            return decoder
    raise NotImplementedError(
        f"cannot locate the text decoder of {type(model).__name__} for visual-token masking"
    )


@contextmanager
def _mask_visual_embeddings(model, bias):
    """Apply the intervention to one biased prefill, and always remove the hook."""
    calls = 0

    def mask(module, args, kwargs):
        nonlocal calls
        embeddings = kwargs.get("inputs_embeds")
        if embeddings is None:
            raise NotImplementedError("text decoder must receive merged inputs_embeds")
        start, end = bias.image_span
        if embeddings.ndim != 3 or not 0 <= start < end <= embeddings.shape[1]:
            raise ValueError("visual-token span does not match the decoder's prefill embeddings")
        if bias.keep_mask.shape != (end - start,):
            raise ValueError("visual mask length does not match the image-token span")
        masked = embeddings.clone()
        keep = torch.as_tensor(bias.keep_mask, device=masked.device, dtype=torch.bool)
        masked[:, start:end] = masked[:, start:end].masked_fill(~keep[None, :, None], 0)
        calls += 1
        return args, {**kwargs, "inputs_embeds": masked}

    handle = _text_decoder(model).register_forward_pre_hook(mask, with_kwargs=True, prepend=True)
    try:
        yield
        if calls != 1:
            raise RuntimeError(f"expected one biased visual prefill, observed {calls}")
    finally:
        handle.remove()


def _generation_kwargs(model, inputs):
    kwargs = {key: value for key, value in inputs.items() if key != "input_ids"}
    kwargs.update(use_cache=True, output_attentions=False, output_hidden_states=False)
    kwargs["return_dict"] = True
    ids = inputs["input_ids"]
    kwargs.setdefault("attention_mask", torch.ones_like(ids))
    # Use each model's own multimodal position logic, exactly as HF generate does.
    prepare_positions = getattr(model, "_prepare_position_ids_for_generation", None)
    if "position_ids" not in kwargs and prepare_positions is not None:
        kwargs["position_ids"] = prepare_positions(ids, kwargs)
    parameters = inspect.signature(model.forward).parameters
    if "logits_to_keep" in parameters:
        kwargs["logits_to_keep"] = 1
    # Transformers 4.x still uses cache_position; recent 5.x slices via
    # next_sequence_length instead. HF's update helper owns both cache formats.
    if "cache_position" in parameters:
        kwargs["cache_position"] = torch.arange(ids.shape[1], device=ids.device)
    return kwargs


def _eos_ids(model, processor):
    for source in (getattr(model, "generation_config", None), model.config,
                   getattr(processor, "tokenizer", None)):
        value = getattr(source, "eos_token_id", None)
        if value is not None:
            return {int(value)} if isinstance(value, int) else {int(item) for item in value}
    return set()


@torch.no_grad()
def generate_paired_contrastive_answer(
    model, processor, inputs, biased_inputs, *,
    config: ContrastiveConfig | None = None, generation: GenerationConfig | None = None,
    biased_prefill=None,
) -> tuple[str, int]:
    """Decode paired inputs with independent prompts, positions and KV caches.

    Both branches append the same generated token, even when their prompt
    lengths differ (ICD). An optional context factory intervenes only during the
    biased prefill; const uses it for its existing visual embedding mask.
    """
    from transformers.generation.utils import GenerationMixin

    config = config or ContrastiveConfig()
    generation = generation or GenerationConfig(do_sample=True)
    clean_ids, biased_ids = inputs["input_ids"], biased_inputs["input_ids"]
    for branch in (inputs, biased_inputs):
        ids = branch["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
            raise ValueError("contrastive QA requires one nonempty prompt at a time")
        if any(branch.get(key) is not None for key in ("cache", "past_key_values")):
            raise ValueError("contrastive QA requires a fresh prompt without an existing cache")
    if clean_ids.device != biased_ids.device:
        raise ValueError("both contrastive branches must use the same device")
    if generation.max_new_tokens <= 0 or generation.num_beams != 1:
        raise ValueError("contrastive QA requires max_new_tokens > 0 and num_beams=1")
    if getattr(model, "training", False):
        raise ValueError("contrastive QA requires model.eval()")
    if getattr(model.config, "is_encoder_decoder", False):
        raise NotImplementedError("contrastive QA currently requires a decoder-only VLM")
    clean_kwargs = _generation_kwargs(model, inputs)
    biased_kwargs = _generation_kwargs(model, biased_inputs)
    eos = _eos_ids(model, processor)
    generator = torch.Generator(device=clean_ids.device).manual_seed(generation.seed)
    slice_with_length = "next_sequence_length" in inspect.signature(
        GenerationMixin.prepare_inputs_for_generation
    ).parameters
    prompt_length = clean_ids.shape[1]

    def forward_branch(branch_ids, kwargs, step, biased=False):
        extra = {"next_sequence_length": None if step == 0 else 1} if slice_with_length else {}
        prepared = model.prepare_inputs_for_generation(
            branch_ids, is_first_iteration=step == 0, **extra, **kwargs,
        )
        if biased and step == 0 and biased_prefill is not None:
            with biased_prefill():
                output = model(**prepared)
        else:
            output = model(**prepared)
        logits = output.logits[:, -1].float().clone()
        kwargs = model._update_model_kwargs_for_generation(output, kwargs)
        if not any(kwargs.get(key) is not None for key in ("cache", "past_key_values")):
            raise RuntimeError("model did not return a KV cache for contrastive decoding")
        return logits, kwargs

    for step in range(generation.max_new_tokens):
        clean_logits, clean_kwargs = forward_branch(clean_ids, clean_kwargs, step)
        biased_logits, biased_kwargs = forward_branch(biased_ids, biased_kwargs, step, biased=True)
        scores = contrastive_logits(
            clean_logits, biased_logits, alpha=config.alpha, beta=config.beta,
        )
        token = (torch.multinomial(scores.softmax(-1), 1, generator=generator)
                 if generation.do_sample else scores.argmax(dim=-1, keepdim=True))
        clean_ids = torch.cat((clean_ids, token), dim=-1)
        biased_ids = torch.cat((biased_ids, token), dim=-1)
        if token.item() in eos:
            break
    generated = clean_ids[:, prompt_length:]
    text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    return text, int(generated.shape[1])


@torch.no_grad()
def generate_contrastive_answer(
    model, processor, inputs, bias: VisualBias, *,
    config: ContrastiveConfig | None = None, generation: GenerationConfig | None = None,
) -> tuple[str, int]:
    """Run const with its original fixed low-attention embedding intervention."""
    if bias.image_span[1] > inputs["input_ids"].shape[1]:
        raise ValueError("image-token span exceeds the prompt length")
    return generate_paired_contrastive_answer(
        model, processor, inputs, inputs, config=config, generation=generation,
        biased_prefill=lambda: _mask_visual_embeddings(model, bias),
    )


def evaluate_contrastive_sample(
    sample, qa_model, attributor, *, config=None, generation=None, attribution=None,
) -> dict:
    """Use the usual QA prompt and metrics, with attention-biased decoding."""
    from vea.config import PROMPTS
    from vea.metrics import score_answer
    from vea.models import build_inputs

    config = config or ContrastiveConfig()
    generation = generation or GenerationConfig(do_sample=True)
    if attributor.loaded is not qa_model:
        raise ValueError("contrastive QA must use the answering model's own attention")
    attribution = attribution or attributor.attend(sample, PROMPTS["qa"])
    layers = attributor.profiled_layers
    bias = build_visual_bias(
        attribution.attention, attribution.layout, layers, config.attention_threshold,
    )
    image = sample.load_image()
    inputs = build_inputs(qa_model.processor, image, sample.question, PROMPTS["qa"])
    if inputs["input_ids"].shape[1] != attribution.layout.n_input_tokens:
        raise ValueError("QA prompt tokenization does not match its attention attribution")
    prediction, n_tokens = generate_contrastive_answer(
        qa_model.model, qa_model.processor, inputs.to(qa_model.device), bias,
        config=config, generation=generation,
    )
    return {
        "sample_id": sample.sample_id, "dataset": sample.dataset, "model": qa_model.spec.name,
        "method": "contrastive", "image_path": sample.image_path.name,
        "question": sample.question, "true_answer": sample.answers[0] if sample.answers else "",
        "model_answer": prediction, "n_ans_tokens": n_tokens,
        "contrastive_alpha": config.alpha, "contrastive_beta": config.beta,
        "attention_threshold": bias.threshold,
        "attention_threshold_rule": "image_mean" if config.attention_threshold is None else "fixed",
        "n_image_tokens": len(bias.keep_mask), "n_kept_visual_tokens": int(bias.keep_mask.sum()),
        "n_zeroed_visual_tokens": int((~bias.keep_mask).sum()),
        "attention_layers": str(layers), "sampling": generation.do_sample, "seed": generation.seed,
        **score_answer(sample.answers, prediction),
    }
