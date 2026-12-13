"""Profile VEA layers using paired, layer-local logit-lens interventions.

Every decoder block is evaluated on its normal input. A local replay blocks
evidence keys for the last query, but its output is used only for measurement.
The original block output is always passed to the next block.
"""

from __future__ import annotations

import copy
import csv
import inspect
import json
import math
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vea.config import PROMPTS, VeaConfig

__all__ = [
    "KnockoutProfile", "select_layers", "make_profile", "probe_layer_effects",
    "profile_knockout_layers", "save_knockout_profile", "load_knockout_profile",
]

_METHOD = "logit_lens_knockout"
_BACKEND = "vea_profile_evidence_knockout"


@dataclass
class KnockoutProfile:
    model: str
    dataset: str
    n_layers: int
    n_samples: int
    n_requested: int
    layers: list[int]
    score_metric: str
    layer_scores: list[float]
    layer_delta_logit: list[float]
    layer_delta_logprob: list[float]
    metadata: dict = field(default_factory=dict)
    sample_records: list[dict] = field(default_factory=list, repr=False)


def select_layers(scores, fraction: float = 0.1) -> list[int]:
    """Largest signed scores; round up and break ties by smaller layer index."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("layer scores must be a nonempty finite vector")
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("layer fraction must be in (0, 1]")
    n_keep = max(1, math.ceil(len(scores) * fraction))
    ranked = np.lexsort((np.arange(len(scores)), -scores))
    return sorted(int(layer) for layer in ranked[:n_keep])


def make_profile(
    records: Sequence[dict], *, model: str, dataset: str, top_fraction=0.1,
    score_metric="logit", metadata: dict | None = None,
) -> KnockoutProfile:
    if score_metric not in ("logit", "logprob"):
        raise ValueError("score metric must be logit or logprob")
    usable = [record for record in records if record["status"] == "ok"]
    if not usable:
        raise ValueError(
            "no usable diagnostic samples with visible evidence and a reference answer"
        )
    n_layers = len(usable[0]["layer_effects"])
    if not n_layers or any(len(record["layer_effects"]) != n_layers for record in usable):
        raise ValueError("all usable samples must have the same nonempty layer stack")
    means = {}
    for metric in ("logit", "logprob"):
        values = np.asarray([
            [row[f"delta_{metric}"] for row in record["layer_effects"]] for record in usable
        ], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("layer effects must be finite")
        means[metric] = values.mean(axis=0).tolist()
    scores = means[score_metric]
    return KnockoutProfile(
        model=model, dataset=dataset, n_layers=n_layers, n_samples=len(usable),
        n_requested=len(records), layers=select_layers(scores, top_fraction),
        score_metric=score_metric, layer_scores=scores,
        layer_delta_logit=means["logit"], layer_delta_logprob=means["logprob"],
        metadata={
            **(metadata or {}), "layer_top_fraction": top_fraction,
            "score_definition": "mean over diagnostic samples of keep minus knockout",
            "layer_numbering": "0-based in layers; 1-based in sample layer_effects and plot",
            "target_policy": "first token of first nonempty reference; strip; no special tokens",
            "knockout_query": "last_prompt_token", "knockout_heads": "all",
            "knockout_normalization": "softmax after evidence-key logits are set to -infinity",
            "knockout_propagated": False,
            "skipped_reasons": dict(Counter(
                record["reason"] for record in records if record["status"] != "ok"
            )),
        },
        sample_records=list(records),
    )


def _text_components(model):
    for path in (
        "model.language_model", "model", "language_model.model",
        "language_model", "model.language_model.model",
    ):
        stack = model
        for part in path.split("."):
            stack = getattr(stack, part, None)
        if getattr(stack, "layers", None) is not None and callable(getattr(stack, "norm", None)):
            break
    else:
        raise NotImplementedError("cannot locate decoder layers and their final text norm")
    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if callable(getter) else getattr(model, "lm_head", None)
    if not callable(head):
        raise NotImplementedError("model does not expose a callable output head")
    return stack.layers, stack.norm, head, path + ".norm"


def _knockout_eager(module, query, key, value, attention_mask, *args, **kwargs):
    import torch

    state = module._vea_profile_knockout
    q_length, k_length = query.shape[-2], key.shape[-2]
    indices = state["indices"]
    if any(index < 0 or index >= k_length for index in indices):
        raise ValueError("evidence key index is outside the attention sequence")
    if attention_mask is None:
        mask = torch.zeros(
            (query.shape[0], 1, q_length, k_length), device=query.device, dtype=query.dtype,
        )
    else:
        if attention_mask.ndim != 4 or attention_mask.dtype == torch.bool:
            raise ValueError("profiling requires an additive 4D eager attention mask")
        if attention_mask.shape[-2] not in (1, q_length):
            raise ValueError("attention mask query dimension does not match the decoder input")
        mask = attention_mask.expand(
            *attention_mask.shape[:-2], q_length, attention_mask.shape[-1],
        ).clone()
    # All other queries and the original causal/padding constraints stay intact.
    mask[..., -1, indices] = float("-inf")
    output, weights = state["eager"](
        module, query, key, value, mask, *args, **kwargs,
    )
    if weights is None:
        raise RuntimeError("the knockout replay did not return eager attention weights")
    state["calls"] += 1
    state["masked_weight_after_max"] = float(weights[..., -1, indices].abs().max().item())
    if not torch.isfinite(output).all():
        raise RuntimeError("knockout produced nonfinite attention; no valid remaining keys")
    return output, weights


@contextmanager
def _knockout_attention(attention_module, indices):
    original = attention_module.config
    if original._attn_implementation != "eager":
        raise ValueError("knockout profiling requires eager attention")
    if hasattr(attention_module, "_vea_profile_knockout"):
        raise RuntimeError("nested profiling of the same attention module is unsupported")
    source = inspect.getmodule(type(attention_module))
    registry = getattr(source, "ALL_ATTENTION_FUNCTIONS", None)
    eager = getattr(source, "eager_attention_forward", None)
    if registry is None or not callable(eager):
        raise NotImplementedError("model lacks the Transformers eager attention interface")
    existed, previous = _BACKEND in registry, registry.get(_BACKEND)
    temporary = copy.copy(original)
    temporary._attn_implementation = _BACKEND
    state = {"indices": list(indices), "eager": eager, "calls": 0}
    registry[_BACKEND] = _knockout_eager
    # Copy only this attention module's config. The backbone's config remains
    # eager, so its usual causal and padding masks are still constructed.
    attention_module.config = temporary
    attention_module._vea_profile_knockout = state
    try:
        yield state
    finally:
        attention_module.config = original
        del attention_module._vea_profile_knockout
        if existed:
            registry[_BACKEND] = previous
        else:
            del registry[_BACKEND]


def _hidden(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def _token_scores(logits, target):
    if not 0 <= target < len(logits):
        raise ValueError("target token is outside the output vocabulary")
    if not np.isfinite(logits).all():
        raise RuntimeError("the readout contains nonfinite logits")
    logit = float(logits[target])
    logprob = float(logit - np.logaddexp.reduce(logits, dtype=np.float64))
    return {"logit": logit, "logprob": logprob, "probability": float(np.exp(logprob)),
            "rank": int(1 + np.count_nonzero(logits > logit))}


def probe_layer_effects(model, inputs, evidence_token_indices, *, target_token_id: int) -> dict:
    """Read paired layer outputs while the full model follows its clean path.

    The hook receives a normal block output. It calls that block's forward
    directly for a local replay, bypassing its own hook, and returns the original
    output object. No cache or knockout hidden state can reach the next layer.
    """
    import torch

    if model.training:
        raise ValueError("profiling requires model.eval()")
    if any(inputs.get(key) is not None for key in ("cache", "past_key_value", "past_key_values")):
        raise ValueError("profiling only supports cache-free decoder inputs")
    if inputs["input_ids"].shape[0] != 1 or inputs["input_ids"].shape[1] == 0:
        raise ValueError("profiling requires one nonempty prompt at a time")
    layers, norm, head, norm_path = _text_components(model)
    indices = sorted(set(int(index) for index in evidence_token_indices))
    n_tokens = int(inputs["input_ids"].shape[1])
    if any(index < 0 or index >= n_tokens for index in indices):
        raise ValueError("evidence token is outside the prompt")
    results, final_readout = {}, {}

    def readout(hidden):
        # Block outputs are before the final norm, including the last block.
        logits = head(norm(hidden[:, -1:, :]))[0, -1]
        values = logits.float().cpu().numpy().copy()
        return values, _token_scores(values, target_token_id)

    def hook_for(index):
        def after_block(block, args, kwargs, output):
            if index in results:
                raise RuntimeError("a decoder block was visited more than once on the clean path")
            cache_keys = ("cache", "past_key_value", "past_key_values")
            if any(kwargs.get(key) is not None for key in cache_keys):
                raise ValueError("profiling only supports cache-free decoder inputs")
            keep_hidden = _hidden(output)
            if indices:
                with _knockout_attention(block.self_attn, indices) as intervention:
                    knocked_out = block.forward(*args, **kwargs)
                if intervention["calls"] != 1:
                    raise RuntimeError("the layer-local knockout was not applied exactly once")
                removed_hidden = _hidden(knocked_out)
                masked_max = intervention["masked_weight_after_max"]
            else:
                removed_hidden, masked_max = keep_hidden, 0.0
            keep_logits, keep = readout(keep_hidden)
            _, removed = readout(removed_hidden)
            results[index] = {
                "layer": index + 1,
                **{f"keep_{key}": value for key, value in keep.items()},
                **{f"knockout_{key}": value for key, value in removed.items()},
                "delta_logit": keep["logit"] - removed["logit"],
                "delta_logprob": keep["logprob"] - removed["logprob"],
                "delta_probability": keep["probability"] - removed["probability"],
                "masked_weight_after_max": masked_max,
            }
            if index == len(layers) - 1:
                final_readout.update(logits=keep_logits, dtype=keep_hidden.dtype)
            return output  # Critical: only the unmodified output continues.
        return after_block

    kwargs = {"use_cache": False, "output_attentions": False,
              "output_hidden_states": False, "return_dict": True}
    for option in ("logits_to_keep", "num_logits_to_keep"):
        if option in inspect.signature(model.forward).parameters:
            kwargs[option] = 1
            break
    with torch.no_grad(), ExitStack() as cleanup:
        for index, block in enumerate(layers):
            handle = block.register_forward_hook(hook_for(index), with_kwargs=True)
            cleanup.callback(handle.remove)
        outputs = model(**inputs, **kwargs)
        actual = outputs.logits[0, -1].float().cpu().numpy()
        if len(results) != len(layers):
            raise RuntimeError("profiling did not visit every decoder block")
        tolerance = max(1e-5, 4 * torch.finfo(final_readout["dtype"]).eps)
        if not np.allclose(final_readout["logits"], actual, rtol=tolerance, atol=tolerance):
            raise RuntimeError("the clean last-layer readout does not match the model logits")
        error = float(np.abs(final_readout["logits"] - actual).max())
    return {
        "status": "ok", "target_token_id": int(target_token_id),
        "evidence_token_indices": indices, "query_token_index": n_tokens - 1,
        "final_norm_path": norm_path, "knockout_propagated": False,
        "forward_check": {"passed": True, "max_abs_error": error, "tolerance": tolerance},
        "layer_effects": [results[index] for index in range(len(layers))],
    }


def _reference_target(tokenizer, answers):
    for answer_index, answer in enumerate(answers):
        if not answer.strip():
            continue
        ids = tokenizer(answer.strip(), add_special_tokens=False)["input_ids"]
        if ids:
            token = int(ids[0])
            return {"answer": answer, "answer_index": answer_index, "token_id": token,
                    "text": tokenizer.decode([token], skip_special_tokens=False)}
    return None


def profile_knockout_layers(loaded, samples, config=None, *, score_metric="logit", progress=None):
    """One normal model traversal plus one isolated replay per decoder block."""
    from vea.adapters import get_adapter
    from vea.evidence import build_evidence_labels
    from vea.layout import build_layout
    from vea.models import build_inputs

    config = config or VeaConfig()
    # Validate before any costly forwards.
    select_layers([0], config.layer_top_fraction)
    if score_metric not in ("logit", "logprob"):
        raise ValueError("score metric must be logit or logprob")
    adapter = get_adapter(loaded.processor)
    records = []
    for index, sample in enumerate(samples):
        record = {"sample_id": sample.sample_id, "dataset": sample.dataset,
                  "question": sample.question, "answers": sample.answers}
        target = _reference_target(loaded.processor.tokenizer, sample.answers)
        if not sample.boxes or target is None:
            record.update(
                status="skipped", reason="no_evidence" if not sample.boxes else "no_reference",
            )
        else:
            image = sample.load_image()
            inputs = build_inputs(loaded.processor, image, sample.question, PROMPTS["qa"])
            layout = build_layout(inputs, image, loaded.processor, sample.question, adapter)
            labels = build_evidence_labels(
                sample.boxes, image, loaded.processor, layout,
                rule=config.overlap_rule, adapter=adapter,
            )
            patches = np.flatnonzero(labels.patch_mask).tolist()
            if not patches:
                record.update(status="skipped", reason="no_visible_evidence")
            else:
                start, _ = layout.image_span
                record.update(probe_layer_effects(
                    loaded.model, inputs.to(loaded.device), [start + p for p in patches],
                    target_token_id=target["token_id"],
                ))
                record.update(target=target, evidence_patch_indices=patches,
                              image_path=str(sample.image_path.resolve()),
                              bboxs_model_input=labels.boxes)
        records.append(record)
        if progress is not None:
            progress(index)
    return make_profile(
        records, model=loaded.spec.name, dataset=records[0]["dataset"] if records else "",
        top_fraction=config.layer_top_fraction, score_metric=score_metric,
        metadata={"model_id": loaded.spec.hf_id, "max_pixels": config.max_pixels,
                  "overlap_rule": config.overlap_rule, "qa_prompt_template": PROMPTS["qa"]},
    )


def save_knockout_profile(profile: KnockoutProfile, path: Path | str) -> Path:
    path = Path(path)
    artifacts = {
        "samples": path.with_name(path.stem + "__samples.jsonl"),
        "layers": path.with_name(path.stem + "__layers.csv"),
        "figure": path.with_name(path.stem + "__scores.png"),
    }
    if any(p.exists() for p in [path, *artifacts.values()]):
        raise FileExistsError(f"profile output already exists: {path}; use a new --output-dir")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": _METHOD, "model": profile.model, "dataset": profile.dataset,
        "n_layers": profile.n_layers, "n_samples": profile.n_samples,
        "n_requested": profile.n_requested, "layers": profile.layers,
        "score_metric": profile.score_metric, "layer_scores": profile.layer_scores,
        "layer_delta_logit": profile.layer_delta_logit,
        "layer_delta_logprob": profile.layer_delta_logprob, "metadata": profile.metadata,
        "files": {key: value.name for key, value in artifacts.items()},
    }
    with artifacts["samples"].open("w", encoding="utf-8") as file:
        for record in profile.sample_records:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    with artifacts["layers"].open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "layer_index", "layer_number", "selected", "n_samples", "score",
            "mean_delta_logit", "mean_delta_logprob",
        ])
        writer.writeheader()
        for index in range(profile.n_layers):
            writer.writerow({
                "layer_index": index, "layer_number": index + 1,
                "selected": index in profile.layers, "n_samples": profile.n_samples,
                "score": profile.layer_scores[index],
                "mean_delta_logit": profile.layer_delta_logit[index],
                "mean_delta_logprob": profile.layer_delta_logprob[index],
            })
    _save_score_figure(profile, artifacts["figure"])
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


def _save_score_figure(profile, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    figure = Figure(figsize=(10, 4.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.bar(np.arange(profile.n_layers) + 1, profile.layer_scores,
           color=["#2476b8" if i in profile.layers else "#bfc7ce" for i in range(profile.n_layers)])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(
        xlabel="Decoder layer (1-based)",
        ylabel=f"Mean delta {profile.score_metric} (keep - knockout)",
        title=f"{profile.model}: layer-local evidence contribution ({profile.n_samples} samples)",
    )
    ax.legend(handles=[Patch(color="#2476b8", label="Selected layers")])
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    figure.savefig(path, dpi=150)
    figure.clear()


def load_knockout_profile(path: Path | str) -> KnockoutProfile:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("method") != _METHOD:
        raise ValueError("expected a profile produced by profile_knockout_layers.py")
    keys = ("model", "dataset", "n_layers", "n_samples", "n_requested", "layers", "score_metric",
            "layer_scores", "layer_delta_logit", "layer_delta_logprob", "metadata")
    profile = KnockoutProfile(**{key: payload[key] for key in keys})
    for scores in (profile.layer_scores, profile.layer_delta_logit, profile.layer_delta_logprob):
        if len(scores) != profile.n_layers or not np.isfinite(scores).all():
            raise ValueError("profile scores must be finite and match the layer count")
    valid_layers = all(
        isinstance(index, int) and 0 <= index < profile.n_layers for index in profile.layers
    )
    if not profile.layers or len(set(profile.layers)) != len(profile.layers) or not valid_layers:
        raise ValueError("invalid selected layer indices in profile")
    if profile.score_metric not in ("logit", "logprob"):
        raise ValueError("invalid score metric in profile")
    return profile
