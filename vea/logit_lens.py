"""Training-free next-token readouts at the last position of the QA prompt.

These are diagnostic projections, not early-exit generations or causal evidence.
The reference answer is used only to select a token to measure after inference.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator, Sequence

import numpy as np

__all__ = [
    "extract_prompt_diagnostics",
    "iter_layer_readouts",
    "plot_logit_lens",
    "summarize_logit_lens",
    "validate_final_readout",
]


def iter_layer_readouts(hidden_states, *, norm, head) -> Iterator:
    """Project each decoder layer, excluding the embedding entry at index 0.

    HF's supported language models return L+1 states. States 1 through L-1 are
    residual streams, while state L has already passed through the final norm.
    Applying norm to state L again changes the model's actual readout.
    """
    if len(hidden_states) < 2:
        raise ValueError("hidden_states must include embeddings and decoder layers")
    for index, hidden in enumerate(hidden_states[1:], start=1):
        last = hidden[:, -1:, :]
        yield head(norm(last) if index < len(hidden_states) - 1 else last)


def _resolve_readout(model):
    # Transformers 5 nests the text backbone inside the multimodal model;
    # earlier Qwen, LLaVA, and Gemma releases use the other layouts below.
    for path in (
        "model.language_model.norm", "model.norm", "language_model.model.norm",
        "language_model.norm", "model.language_model.model.norm",
    ):
        module = model
        for part in path.split("."):
            module = getattr(module, part, None)
        if callable(module):
            break
    else:
        raise NotImplementedError(
            "Cannot locate the final language-model norm for logit lens; "
            "use --no-logit-lens for attention-only diagnostics."
        )
    getter = getattr(model, "get_output_embeddings", None)
    head = getter() if callable(getter) else None
    if head is None:
        head = getattr(model, "lm_head", None)
    if not callable(head):
        raise NotImplementedError("Logit lens requires the model's output embedding/lm_head")
    return module, head, path


def validate_final_readout(projected, actual, *, rtol=1e-5, atol=1e-5) -> dict:
    """Fail explicitly if the final-state convention or readout path is wrong."""
    projected, actual = np.asarray(projected), np.asarray(actual)
    passed = projected.shape == actual.shape and np.allclose(
        projected, actual, rtol=rtol, atol=atol,
    )
    if not passed:
        raise RuntimeError(
            "Logit lens final-layer readout does not match the model's logits. "
            "Check the final norm and output-head implementation; "
            "use --no-logit-lens for attention-only diagnostics."
        )
    return {
        "passed": True,
        "max_abs_error": float(np.max(np.abs(projected - actual))),
        "top1_matches": bool(projected.argmax() == actual.argmax()),
        "rtol": rtol,
        "atol": atol,
        "compared_to": "unprocessed forward logits at the last prompt position",
    }


def extract_prompt_diagnostics(model, tokenizer, inputs, answers: Sequence[str]):
    """Collect attention and logit-lens curves in one prompt-only forward pass.

    Only last-position hidden vectors survive the forward pass. Full hidden
    states and attention tensors are released before projecting the layers.
    No hidden states or vocabulary-wide distributions are written to disk.
    """
    import torch

    from vea.attention import attention_from_outputs

    norm, head, norm_path = _resolve_readout(model)
    kwargs = {
        "output_attentions": True, "output_hidden_states": True,
        "use_cache": False, "return_dict": True,
    }
    parameters = inspect.signature(model.forward).parameters
    for option in ("logits_to_keep", "num_logits_to_keep"):
        if option in parameters:
            kwargs[option] = 1
            break
    with torch.no_grad():
        outputs = model(**inputs, **kwargs)
        attention = attention_from_outputs(outputs)
        hidden = getattr(outputs, "hidden_states", None)
        if not hidden or len(hidden) != attention.shape[0] + 1:
            raise RuntimeError(
                "Logit lens expects embeddings plus one hidden state per decoder layer"
            )
        # Clone the slices: views would keep every full-sequence tensor alive.
        snapshots = tuple(state[:, -1:, :].detach().clone() for state in hidden)
        actual = outputs.logits[0, -1].float().cpu().numpy().copy()
        tolerance = max(1e-5, 4 * torch.finfo(hidden[-1].dtype).eps)
        del hidden, outputs
        readouts = np.stack([
            logits[0, -1].float().cpu().numpy()
            for logits in iter_layer_readouts(snapshots, norm=norm, head=head)
        ])
        del snapshots
    check = validate_final_readout(readouts[-1], actual, rtol=tolerance, atol=tolerance)
    # Anchor the endpoint to the actual forward logits after checking the readout.
    # This removes small differences caused by the head's matrix-multiply shape.
    readouts[-1] = actual
    report = summarize_logit_lens(readouts, tokenizer, answers)
    report.update({
        "source": "last_prompt_token",
        "query_token_index": int(inputs["input_ids"].shape[1]) - 1,
        "final_norm_path": norm_path,
        "final_state_already_normalized": True,
        "final_readout_check": check,
    })
    return attention, report


def summarize_logit_lens(logits, tokenizer, answers: Sequence[str]) -> dict:
    """Reduce L-by-vocabulary logits to reference-token probabilities and ranks."""
    logits = np.asarray(logits)
    if logits.ndim != 2 or not all(logits.shape) or not np.isfinite(logits).all():
        raise ValueError("logits must be a nonempty, finite (layers, vocabulary) array")
    target = None
    for index, answer in enumerate(answers):
        text = answer.strip()
        if not text:
            continue
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids:
            token_id = int(ids[0])
            target = {
                "answer": answer, "answer_index": index, "token_id": token_id,
                "text": tokenizer.decode([token_id], skip_special_tokens=False),
            }
            break
    if target is None:
        raise ValueError("logit lens requires a nonempty, tokenizable reference answer")
    token_id = target["token_id"]
    if not 0 <= token_id < logits.shape[1]:
        raise ValueError("reference token is outside the output vocabulary")
    log_z = np.logaddexp.reduce(logits, axis=1, dtype=np.float64)
    target_prob = np.exp(logits[:, token_id] - log_z)
    ranks = 1 + np.count_nonzero(logits > logits[:, token_id, None], axis=1)
    top_ids = logits.argmax(axis=1)
    final_top = int(top_ids[-1])
    is_top = top_ids == token_id
    transitions = [
        {"layer": layer + 1, "change": "gain" if is_top[layer] else "loss"}
        for layer in range(1, len(is_top)) if is_top[layer] != is_top[layer - 1]
    ]
    top_layers = np.flatnonzero(is_top)
    return {
        "method": "logit_lens",
        "n_layers": int(logits.shape[0]),
        "vocab_size": int(logits.shape[1]),
        "layer_numbering": "1-based decoder layers; embeddings excluded",
        "target": target,
        "target_selection": "first nonempty reference; strip; add_special_tokens=False; "
                            "first token",
        "rank_definition": "1 + number of vocabulary logits strictly greater than the target",
        "final_top1_token": {
            "token_id": final_top,
            "text": tokenizer.decode([final_top], skip_special_tokens=False),
        },
        "peak_layer": int(target_prob.argmax()) + 1,
        "peak_probability": float(target_prob.max()),
        "first_top1_layer": int(top_layers[0]) + 1 if len(top_layers) else None,
        "first_gain_layer": next((t["layer"] for t in transitions if t["change"] == "gain"), None),
        "first_loss_layer": next((t["layer"] for t in transitions if t["change"] == "loss"), None),
        "top1_transitions": transitions,
        "layers": [
            {
                "layer": layer + 1,
                "target_probability": float(target_prob[layer]),
                "target_rank": int(ranks[layer]),
                "target_is_top1": bool(is_top[layer]),
                "top1_token_id": int(top_ids[layer]),
                "top1_text": tokenizer.decode([int(top_ids[layer])], skip_special_tokens=False),
                "top1_probability": float(np.exp(logits[layer, top_ids[layer]] - log_z[layer])),
                "final_top1_probability": float(np.exp(logits[layer, final_top] - log_z[layer])),
            }
            for layer in range(logits.shape[0])
        ],
        "note": "Only the first reference token is measured. Intermediate projections are "
                "uncalibrated diagnostics, not complete answers or causal proof of visual use. "
                "The final top-1 is from forward logits before generation-time processors.",
    }


def plot_logit_lens(report: dict, *, marked_layers: Sequence[int] = ()):
    """Plot probability and rank, marking selected 1-based decoder layers."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = report["layers"]
    layers = [row["layer"] for row in rows]
    if not set(marked_layers).issubset(layers):
        raise ValueError("marked layers must exist in the logit-lens report")
    probability = [row["target_probability"] for row in rows]
    ranks = [row["target_rank"] for row in rows]
    target = report["target"]
    figure = Figure(figsize=(10, 6), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    axes[0].plot(layers, np.clip(probability, 1e-12, 1), "o-", label="Reference first token")
    if target["token_id"] != report["final_top1_token"]["token_id"]:
        competitor = report["final_top1_token"]["text"]
        axes[0].plot(
            layers, np.clip([row["final_top1_probability"] for row in rows], 1e-12, 1),
            "s--", label=f"Final-layer top-1: {competitor!r}",
        )
    axes[0].set(yscale="log", ylabel="Token probability (log; floor 1e-12)")
    axes[1].plot(layers, ranks, "o-", color="tab:purple", label="Reference token rank")
    axes[1].set(
        yscale="log", ylabel="Vocabulary rank (1 is best)", xlabel="Decoder layer (1-based)",
    )
    axes[1].invert_yaxis()
    marker_colors = ("tab:orange", "tab:cyan", "tab:brown")
    for ax in axes:
        ax.axvline(report["peak_layer"], color="tab:green", linestyle=":",
                   label=f"Target peak: L{report['peak_layer']}")
        for index, layer in enumerate(marked_layers):
            ax.axvline(layer, color=marker_colors[index % len(marker_colors)], linestyle="--",
                       label=f"Selected layer: L{layer}")
        if report["first_loss_layer"] is not None:
            ax.axvline(report["first_loss_layer"], color="tab:red", linestyle=":",
                       label=f"First top-1 loss: L{report['first_loss_layer']}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")
    axes[1].set_xticks(sorted({1, len(layers), *range(5, len(layers), 5), *marked_layers}))
    figure.suptitle(
        f"Logit lens at last prompt token\n"
        f"Reference: {target['answer'][:60]!r}; first token: {target['text']!r} "
        f"(id {target['token_id']})",
        fontsize=11,
    )
    return figure
