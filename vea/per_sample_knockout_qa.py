"""The existing const decoder with a fresh knockout profile for every question.

Selection deliberately uses this question's reference answer and evidence boxes.
This is an annotated control, not an annotation-free inference procedure.
"""

from __future__ import annotations

import json

from vea.contrastive_qa import evaluate_contrastive_sample
from vea.knockout_profiling import profile_knockout_layers
from vea.pipeline import Attributor

__all__ = ["evaluate_per_sample_contrastive_sample"]


def evaluate_per_sample_contrastive_sample(
    sample, loaded, *, vea_config=None, config=None, generation=None, score_metric="logit",
) -> dict:
    """Profile one question, then run the unchanged attention mask and decoder.

    A singleton diagnostic set gives the same paired intervention, readout, and
    signed ranking as offline profiling. The existing profiler always forwards
    clean block outputs. No global profile or another question's layers is used.

    An unusable sample raises with its identity, rather than silently changing
    the algorithm or the evaluation set. Additional CSV fields record the target
    and layer scores; ordinary const result fields are preserved.
    """
    from vea.config import PROMPTS, VeaConfig

    vea_config = vea_config or VeaConfig()
    try:
        profile = profile_knockout_layers(
            loaded, [sample], config=vea_config, score_metric=score_metric,
        )
    except ValueError as error:
        raise ValueError(
            f"Per-sample layer selection failed for {sample.dataset} "
            f"sample_id={sample.sample_id}: {error}"
        ) from error

    attributor = Attributor(loaded, layers=profile.layers, config=vea_config)
    attribution = attributor.attend(sample, PROMPTS["qa"])
    row = evaluate_contrastive_sample(
        sample, loaded, attributor, config=config, generation=generation,
        attribution=attribution,
    )
    target = profile.sample_records[0]["target"]
    return {
        **row,
        "selection_mode": "per_sample",
        "selection_score_metric": profile.score_metric,
        "selection_uses_ground_truth": True,
        "selection_layer_top_fraction": vea_config.layer_top_fraction,
        "selection_target_answer": target["answer"],
        "selection_target_token_id": target["token_id"],
        "selection_target_token": target["text"],
        "selection_layer_scores": json.dumps(profile.layer_scores),
        "selection_layer_delta_logit": json.dumps(profile.layer_delta_logit),
        "selection_layer_delta_logprob": json.dumps(profile.layer_delta_logprob),
    }
