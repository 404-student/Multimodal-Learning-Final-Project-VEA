#!/usr/bin/env python3
"""Const control: select knockout layers separately for every question.

    python scripts/run_per_sample_knockout_qa.py --model qwen2.5-vl-7b \
        --datasets textvqa docvqa sroie infographicsvqa \
        --data-root ~/datasets/vea_eval --greedy

No --profile is needed. The existing profiler uses this question's ground-truth
answer and evidence boxes, then the existing const pipeline answers normally.
Model parameters stay frozen. Knockout outputs are used only for selection;
later decoder layers always receive clean block outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vea.cli import (
    RESULTS_ROOT,
    add_data_args,
    add_model_args,
    add_vea_args,
    progress,
    resolve_dtype,
    vea_config_from_args,
    write_rows,
)
from vea.config import PROMPTS, GenerationConfig
from vea.contrastive_qa import ContrastiveConfig
from vea.data import load_samples
from vea.knockout_profiling import select_layers
from vea.per_sample_knockout_qa import evaluate_per_sample_contrastive_sample


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_model_args(parser)
    add_data_args(parser)
    add_vea_args(parser)
    parser.add_argument(
        "--score-metric", choices=("logit", "logprob"), default="logit",
        help="same keep-minus-knockout ranking as profile_knockout_layers.py",
    )
    parser.add_argument("--max-new-tokens", type=int, default=GenerationConfig().max_new_tokens)
    parser.add_argument("--contrastive-alpha", type=float, default=3.0)
    parser.add_argument("--contrastive-beta", type=float, default=0.1)
    parser.add_argument(
        "--attention-threshold", type=float, default=None,
        help="keep attention strictly below this raw value; default: image mean",
    )
    parser.add_argument("--seed", type=int, default=GenerationConfig().seed)
    parser.add_argument("--greedy", action="store_true", help="argmax instead of const sampling")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_new_tokens <= 0 or args.max_pixels <= 0:
        parser.error("--max-new-tokens and --max-pixels must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    try:
        select_layers([0.0], args.layer_top_fraction)
        contrastive = ContrastiveConfig(
            alpha=args.contrastive_alpha, beta=args.contrastive_beta,
            attention_threshold=args.attention_threshold,
        )
    except ValueError as error:
        parser.error(str(error))

    from vea.models import load_model

    config = vea_config_from_args(args)
    generation = GenerationConfig(
        max_new_tokens=args.max_new_tokens, seed=args.seed, do_sample=not args.greedy,
    )
    loaded = load_model(
        args.model, device=args.device, dtype=resolve_dtype(args.dtype),
        eager_attention=True, vea_config=config,
    )
    print("Per-question knockout selection: uses each question's reference and evidence boxes")
    output_dir = Path(args.output_dir or RESULTS_ROOT / "qa_knockout_cd_per_sample")
    for dataset in args.datasets:
        samples = load_samples(dataset, root=args.data_root, limit=args.limit)
        rows = []
        counts = Counter(dict.fromkeys(range(loaded.n_layers), 0))
        for sample in progress(samples, description=dataset, total=len(samples)):
            row = evaluate_per_sample_contrastive_sample(
                sample, loaded, vea_config=config, config=contrastive,
                generation=generation, score_metric=args.score_metric,
            )
            rows.append(row)
            counts.update(json.loads(row["attention_layers"]))

        path = write_rows(rows, output_dir / f"{loaded.spec.name}__{dataset}.csv")
        print(f"wrote {path}")
        methods = {}
        if rows:
            methods["contrastive"] = {
                "n_samples": len(rows),
                "n_em_correct": sum(float(row["em"]) == 1.0 for row in rows),
                "em_percent": 100 * sum(float(row["em"]) for row in rows) / len(rows),
                "f1_percent": 100 * sum(float(row["f1"]) for row in rows) / len(rows),
            }
            scores = methods["contrastive"]
            print(f"contrastive: EM={scores['em_percent']:.2f}, F1={scores['f1_percent']:.2f}")
        summary = {
            "model": loaded.spec.name, "dataset": dataset, "n_samples": len(samples),
            "methods": methods, "prompt": PROMPTS["qa"],
            "max_pixels": config.max_pixels, "max_new_tokens": generation.max_new_tokens,
            "dtype": args.dtype,
            "layer_selection": {
                "mode": "per_sample", "score_metric": args.score_metric,
                "layer_top_fraction": config.layer_top_fraction,
                "overlap_rule": config.overlap_rule,
                "uses_ground_truth_answers": True, "uses_ground_truth_boxes": True,
                "target_policy": "first token of first nonempty reference; strip; no special tokens",
                "knockout_propagated": False, "layer_numbering": "0-based",
                "layer_selection_counts": dict(sorted(counts.items())),
            },
            "decoding": {
                "alpha": contrastive.alpha, "beta": contrastive.beta,
                "seed": generation.seed, "sampling": generation.do_sample,
                "attention_threshold": contrastive.attention_threshold,
                "attention_threshold_rule": (
                    "image_mean" if contrastive.attention_threshold is None else "fixed"
                ),
                "mask_recomputed_per_token": False,
                "mask_location": "merged visual embeddings before text decoder",
                "candidate_filter": "p_clean >= beta * max(p_clean)",
                "logits_processors": "only contrastive combination and candidate filter",
            },
            "metric_note": "EM uses the existing qa_metrics containment metric.",
        }
        summary_path = output_dir / f"{loaded.spec.name}__{dataset}__summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
