#!/usr/bin/env python3
"""Attention-biased contrastive QA using a knockout-selected layer profile.

    python scripts/run_knockout_qa.py --model qwen2.5-vl-7b \
        --datasets textvqa docvqa sroie infographicsvqa \
        --data-root ~/datasets/vea_eval \
        --profile results/profiles_knockout/qwen2.5-vl-7b.json \
        --contrastive-alpha 3 --contrastive-beta 0.1

The default method is contrastive: original visual input versus visual features
strictly below mean attention. --methods base contrastive adds an ordinary QA
comparison. Original VEA methods are still available explicitly.

    # VCD and ICD controls do not require attention attribution or a profile:
    python scripts/run_knockout_qa.py --model qwen2.5-vl-7b \
        --methods vcd icd --datasets textvqa --greedy
"""

from __future__ import annotations

import argparse
import json
import sys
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
from vea.config import METHODS, PROMPTS, GenerationConfig, resolve_method, resolve_model
from vea.contrastive_qa import ContrastiveConfig
from vea.contrastive_baselines import (
    DEFAULT_ICD_PREFIX,
    DEFAULT_VCD_NOISE_STEP,
    evaluate_cd_baseline_sample,
    icd_prompt_template,
    validate_noise_step,
)
from vea.data import load_samples
from vea.knockout_profiling import load_knockout_profile


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_model_args(parser)
    add_data_args(parser)
    add_vea_args(parser)
    parser.add_argument(
        "--profile", type=Path, default=None,
        help="knockout layer profile; required for contrastive/VEA, not for VCD/ICD",
    )
    parser.add_argument(
        "--methods", nargs="+", default=["contrastive"],
        choices=sorted([*METHODS, "contrastive", "vcd", "icd"]),
        help="default: contrastive; add base or the original VEA methods for comparisons",
    )
    parser.add_argument(
        "--attribution-model", default=None, help="optional delegate for attribution",
    )
    parser.add_argument("--max-new-tokens", type=int, default=GenerationConfig().max_new_tokens)
    parser.add_argument(
        "--contrastive-alpha", type=float, default=3.0,
        help="contrastive coefficient (separate from VEA's brightness --alpha)",
    )
    parser.add_argument("--contrastive-beta", type=float, default=0.1,
                        help="minimum original probability relative to the most likely token")
    parser.add_argument(
        "--attention-threshold", type=float, default=None,
        help="keep raw image-token attention strictly below this value; default: image mean",
    )
    parser.add_argument("--seed", type=int, default=GenerationConfig().seed)
    parser.add_argument(
        "--vcd-noise-step", type=int, default=DEFAULT_VCD_NOISE_STEP,
        help="VCD diffusion step index in [0, 999] (default: 500)",
    )
    parser.add_argument(
        "--icd-prefix", default=DEFAULT_ICD_PREFIX,
        help="role prepended only to ICD's biased branch QA prompt",
    )
    parser.add_argument("--greedy", action="store_true",
                        help="take argmax instead of sampling for the contrastive method")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_new_tokens <= 0 or args.max_pixels <= 0:
        parser.error("--max-new-tokens and --max-pixels must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    try:
        contrastive = ContrastiveConfig(
            alpha=args.contrastive_alpha, beta=args.contrastive_beta,
            attention_threshold=args.attention_threshold,
        )
        if "vcd" in args.methods:
            validate_noise_step(args.vcd_noise_step)
        if "icd" in args.methods:
            icd_prompt_template(args.icd_prefix)
    except ValueError as error:
        parser.error(str(error))
    attribution_name = args.attribution_model or args.model
    has_contrastive = "contrastive" in args.methods
    has_cd = any(name in ("contrastive", "vcd", "icd") for name in args.methods)
    methods = {
        name: resolve_method(name) for name in args.methods
        if name not in ("contrastive", "vcd", "icd")
    }
    needs_attribution = has_contrastive or any(method.augment for method in methods.values())
    if needs_attribution and args.profile is None:
        parser.error("--profile is required for contrastive or VEA methods")
    profile = load_knockout_profile(args.profile) if args.profile is not None else None
    delegated = resolve_model(attribution_name).name != resolve_model(args.model).name
    if has_contrastive and delegated:
        parser.error("contrastive QA requires --attribution-model to be the answering model")
    if needs_attribution and profile.model != resolve_model(attribution_name).name:
        parser.error(
            f"profile model {profile.model} does not match attribution model {attribution_name}"
        )

    from vea.models import load_model
    from vea.pipeline import Attributor, evaluate_sample
    from vea.contrastive_qa import evaluate_contrastive_sample

    config = vea_config_from_args(args)
    dtype = resolve_dtype(args.dtype)
    generation = GenerationConfig(max_new_tokens=args.max_new_tokens, seed=args.seed)
    contrastive_generation = GenerationConfig(
        max_new_tokens=args.max_new_tokens, seed=args.seed, do_sample=not args.greedy,
    )
    qa_model = load_model(
        args.model, device=args.device, dtype=dtype,
        eager_attention=has_cd or (needs_attribution and not delegated), vea_config=config,
    )
    attributor = None
    if needs_attribution:
        attribution_model = (
            load_model(attribution_name, device=args.device, dtype=dtype,
                       eager_attention=True, vea_config=config) if delegated else qa_model
        )
        if attribution_model.n_layers != profile.n_layers:
            raise ValueError("profile layer count does not match the loaded attribution model")
        attributor = Attributor(attribution_model, layers=profile.layers, config=config)
        print(f"Attribution: {profile.model}, knockout-selected layers={profile.layers}")
    output_dir = Path(args.output_dir or RESULTS_ROOT / "qa_knockout_cd")
    for dataset in args.datasets:
        samples = load_samples(dataset, root=args.data_root, limit=args.limit)
        rows = []
        for sample in progress(samples, description=dataset, total=len(samples)):
            attribution = attributor.attend(sample, PROMPTS["qa"]) if needs_attribution else None
            for name in args.methods:
                if name == "contrastive":
                    row = evaluate_contrastive_sample(
                        sample, qa_model, attributor, config=contrastive,
                        generation=contrastive_generation, attribution=attribution,
                    )
                elif name in ("vcd", "icd"):
                    row = evaluate_cd_baseline_sample(
                        sample, qa_model, name, config=contrastive,
                        generation=contrastive_generation, noise_step=args.vcd_noise_step,
                        icd_prefix=args.icd_prefix,
                    )
                else:
                    row = evaluate_sample(
                        sample, methods[name], qa_model, attributor, PROMPTS,
                        generation=generation, attribution=attribution,
                    )
                rows.append(row)
        path = write_rows(rows, output_dir / f"{qa_model.spec.name}__{dataset}.csv")
        print(f"wrote {path}")
        summary = {}
        if rows:
            import pandas as pd

            print(pd.DataFrame(rows).groupby("method")[["em", "f1"]].mean().mul(100).round(2)
                  .reindex(args.methods).to_string())
            for name in dict.fromkeys(args.methods):
                selected = [row for row in rows if row["method"] == name]
                summary[name] = {
                    "n_samples": len(selected),
                    "n_em_correct": sum(float(row["em"]) == 1.0 for row in selected),
                    "em_percent": 100 * sum(float(row["em"]) for row in selected) / len(selected),
                    "f1_percent": 100 * sum(float(row["f1"]) for row in selected) / len(selected),
                }
        summary_path = output_dir / f"{qa_model.spec.name}__{dataset}__summary.json"
        summary_path.write_text(json.dumps({
            "model": qa_model.spec.name, "dataset": dataset, "n_samples": len(samples),
            "profile": str(args.profile) if args.profile is not None else None,
            "layers": profile.layers if profile is not None else None, "methods": summary,
            "prompt": PROMPTS["qa"], "max_pixels": config.max_pixels,
            "max_new_tokens": generation.max_new_tokens, "dtype": args.dtype,
            "decoding": {
                "alpha": contrastive.alpha, "beta": contrastive.beta, "seed": args.seed,
                "sampling": contrastive_generation.do_sample,
                "attention_threshold": contrastive.attention_threshold,
                "attention_threshold_rule": (
                    "image_mean" if contrastive.attention_threshold is None else "fixed"
                ),
                "mask_recomputed_per_token": False,
                "mask_location": "merged visual embeddings before text decoder",
                "mask_applies_to": ["contrastive"] if has_contrastive else [],
                "candidate_filter": "p_clean >= beta * max(p_clean)",
                "logits_processors": "only contrastive combination and candidate filter",
                "attention_threshold_applies_to": "contrastive",
                "vcd_noise_step": args.vcd_noise_step,
                "vcd_noise_schedule": "1000-step sigmoid, beta from 1e-5 to 0.005",
                "vcd_noise_location": "processor pixel_values, before visual encoder",
                "vcd_noise_seed_rule": "(seed + sample_id) % 2**64; separate from sampling",
                "icd_prefix": args.icd_prefix.strip(),
                "icd_prefix_location": "biased QA prompt only",
            },
            "metric_note": "EM uses the existing qa_metrics containment metric.",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
