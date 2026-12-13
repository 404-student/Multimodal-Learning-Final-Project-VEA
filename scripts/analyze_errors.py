#!/usr/bin/env python3
"""Evaluate run_qa's Base method and save attention and logit-lens figures.

    python scripts/analyze_errors.py --model qwen2.5-vl-7b --datasets textvqa --limit 5

    python scripts/analyze_errors.py --model qwen2.5-vl-7b \
        --datasets textvqa docvqa sroie infographicsvqa \
        --data-root ~/datasets/vea_eval --device cuda:0

Uses the same QA prompt, original image, decoding defaults, and scoring as Base
in run_qa.py. Eager attention matches run_qa's default joint Base/Inst/Vea run.
Correct/incorrect classification uses the shared qa_metrics EM (substring inclusion).
Use --limit N to process the first N samples of each selected dataset; omitting
it processes every sample. Both correct and incorrect samples get a bundle.
Each attention figure has four panels: the image and decoder layers 19, 22, 23
(1-based). The same three layers are marked on the logit-lens curves.
Logit lens also plots the first reference token's probability and vocabulary
rank across all decoder layers, at the same last-prompt-token position.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vea.cli import RESULTS_ROOT, add_data_args, add_model_args, progress, resolve_dtype
from vea.config import PROMPTS, GenerationConfig, VeaConfig, resolve_model
from vea.data import load_samples
from vea.error_analysis import DEFAULT_ATTENTION_LAYERS, DEFAULT_MAX_NEW_TOKENS, analyze_dataset
from vea.models import load_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_model_args(parser)
    add_data_args(parser)
    parser.add_argument(
        "--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
        help=f"answer generation budget, shared with run_qa (default: {DEFAULT_MAX_NEW_TOKENS})",
    )
    parser.add_argument(
        "--max-pixels", type=int, default=VeaConfig().max_pixels,
        help="cap on processor input resolution (default: 262144)",
    )
    parser.add_argument(
        "--no-logit-lens", action="store_true",
        help="disable the default logit-lens curves and collect only attention diagnostics",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("max_new_tokens", "max_pixels", "limit"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if len(args.datasets) != len(set(args.datasets)):
        parser.error("--datasets must not contain duplicates")

    output_dir = Path(args.output_dir or RESULTS_ROOT / "error_analysis")
    run_dir = output_dir / resolve_model(args.model).name
    if run_dir.exists() and any(run_dir.iterdir()):
        parser.error(f"output directory is not empty: {run_dir}; use a new --output-dir")
    datasets = {
        name: load_samples(name, root=args.data_root, limit=args.limit) for name in args.datasets
    }
    generation = GenerationConfig(max_new_tokens=args.max_new_tokens)
    loaded = load_model(
        args.model, device=args.device, dtype=resolve_dtype(args.dtype),
        # run_qa's default Base/Inst/Vea experiment shares an eager model.
        eager_attention=True, vea_config=VeaConfig(max_pixels=args.max_pixels),
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "model": loaded.spec.name,
        "model_id": loaded.spec.hf_id,
        "device": str(loaded.device),
        "dtype": args.dtype,
        "data_root": str(args.data_root.resolve()),
        "datasets": args.datasets,
        "limit_per_dataset": args.limit,
        "method": "base",
        "reference_run": "run_qa.py --methods base inst vea (Base results)",
        "qa_prompt_template": PROMPTS["qa"],
        "generation": asdict(generation),
        "max_pixels": args.max_pixels,
        "attention_implementation": "eager",
        "export_samples": "all",
        "attention_visualization": {
            "module": "vea.viz",
            "normalization": "per_layer_min_max",
            "color_scale": "per_layer_relative",
            "colormap": "coolwarm",
            "layer_selection": "fixed_layers",
            "displayed_layers": list(DEFAULT_ATTENTION_LAYERS),
            "layer_numbering": "1-based",
            "image_ap_definition": "image_attention_mass / sum of image_attention_mass "
                                   "over all layers",
            "source": "last_prompt_token",
        },
        "logit_lens": {
            "enabled": not args.no_logit_lens,
            "source": "last_prompt_token",
            "target": "first token of the first nonempty reference answer",
            "target_tokenization": "strip; add_special_tokens=False",
            "readout": "final norm + output head; final hidden state already normalized",
            "final_readout_self_check": True,
            "plots": ["target_probability", "target_rank", "final_top1_probability"],
            "marked_layers": list(DEFAULT_ATTENTION_LAYERS),
        },
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    summaries = {}
    for name, samples in datasets.items():
        print(f"\n{name}: {len(samples)} samples (run_qa Base + diagnostics)")
        summaries[name] = analyze_dataset(
            loaded, progress(samples, description=name, total=len(samples)),
            run_dir / name, generation=generation,
            include_logit_lens=not args.no_logit_lens,
        )
        summary = summaries[name]
        print(
            f"correct={summary['n_correct']}/{summary['n_samples']}, "
            f"incorrect={summary['n_incorrect']}, "
            f"EM={summary['accuracy_percent']:.2f}%, F1={summary['f1_percent']:.2f}%"
        )
        print(f"wrote {run_dir / name}")

    total = sum(summary["n_samples"] for summary in summaries.values())
    correct = sum(summary["n_correct"] for summary in summaries.values())
    nonempty = [summary for summary in summaries.values() if summary["n_samples"]]
    combined = {
        "datasets": summaries,
        "overall": {
            "n_samples": total,
            "n_correct": correct,
            "n_incorrect": total - correct,
            "accuracy_percent": 100 * correct / total if total else 0.0,
            "f1_percent": (
                sum(s["f1_percent"] * s["n_samples"] for s in nonempty) / total if total else 0.0
            ),
        },
        "mean_over_datasets": {
            metric: sum(s[metric] for s in nonempty) / len(nonempty) if nonempty else 0.0
            for metric in ("accuracy_percent", "f1_percent")
        },
    }
    (run_dir / "summary.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nSummary: {run_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
