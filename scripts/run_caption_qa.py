#!/usr/bin/env python3
"""Generate an image caption, then answer a question with the image and caption.

    python scripts/run_caption_qa.py --model qwen2.5-vl-7b --datasets textvqa

    python scripts/run_caption_qa.py --model qwen2.5-vl-7b --datasets textvqa \
        --limit 5 --caption-max-new-tokens 256 --max-new-tokens 50

Uses one model for both stages, without layer profiling or image augmentation.
Writes captions, answers, prompts, token counts and QA metrics to CSV under
``results/caption_qa/`` by default.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vea.caption_qa import (
    DEFAULT_CAPTION_MAX_NEW_TOKENS,
    DEFAULT_CAPTION_PROMPT,
    evaluate_caption_sample,
)
from vea.cli import (
    RESULTS_ROOT,
    add_data_args,
    add_model_args,
    progress,
    resolve_dtype,
    write_rows,
)
from vea.config import GenerationConfig, VeaConfig
from vea.data import load_samples
from vea.models import load_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_model_args(parser)
    add_data_args(parser)
    parser.add_argument(
        "--caption-prompt", default=DEFAULT_CAPTION_PROMPT,
        help="instruction for the caption stage; the question is not included",
    )
    parser.add_argument(
        "--caption-max-new-tokens", type=int, default=DEFAULT_CAPTION_MAX_NEW_TOKENS,
        help="maximum number of tokens generated for the image caption (default: 256)",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=GenerationConfig().max_new_tokens,
        help="maximum number of tokens generated for the final answer (default: 50)",
    )
    parser.add_argument(
        "--max-pixels", type=int, default=VeaConfig().max_pixels,
        help="cap on processor input resolution, shared by both stages",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("caption_max_new_tokens", "max_new_tokens", "max_pixels", "limit"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not args.caption_prompt.strip():
        parser.error("--caption-prompt must not be empty")

    caption_generation = GenerationConfig(max_new_tokens=args.caption_max_new_tokens)
    generation = GenerationConfig(max_new_tokens=args.max_new_tokens)
    loaded = load_model(
        args.model,
        device=args.device,
        dtype=resolve_dtype(args.dtype),
        eager_attention=True,
        vea_config=VeaConfig(max_pixels=args.max_pixels),
    )

    output_dir = Path(args.output_dir or RESULTS_ROOT / "caption_qa")
    for dataset in args.datasets:
        samples = load_samples(dataset, root=args.data_root, limit=args.limit)
        print(f"\n{dataset}: {len(samples)} samples (caption -> answer)")
        if not samples:
            print("no samples; skipping")
            continue

        rows = []
        for sample in progress(samples, description=dataset, total=len(samples)):
            rows.append(
                evaluate_caption_sample(
                    sample,
                    loaded,
                    caption_prompt=args.caption_prompt,
                    caption_generation=caption_generation,
                    generation=generation,
                )
            )

        path = write_rows(rows, output_dir / f"{loaded.spec.name}__{dataset}.csv")
        print(f"wrote {path}")
        for metric in ("em", "f1"):
            mean = sum(row[metric] for row in rows) / len(rows)
            print(f"{metric.upper()}: {mean * 100:.2f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
