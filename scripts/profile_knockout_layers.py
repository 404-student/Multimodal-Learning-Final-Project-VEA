#!/usr/bin/env python3
"""Select VEA layers by layer-local logit-lens evidence knockout.

    python scripts/profile_knockout_layers.py --model qwen2.5-vl-7b \
        --datasets textvqa --data-root ~/datasets/vea_eval --limit 100

The normal block output always feeds the next layer. A separate local replay
removes evidence keys only for the final prompt query, in every attention head.
Rank layers by the mean reference-token readout difference: keep - knockout.
"""

from __future__ import annotations

import argparse
import math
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
)
from vea.config import resolve_model
from vea.data import load_samples
from vea.knockout_profiling import profile_knockout_layers, save_knockout_profile


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_model_args(parser)
    add_data_args(parser)
    add_vea_args(parser)
    parser.add_argument(
        "--score-metric", choices=("logit", "logprob"), default="logit",
        help="rank by mean keep-minus-knockout logit or log-probability (default: logit)",
    )
    parser.set_defaults(datasets=["textvqa"], limit=100)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(args.datasets) != 1:
        parser.error("profiling uses one diagnostic dataset; pass one --datasets value")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.max_pixels <= 0:
        parser.error("--max-pixels must be positive")
    if not math.isfinite(args.layer_top_fraction) or not 0 < args.layer_top_fraction <= 1:
        parser.error("--layer-top-fraction must be in (0, 1]")
    output_dir = Path(args.output_dir or RESULTS_ROOT / "profiles_knockout")
    name = resolve_model(args.model).name
    path = output_dir / f"{name}.json"
    if path.exists() or any(output_dir.glob(f"{name}__*")):
        parser.error(f"profile output already exists for {name}; use a new --output-dir")
    config = vea_config_from_args(args)
    samples = load_samples(args.datasets[0], root=args.data_root, limit=args.limit)
    if not samples:
        parser.error("the diagnostic dataset is empty")

    from vea.models import load_model

    loaded = load_model(
        args.model, device=args.device, dtype=resolve_dtype(args.dtype),
        eager_attention=True, vea_config=config,
    )
    print(f"Profiling {name} on {len(samples)} {args.datasets[0]} samples")
    print(f"Score: mean keep - knockout {args.score_metric}; later layers receive clean outputs")
    profile = profile_knockout_layers(
        loaded, progress(samples, description="knockout profiling", total=len(samples)),
        config=config, score_metric=args.score_metric,
    )
    profile.metadata.update(
        device=str(loaded.device), dtype=args.dtype, data_root=str(args.data_root.resolve()),
        limit_requested=args.limit,
    )
    save_knockout_profile(profile, path)
    print(
        f"\nUsable samples: {profile.n_samples}/{profile.n_requested}; "
        f"selected {len(profile.layers)}/{profile.n_layers} layers\n"
        f"0-based indices: {profile.layers}\n"
        f"1-based layer numbers: {[layer + 1 for layer in profile.layers]}\n"
        f"wrote {path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
