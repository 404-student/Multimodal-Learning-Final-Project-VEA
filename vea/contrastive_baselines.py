"""VCD and ICD input disturbances with the existing contrastive QA settings.

VCD follows the official sigmoid diffusion schedule on processor pixel values:
https://github.com/DAMO-NLP-SG/VCD/blob/master/vcd_utils/vcd_add_noise.py
ICD prepends Appendix A's N2 role only to the biased branch's current QA prompt:
https://arxiv.org/html/2403.18715v2

Both use the repository's shared decoder and metrics; no attribution or profile
is needed. On Qwen, ICD acts on the language-model instruction, not a Q-Former.
"""

from __future__ import annotations

import torch

from vea.config import PROMPTS, GenerationConfig
from vea.contrastive_qa import ContrastiveConfig, generate_paired_contrastive_answer

DEFAULT_VCD_NOISE_STEP = 500
DEFAULT_ICD_PREFIX = (
    "You are a confused object detector to provide a fuzzy overview or impression of the image."
)

__all__ = [
    "DEFAULT_VCD_NOISE_STEP", "DEFAULT_ICD_PREFIX", "add_diffusion_noise",
    "icd_prompt_template", "evaluate_cd_baseline_sample", "validate_noise_step",
]


def validate_noise_step(noise_step):
    if isinstance(noise_step, bool) or not isinstance(noise_step, int) or not 0 <= noise_step < 1000:
        raise ValueError("VCD noise step must be an integer in [0, 999]")


def add_diffusion_noise(pixel_values, noise_step=DEFAULT_VCD_NOISE_STEP, *, generator=None):
    """Apply the official 1000-step sigmoid schedule without clipping/reprocessing.

    Pixel tensors may be ordinary BCHW images or Qwen's packed visual patches.
    The intervention is on pixels before the visual encoder, not embeddings.
    """
    validate_noise_step(noise_step)
    if not torch.is_tensor(pixel_values) or not pixel_values.is_floating_point() or not pixel_values.numel():
        raise ValueError("VCD requires nonempty floating-point processor pixel_values")
    betas = torch.sigmoid(torch.linspace(-6, 6, 1000, dtype=torch.float32, device="cpu"))
    betas = betas * (0.005 - 0.00001) + 0.00001
    alpha_bar = (1 - betas).cumprod(0)[noise_step]
    clean_scale = alpha_bar.sqrt().to(device=pixel_values.device, dtype=pixel_values.dtype)
    noise_scale = (1 - alpha_bar).sqrt().to(device=pixel_values.device, dtype=pixel_values.dtype)
    noise = torch.randn(
        pixel_values.shape, device=pixel_values.device, dtype=pixel_values.dtype, generator=generator,
    )
    return clean_scale * pixel_values + noise_scale * noise


def icd_prompt_template(prefix=DEFAULT_ICD_PREFIX):
    """Keep the normal QA prompt and prepend a literal role instruction."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("ICD prefix must be nonempty")
    literal = prefix.strip().replace("{", "{{").replace("}", "}}")
    return literal + "\n" + PROMPTS["qa"]


def evaluate_cd_baseline_sample(
    sample, qa_model, method, *, config=None, generation=None,
    noise_step=DEFAULT_VCD_NOISE_STEP, icd_prefix=DEFAULT_ICD_PREFIX,
) -> dict:
    """Answer with VCD or ICD, sharing settings and scoring with const.

    Noise and answer sampling use independent local generators. The per-sample
    noise seed makes results independent of method order and dataset limits.
    Ground-truth references enter only the final metric calculation.
    """
    from vea.metrics import score_answer
    from vea.models import build_inputs

    if method not in ("vcd", "icd"):
        raise ValueError(f"unknown contrastive baseline: {method}")
    config = config or ContrastiveConfig()
    generation = generation or GenerationConfig(do_sample=True)
    image = sample.load_image()
    clean = build_inputs(qa_model.processor, image, sample.question, PROMPTS["qa"])
    biased_prompt = PROMPTS["qa"]
    details = {"vcd_noise_step": "", "vcd_noise_seed": "", "icd_prefix": ""}
    if method == "vcd":
        if "pixel_values" not in clean:
            raise NotImplementedError("VCD requires a processor exposing pixel_values")
        biased = dict(clean)
        noise_seed = (generation.seed + sample.sample_id) % (2**64)
        generator = torch.Generator(device=clean["pixel_values"].device).manual_seed(noise_seed)
        biased["pixel_values"] = add_diffusion_noise(
            clean["pixel_values"], noise_step, generator=generator,
        )
        details.update(vcd_noise_step=noise_step, vcd_noise_seed=noise_seed)
    else:
        biased_prompt = icd_prompt_template(icd_prefix)
        biased = build_inputs(qa_model.processor, image, sample.question, biased_prompt)
        details["icd_prefix"] = icd_prefix.strip()

    clean, biased = [
        {key: value.to(qa_model.device) if torch.is_tensor(value) else value
         for key, value in branch.items()}
        for branch in (clean, biased)
    ]
    prediction, n_tokens = generate_paired_contrastive_answer(
        qa_model.model, qa_model.processor, clean, biased, config=config, generation=generation,
    )
    return {
        "sample_id": sample.sample_id, "dataset": sample.dataset, "model": qa_model.spec.name,
        "method": method, "image_path": sample.image_path.name,
        "question": sample.question, "true_answer": sample.answers[0] if sample.answers else "",
        "model_answer": prediction, "n_ans_tokens": n_tokens,
        "contrastive_alpha": config.alpha, "contrastive_beta": config.beta,
        "sampling": generation.do_sample, "seed": generation.seed,
        "qa_prompt": PROMPTS["qa"].format(question=sample.question),
        "biased_qa_prompt": biased_prompt.format(question=sample.question),
        "clean_prompt_tokens": int(clean["input_ids"].shape[1]),
        "biased_prompt_tokens": int(biased["input_ids"].shape[1]),
        **details, **score_answer(sample.answers, prediction),
    }
