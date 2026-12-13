"""Training-free QA with an image caption generated before the question is asked."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from vea.config import PROMPTS, GenerationConfig
from vea.data import VQASample
from vea.metrics import score_answer
from vea.models import LoadedModel, build_inputs, generate_answer

__all__ = [
    "DEFAULT_CAPTION_PROMPT",
    "DEFAULT_CAPTION_MAX_NEW_TOKENS",
    "CaptionQAResult",
    "caption_and_answer",
    "evaluate_caption_sample",
]

DEFAULT_CAPTION_PROMPT = "Describe the visible content of the image objectively and in detail, including the main objects, scene, layout, and spatial relationships. If the image contains a document, receipt, table, or infographic, include clearly legible text, numbers, titles, field names and their corresponding values, and chart labels and numerical relationships. Preserve the original wording and numerical values without translating or paraphrasing them. Only report information that can be confirmed from the image. State when content is illegible instead of guessing or filling in missing details. Output only the image description."
DEFAULT_CAPTION_MAX_NEW_TOKENS = 256


@dataclass(frozen=True)
class CaptionQAResult:
    """The caption, final answer, and decoding details for one image-question pair."""

    caption: str
    answer: str
    qa_prompt: str
    n_caption_tokens: int
    n_ans_tokens: int


def _generate(
    loaded: LoadedModel,
    image: Image.Image,
    text: str,
    generation: GenerationConfig,
) -> tuple[str, int]:
    # Pass the completed text as a value so braces inside a generated caption
    # are never interpreted as prompt-template placeholders.
    inputs = build_inputs(loaded.processor, image, text, "{question}")
    return generate_answer(
        loaded.model, loaded.processor, inputs.to(loaded.device), generation
    )


def caption_and_answer(
    loaded: LoadedModel,
    image: Image.Image,
    question: str,
    *,
    caption_prompt: str = DEFAULT_CAPTION_PROMPT,
    caption_generation: GenerationConfig | None = None,
    generation: GenerationConfig | None = None,
) -> CaptionQAResult:
    """Describe the image, then answer using the same image and its caption.

    Both stages use the same loaded model in independent chat requests. The
    caption request sees only the image and ``caption_prompt``. The question is
    introduced in the second request, after the generated caption. QA uses the
    repository's usual answer instruction and leaves the image unchanged.
    """
    caption_generation = caption_generation or GenerationConfig(
        max_new_tokens=DEFAULT_CAPTION_MAX_NEW_TOKENS
    )
    generation = generation or GenerationConfig()

    caption, n_caption_tokens = _generate(
        loaded, image, caption_prompt, caption_generation
    )
    qa_prompt = f"Image caption: {caption}\n\n{PROMPTS['qa'].format(question=question)}"
    prediction, n_ans_tokens = _generate(loaded, image, qa_prompt, generation)

    return CaptionQAResult(
        caption=caption,
        answer=prediction,
        qa_prompt=qa_prompt,
        n_caption_tokens=n_caption_tokens,
        n_ans_tokens=n_ans_tokens,
    )


def evaluate_caption_sample(
    sample: VQASample,
    loaded: LoadedModel,
    *,
    caption_prompt: str = DEFAULT_CAPTION_PROMPT,
    caption_generation: GenerationConfig | None = None,
    generation: GenerationConfig | None = None,
) -> dict:
    """Run caption-assisted QA and return a row compatible with QA result CSVs.

    Reference answers are used only for scoring after both generation stages.
    Evidence boxes are not needed.
    """
    result = caption_and_answer(
        loaded,
        sample.load_image(),
        sample.question,
        caption_prompt=caption_prompt,
        caption_generation=caption_generation,
        generation=generation,
    )
    return {
        "sample_id": sample.sample_id,
        "dataset": sample.dataset,
        "model": loaded.spec.name,
        "method": "caption-qa",
        "image_path": sample.image_path.name,
        "question": sample.question,
        "true_answer": sample.answers[0],
        "caption_prompt": caption_prompt,
        "caption": result.caption,
        "qa_prompt": result.qa_prompt,
        "model_answer": result.answer,
        "n_caption_tokens": result.n_caption_tokens,
        "n_ans_tokens": result.n_ans_tokens,
        **score_answer(sample.answers, result.answer),
    }
