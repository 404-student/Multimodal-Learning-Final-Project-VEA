"""Logit-lens readout, next-token statistics, and durable curve figures."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


class LensTokenizer:
    words = {0: "other", 1: "I", 2: "Citi", 3: "."}

    def __call__(self, text, add_special_tokens=True):
        ids = [2, 3] if text == "Citi" else []
        return {"input_ids": ([0] if add_special_tokens else []) + ids}

    def decode(self, ids, **kwargs):
        return "".join(self.words[int(token)] for token in ids)


def example_report(n_layers=3):
    from vea.logit_lens import summarize_logit_lens

    probabilities = [[0.1, 0.6, 0.2, 0.1], [0.1, 0.2, 0.6, 0.1], [0.1, 0.7, 0.1, 0.1]]
    probabilities += [probabilities[-1]] * (n_layers - len(probabilities))
    return summarize_logit_lens(
        np.log(probabilities), LensTokenizer(), ["", "Citi"],
    )


def test_readout_skips_embeddings_uses_last_position_and_normalizes_final_state_once():
    from vea.logit_lens import iter_layer_readouts

    states = (
        np.full((1, 2, 2), 999.0),
        np.array([[[100, 100], [1, 2]]]),
        np.array([[[100, 100], [4, 5]]]),  # Already passed through the final norm.
    )
    readouts = list(iter_layer_readouts(
        states, norm=lambda state: state * [2, 3], head=lambda state: state @ np.eye(2),
    ))
    assert len(readouts) == 2
    np.testing.assert_array_equal(readouts[0], [[[2, 6]]])
    np.testing.assert_array_equal(readouts[1], [[[4, 5]]])


def test_report_measures_reference_token_instead_of_retokenizing_generated_answer():
    report = example_report()
    assert report["target"] == {"answer": "Citi", "answer_index": 1, "token_id": 2, "text": "Citi"}
    assert [row["target_probability"] for row in report["layers"]] == pytest.approx([0.2, 0.6, 0.1])
    assert [row["target_rank"] for row in report["layers"]] == [2, 1, 2]
    assert [row["top1_token_id"] for row in report["layers"]] == [1, 2, 1]
    assert report["peak_layer"] == 2
    assert report["first_top1_layer"] == 2
    assert report["first_gain_layer"] == 2
    assert report["first_loss_layer"] == 3
    assert report["top1_transitions"] == [
        {"layer": 2, "change": "gain"}, {"layer": 3, "change": "loss"},
    ]


def test_probabilities_are_stable_under_large_logit_offsets():
    from vea.logit_lens import summarize_logit_lens

    report = summarize_logit_lens(
        np.log([[0.1, 0.6, 0.2, 0.1]]) + 10000, LensTokenizer(), ["Citi"],
    )
    assert report["layers"][0]["target_probability"] == pytest.approx(0.2)
    assert report["first_top1_layer"] is None
    assert report["first_loss_layer"] is None


def test_empty_reference_is_reported_as_invalid_instead_of_using_a_bos_token():
    from vea.logit_lens import summarize_logit_lens

    with pytest.raises(ValueError, match="reference"):
        summarize_logit_lens(np.zeros((3, 4)), LensTokenizer(), [""])


def test_final_readout_check_catches_incorrect_normalization_or_head():
    from vea.logit_lens import validate_final_readout

    result = validate_final_readout(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert result["passed"] is True
    assert result["max_abs_error"] == 0.0
    with pytest.raises(RuntimeError, match="final-layer"):
        validate_final_readout(np.array([2.0, 6.0]), np.array([1.0, 2.0]))


def test_probability_and_rank_curves_are_saved_on_the_same_layer_axis(tmp_path):
    from vea.logit_lens import plot_logit_lens

    figure = plot_logit_lens(example_report(n_layers=28), marked_layers=[19, 22, 23])
    try:
        assert len(figure.axes) == 2
        np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), [0.2, 0.6] + [0.1] * 26)
        np.testing.assert_array_equal(figure.axes[1].lines[0].get_ydata(), [2, 1] + [2] * 26)
        for ax in figure.axes:
            labels = {line.get_label(): line for line in ax.lines}
            colors = []
            for layer in (19, 22, 23):
                marker = labels[f"Selected layer: L{layer}"]
                np.testing.assert_array_equal(marker.get_xdata(), [layer, layer])
                assert marker.get_linestyle() == "--"
                colors.append(marker.get_color())
            assert len(set(colors)) == 3
            assert not any(label.startswith("Max image AP") for label in labels)
        assert figure.axes[1].yaxis_inverted()
        figure.savefig(tmp_path / "logit-lens.png", dpi=100)
        assert (tmp_path / "logit-lens.png").stat().st_size > 1000
    finally:
        figure.clear()


def test_probe_reuses_one_forward_for_attention_and_hidden_states():
    import torch

    if not hasattr(torch, "Tensor"):
        pytest.skip("PyTorch is not installed")
    from vea.logit_lens import extract_prompt_diagnostics

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace()
            self.model = SimpleNamespace(language_model=SimpleNamespace(norm=lambda x: x * 2))
            self.lm_head = torch.nn.Linear(2, 4, bias=False)
            self.lm_head.weight.data.copy_(torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 0.]]))
            self.calls = 0

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, logits_to_keep=0, **kwargs):
            self.calls += 1
            assert kwargs["output_hidden_states"] and kwargs["output_attentions"]
            assert kwargs["use_cache"] is False
            assert logits_to_keep == 1
            hidden = torch.tensor([[[9., 9.], [1., 2.]]])
            final = hidden * 2
            return SimpleNamespace(
                hidden_states=(torch.zeros_like(hidden), hidden, final),
                attentions=(torch.full((1, 1, 2, 2), 0.5),) * 2,
                logits=self.lm_head(final[:, -1:]),
            )

    model = Model()
    attention, report = extract_prompt_diagnostics(
        model, LensTokenizer(), {"input_ids": torch.tensor([[0, 1]])}, ["Citi"],
    )
    assert model.calls == 1
    np.testing.assert_array_equal(attention, np.full((2, 2), 0.5))
    assert report["final_readout_check"]["passed"]
    assert report["n_layers"] == 2
    assert report["layers"][0]["target_probability"] == pytest.approx(
        report["layers"][1]["target_probability"]
    )
