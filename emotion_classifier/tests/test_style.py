"""Expected-cost style choice (design doc 5.4 / 7.3)."""

import pytest

from speech import style


def test_cost_matrix_is_asymmetric():
    c = style.DEFAULT_COST
    assert c["calm"]["anxious"] == 5 and c["anxious"]["calm"] == 1 and c["curious"]["curious"] == 0


def test_design_doc_numbers():
    """fusion_demo.py output in the design doc, section 5.4."""
    text_only = {"anxious": 0.04, "calm": 0.88, "curious": 0.07, "confused": 0.01}
    chosen, costs = style.choose_style(text_only)
    assert chosen == "calm"
    assert costs == pytest.approx({"anxious": 0.96, "calm": 0.28, "curious": 1.09, "confused": 1.15}, abs=0.006)
    fused = {"anxious": 0.15, "calm": 0.68, "curious": 0.15, "confused": 0.02}
    assert style.choose_style(fused)[0] == "anxious"


def test_symmetric_cost_is_argmax():
    belief = {"anxious": 0.3, "calm": 0.4, "curious": 0.2, "confused": 0.1}
    assert style.choose_style(belief, style.asymmetric_cost(1.0))[0] == "calm"


def test_directive_has_voice_cue():
    d = style.directive("anxious", "the passenger's voice sounds tense")
    assert d.startswith("At most 2 short sentences") and "sounds tense" in d
