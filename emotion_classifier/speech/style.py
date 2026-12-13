"""Choose the answer style from the HMM belief by expected cost, not by the most likely emotion.

Mistakes cost differently: answering an anxious passenger with a three-paragraph planner explanation
is worse than giving a calm passenger two safety-first sentences. With the default costs (5 for
treating an anxious passenger as not anxious, 1 for any other mismatch) a ~15% chance of anxiety is
enough to answer in the anxious style (design doc 5.4 and 7.3).
"""

EMOTIONS = ["anxious", "calm", "curious", "confused"]

# docs/INTEGRATION.md section 2 ("Adaptation"); style changes tone and length, never the facts
STYLE_DIRECTIVES = {
    "anxious": "One short, steady sentence on what the car is doing to keep us clear. No numbers, and never promise safety the facts do not show.",
    "curious": "Two or three plain sentences: what happened, why, and what the car was watching. One number at most.",
    "confused": "One plain sentence, like explaining to a friend. No numbers and no technical words.",
    "calm": "One short sentence, the way a person would say it (\"Because the car in front stopped.\"). No numbers.",
}


def asymmetric_cost(anxious_miss=5.0, other_miss=1.0, emotions=EMOTIONS):
    """cost[style][true] = 0 when they match, anxious_miss when the passenger is anxious but the
    style is not, other_miss for every other mismatch."""
    return {
        style: {true: 0.0 if style == true else (anxious_miss if true == "anxious" else other_miss)
                for true in emotions}
        for style in emotions
    }


DEFAULT_COST = asymmetric_cost()


def expected_costs(belief, cost=None):
    cost = cost or DEFAULT_COST
    return {style: sum(belief[true] * cost[style][true] for true in belief) for style in cost}


def choose_style(belief, cost=None):
    """Return (style, {style: expected cost}); ties go to the earlier style in EMOTIONS order."""
    costs = expected_costs(belief, cost)
    return min(costs, key=costs.get), costs


def directive(style, voice_cue=None):
    """The style directive for the LLM, plus an optional one-line voice cue (design doc 7.2)."""
    text = STYLE_DIRECTIVES[style]
    if voice_cue:
        text += f" Note: {voice_cue}."
    return text
