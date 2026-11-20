"""Hand-set parameters of the HMM that tracks the passenger's emotion over a ride.

The hidden state is the passenger's true emotion when they ask a question; the observation is the
classifier's prediction. The sensor (emission) model comes from each classifier's test-set
confusion matrix (emotion_predictor.load_emission_matrix). The numbers below are set by hand.

Each row must sum to 1. Run this file to check:

    python hmm_parameters.py
"""

import constants

# TRANSITIONS[from_emotion][to_emotion] = P(emotion at the next question is to_emotion
#                                           | emotion at this question is from_emotion)
TRANSITIONS = {
    "anxious":  {"anxious": 0.5, "calm": 0.2, "curious": 0.1, "confused": 0.2},
    "calm":     {"anxious": 0.1, "calm": 0.5, "curious": 0.25, "confused": 0.15},
    "curious":  {"anxious": 0.1, "calm": 0.3, "curious": 0.5, "confused": 0.1},
    "confused": {"anxious": 0.1, "calm": 0.2, "curious": 0.3, "confused": 0.4},
}

# INITIAL[emotion] = P(the passenger's emotion at their first question is emotion)
INITIAL = {"anxious": 0.25, "calm": 0.25, "curious": 0.25, "confused": 0.25}


def _emotions():
    """Emotion names in class-ID order, the order of the emission matrix's rows and columns."""
    return [constants.ID_TO_EMOTION[i] for i in sorted(constants.ID_TO_EMOTION)]


def _check_distribution(name, dist, emotions, tol=1e-6):
    problems = []
    if set(dist) != set(emotions):
        problems.append(f"{name}: keys {sorted(dist)} should be {sorted(emotions)}")
        return problems
    blanks = [e for e in emotions if dist[e] is None]
    if blanks:
        problems.append(f"{name}: blank for {', '.join(blanks)}")
        return problems
    negative = [e for e in emotions if dist[e] < 0]
    if negative:
        problems.append(f"{name}: negative for {', '.join(negative)}")
    total = sum(dist.values())
    if abs(total - 1) > tol:
        problems.append(f"{name}: sums to {total:.6f}, not 1")
    return problems


def check():
    """Return a list of problems with the numbers above; empty when they are complete and valid."""
    emotions = _emotions()
    problems = []
    if set(TRANSITIONS) != set(emotions):
        problems.append(f"TRANSITIONS rows {sorted(TRANSITIONS)} should be {sorted(emotions)}")
    else:
        for e in emotions:
            problems += _check_distribution(f"TRANSITIONS[{e!r}]", TRANSITIONS[e], emotions)
    problems += _check_distribution("INITIAL", INITIAL, emotions)
    return problems


def load():
    """Return (emotions, A, pi) as numpy arrays in class-ID order, the same order as the emission matrix.

    A[i, j] = P(next emotion j | current emotion i); pi[i] = P(first emotion i).
    Raises ValueError if any number is blank or a row doesn't sum to 1.
    """
    import numpy as np

    problems = check()
    if problems:
        raise ValueError("hmm_parameters.py is incomplete:\n  " + "\n  ".join(problems))
    emotions = _emotions()
    A = np.array([[TRANSITIONS[i][j] for j in emotions] for i in emotions], dtype=float)
    pi = np.array([INITIAL[e] for e in emotions], dtype=float)
    return emotions, A, pi


if __name__ == "__main__":
    problems = check()
    if problems:
        print("Not ready yet:")
        for p in problems:
            print(f"  - {p}")
    else:
        print("All transition and initial probabilities are filled in and valid.")
