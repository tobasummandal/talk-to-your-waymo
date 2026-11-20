import hmm_parameters as hmm_params
import emotion_predictor


class HMM:
    """A hidden Markov model that tracks the passenger's emotion over a ride.

    The hidden state is the passenger's true emotion when they ask a question; the observation is the
    classifier's prediction. The sensor (emission) model comes from each classifier's test-set
    confusion matrix (emotion_predictor.load_emission_matrix). The transition and initial-state
    probabilities are set by hand in hmm_parameters.py.

        hmm = HMM("saved_models/gpt2")
        hmm.update("anxious")           # the classifier's prediction for the first question
        hmm.update("confused")          # ... and for the next one
        hmm.most_likely_emotion()       # -> the emotion with the highest probability now
        hmm.history                     # the distribution after each question, oldest first
    """

    def __init__(self, model_dir, smoothing=1.0):
        """model_dir: the classifier's folder under saved_models/, whose confusion matrix is the
        sensor model. smoothing: added to every confusion-matrix count (see load_emission_matrix)."""
        problems = hmm_params.check()
        if problems:
            raise ValueError("hmm_parameters.py is incomplete:\n  " + "\n  ".join(problems))

        self.emotions = hmm_params._emotions()
        self.transition_matrix = hmm_params.TRANSITIONS
        self.initial_distribution = hmm_params.INITIAL

        emission_emotions, B = emotion_predictor.load_emission_matrix(model_dir, smoothing)
        # emission_matrix[true][predicted] = P(classifier predicts `predicted` | passenger feels `true`)
        self.emission_matrix = {
            true: {pred: float(B[i, j]) for j, pred in enumerate(emission_emotions)}
            for i, true in enumerate(emission_emotions)
        }

        self.reset()

    def reset(self):
        """Reset the HMM to its initial state, for a new ride."""
        self.current_distribution = dict(self.initial_distribution)
        self.observations = []  # the classifier's prediction for each question so far
        self.history = []       # history[k]: the distribution after observations[k]

    def update(self, observation):
        """Update the HMM's current distribution based on the new observation.

        Args:
            observation: The classifier's prediction of the passenger's emotion.
        """
        if observation not in self.emotions:
            raise ValueError(f"Unknown emotion {observation!r}; expected one of {self.emotions}")

        # Predict step: apply transition probabilities. INITIAL is already the distribution at the
        # first question, so the first observation skips this step.
        if self.observations:
            prior = {emotion: 0.0 for emotion in self.emotions}
            for from_emotion in self.emotions:
                for to_emotion in self.emotions:
                    prior[to_emotion] += (
                        self.current_distribution[from_emotion] *
                        self.transition_matrix[from_emotion][to_emotion]
                    )
        else:
            prior = dict(self.current_distribution)

        # Update step: apply emission probabilities
        updated_distribution = {
            emotion: prior[emotion] * self.emission_matrix[emotion][observation]
            for emotion in self.emotions
        }

        # Normalize the updated distribution
        total = sum(updated_distribution.values())
        if total <= 0:
            raise ValueError(
                f"Observation {observation!r} has probability 0 under every emotion the passenger "
                "could be feeling. Use smoothing > 0 when loading the emission matrix."
            )
        for emotion in self.emotions:
            updated_distribution[emotion] /= total

        self.observations.append(observation)
        self.current_distribution = updated_distribution
        self.history.append(dict(updated_distribution))

    def get_current_distribution(self):
        """Return the current distribution over emotions (a copy)."""
        return dict(self.current_distribution)

    def most_likely_emotion(self):
        """Return the emotion with the highest current probability."""
        return max(self.current_distribution, key=self.current_distribution.get)
