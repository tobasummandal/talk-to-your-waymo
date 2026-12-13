import math

import hmm_parameters as hmm_params
import emotion_predictor

TEXT_CHANNEL = "text"
# Floor for probability observations: no single question can rule an emotion out entirely (the
# counterpart of the add-one smoothing on the confusion matrices, whose smallest entries are ~0.01).
SOFT_FLOOR = 0.01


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

    Several sensors (channels) can observe the same question, each with its own sensor model, for
    example the text classifier and the voice's arousal when the question was spoken:

        hmm = HMM("saved_models/gpt2",
                  channels={"audio": "saved_models/prosody_arousal"})
        hmm.update_multi({"text": "calm", "audio": "high"})
        hmm.update_multi({"text": "curious", "audio": None})   # None: that channel abstained

    An observation can also be the classifier's probabilities instead of its label (soft evidence):

        hmm.update({"anxious": 0.62, "calm": 0.05, "curious": 0.03, "confused": 0.30})

    Then the likelihood of each emotion is its probability (floored at SOFT_FLOOR) and that channel's
    confusion matrix is not used. That is Bayes' rule when the probabilities are calibrated (temperature
    scaling, tools/calibrate_temperature.py) and the classifier was trained on roughly equal numbers
    of each emotion, so a clear question moves the belief a lot and a borderline one only a little.
    """

    def __init__(self, model_dir=None, smoothing=1.0, channels=None):
        """model_dir: the classifier's folder under saved_models/, whose confusion matrix is the
        sensor model of the "text" channel. smoothing: added to every confusion-matrix count (see
        load_emission_matrix). channels: optional {channel name: sensor model}, where a sensor model
        is a model folder (its confusion_matrix.json) or the path of a matrix .json file; the rows
        must be the four emotions, the columns are whatever that sensor reports."""
        problems = hmm_params.check()
        if problems:
            raise ValueError("hmm_parameters.py is incomplete:\n  " + "\n  ".join(problems))

        self.emotions = hmm_params._emotions()
        self.transition_matrix = hmm_params.TRANSITIONS
        self.initial_distribution = hmm_params.INITIAL

        sources = dict(channels or {})
        if model_dir is not None:
            if TEXT_CHANNEL in sources:
                raise ValueError("Give the text sensor model either as model_dir or as channels['text'], not both.")
            sources = {TEXT_CHANNEL: model_dir, **sources}
        if not sources:
            raise ValueError("HMM needs at least one sensor model: pass model_dir or channels.")

        # sensor_models[channel][true][observed] = P(that channel reports `observed` | passenger feels `true`)
        self.sensor_models = {}
        self.observation_names = {}
        for name, source in sources.items():
            row_emotions, observations, B = emotion_predictor.load_observation_model(source, smoothing)
            if set(row_emotions) != set(self.emotions):
                raise ValueError(
                    f"Sensor model for channel {name!r} ({source}) has rows {row_emotions}; "
                    f"expected the emotions {self.emotions}."
                )
            self.observation_names[name] = list(observations)
            self.sensor_models[name] = {
                true: {obs: float(B[i, j]) for j, obs in enumerate(observations)}
                for i, true in enumerate(row_emotions)
            }

        # emission_matrix[true][predicted] = P(classifier predicts `predicted` | passenger feels `true`)
        self.emission_matrix = self.sensor_models.get(TEXT_CHANNEL)

        self.reset()

    @property
    def channels(self):
        """The channel names this HMM has a sensor model for."""
        return list(self.sensor_models)

    def reset(self):
        """Reset the HMM to its initial state, for a new ride."""
        self.current_distribution = dict(self.initial_distribution)
        self.observations = []          # the text channel's observation for each question (None if absent)
        self.channel_observations = []  # every channel's observation for each question, as a dict
        self.history = []               # history[k]: the distribution after observations[k]

    def prior(self):
        """What the HMM expects at the next question, before seeing it: INITIAL for the first
        question, otherwise the current distribution pushed one step through the transitions."""
        if not self.channel_observations:
            return dict(self.current_distribution)
        prior = {emotion: 0.0 for emotion in self.emotions}
        for from_emotion in self.emotions:
            for to_emotion in self.emotions:
                prior[to_emotion] += (
                    self.current_distribution[from_emotion] *
                    self.transition_matrix[from_emotion][to_emotion]
                )
        return prior

    def update(self, observation):
        """Update the HMM's current distribution based on the new observation.

        Args:
            observation: The classifier's prediction of the passenger's emotion, or its
                probabilities {emotion: p} (see the class docstring).
        """
        if TEXT_CHANNEL not in self.sensor_models:
            raise ValueError("This HMM has no text channel; use update_multi.")
        if not isinstance(observation, dict) and observation not in self.emotions:
            raise ValueError(f"Unknown emotion {observation!r}; expected one of {self.emotions}")
        return self.update_multi({TEXT_CHANNEL: observation})

    def check_observation(self, channel, obs):
        """Raise ValueError unless `obs` is something `channel` can report: one of its observation
        names, or probabilities {emotion: p} over all four emotions (None, an abstention, is fine)."""
        if channel not in self.sensor_models:
            raise ValueError(f"Unknown channel {channel!r}; this HMM has {self.channels}")
        if obs is None:
            return
        if isinstance(obs, dict):
            if set(obs) != set(self.emotions):
                raise ValueError(f"Probabilities for channel {channel!r} must give exactly {self.emotions}")
            values = list(obs.values())
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
                   for v in values) or sum(values) <= 0:
                raise ValueError(f"Probabilities for channel {channel!r} must be numbers between 0 and 1")
            return
        if obs not in self.observation_names[channel]:
            raise ValueError(
                f"Unknown observation {obs!r} for channel {channel!r}; "
                f"expected one of {self.observation_names[channel]}"
            )

    def likelihood(self, channel, obs, emotion):
        """P(channel reports obs | the passenger feels emotion), as the update uses it."""
        if isinstance(obs, dict):
            return max(float(obs[emotion]), SOFT_FLOOR)
        return self.sensor_models[channel][emotion][obs]

    def update_multi(self, observations, weights=None):
        """One question observed by any subset of the channels.

        Args:
            observations: {channel: observation}, where an observation is a label or probabilities
                {emotion: p} (see the class docstring). A channel that is missing or None contributes
                nothing (it abstained, e.g. no usable audio for a typed question).
            weights: optional {channel: w}, w >= 0 (default 1). The channel's likelihood is raised to
                the power w, so w < 1 trusts it less (e.g. a noisy clip) and w = 0 ignores it.

        The channels are assumed conditionally independent given the true emotion, so their
        likelihoods multiply. That is reasonable for a text label and vocal arousal, not for two
        sensors that both read the words.
        """
        if not isinstance(observations, dict):
            raise ValueError("observations must be a dict {channel: observation}")
        weights = dict(weights or {})
        unknown = [c for c in list(observations) + list(weights) if c not in self.sensor_models]
        if unknown:
            raise ValueError(f"Unknown channel(s) {sorted(set(unknown))}; this HMM has {self.channels}")
        present = {c: o for c, o in observations.items() if o is not None}
        for channel, obs in present.items():
            self.check_observation(channel, obs)
        for channel, w in weights.items():
            if not w >= 0:
                raise ValueError(f"Weight for channel {channel!r} must be >= 0, got {w!r}")

        # Predict step: apply transition probabilities. INITIAL is already the distribution at the
        # first question, so the first observation skips this step.
        prior = self.prior()

        # Update step: apply each present channel's emission probabilities
        updated_distribution = {}
        for emotion in self.emotions:
            p = prior[emotion]
            for channel, obs in present.items():
                likelihood = self.likelihood(channel, obs, emotion)
                w = weights.get(channel, 1.0)
                p = p * (likelihood if w == 1 else likelihood ** w)
            updated_distribution[emotion] = p

        # Normalize the updated distribution
        total = sum(updated_distribution.values())
        if total <= 0:
            raise ValueError(
                f"Observations {present!r} have probability 0 under every emotion the passenger "
                "could be feeling. Use smoothing > 0 when loading the emission matrix."
            )
        for emotion in self.emotions:
            updated_distribution[emotion] /= total

        self.observations.append(observations.get(TEXT_CHANNEL))
        self.channel_observations.append({c: dict(o) if isinstance(o, dict) else o for c, o in observations.items()})
        self.current_distribution = updated_distribution
        self.history.append(dict(updated_distribution))
        return dict(updated_distribution)

    def get_current_distribution(self):
        """Return the current distribution over emotions (a copy)."""
        return dict(self.current_distribution)

    def most_likely_emotion(self):
        """Return the emotion with the highest current probability."""
        return max(self.current_distribution, key=self.current_distribution.get)
