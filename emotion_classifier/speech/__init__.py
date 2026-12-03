"""Speech input for the passenger emotion estimate: what the passenger says and how they say it.

Push-to-talk audio -> faster-whisper transcript (text channel, Kate's classifier) and vocal arousal
(audio channel, a pretrained speech-emotion model) -> Kate's HMM fuses both over the ride -> the
answer style is chosen from the HMM belief by expected cost. See emotion_classifier/README.md,
"Speech input".

Modules: audio (loading, VAD, signal quality), transcriber (Transcriber), arousal_models (pluggable
arousal backends), prosody (ProsodyEstimator), turn (SpeechTurn), style (expected-cost style choice),
estimator (EmotionEstimator), pipeline (SpeechPipeline: audio -> SpeechTurn), cli (WAV -> turn record),
open_corpora (voice cutoffs and sensor rows measured on open acted corpora), record_kit and
build_arousal_sensor (optional: measure the voice channel on the team's own recordings).
"""

import sys
from pathlib import Path

# Kate's modules (emotion_predictor, hmm, constants) are top-level files in emotion_classifier/,
# imported the same way the notebooks and the dashboard import them.
_EC_DIR = str(Path(__file__).resolve().parents[1])
if _EC_DIR not in sys.path:
    sys.path.insert(0, _EC_DIR)
