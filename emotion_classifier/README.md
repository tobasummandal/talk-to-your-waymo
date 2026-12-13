# Passenger emotion classifier

Classifies a passenger's question to the vehicle into one of four emotional states:
**anxious**, **calm**, **curious**, or **confused**. This is the "estimated passenger state" input
for the emotion-adaptive explanations described in the top-level [README](../README.md): the
answer X-CPS gives can be shaped by how the passenger seems to feel when they ask.

Three models of increasing size are trained on the same data and compared:

| Model | Notebook | Test accuracy | Saved size |
|---|---|---|---|
| Bag of words (TF-IDF + 2-layer MLP) | [bag_of_words.ipynb](bag_of_words.ipynb) | 73.8% | ~0.6 MB |
| Transformer encoder trained from scratch | [transformer_encoder.ipynb](transformer_encoder.ipynb) | 85.5% | ~17 MB |
| Fine-tuned GPT-2 (124M) | [fine_tune_gpt.ipynb](fine_tune_gpt.ipynb) | 90.8% | ~500 MB |

Accuracy is on the same held-out 400 questions for all three models (see [Data](#data)).

**The system uses a fourth model**: the same GPT-2 recipe retrained with extra questions that have
no helper cues, its probabilities temperature-scaled (`saved_models/gpt2_plain`; see
[The system's classifier](#the-systems-classifier-gpt-2-retrained-without-helper-cues)). Kate's
GPT-2 above is kept for comparison.

A classifier labels one question at a time. To follow how the passenger's emotion changes over a
conversation, a hidden Markov model ([hmm.py](hmm.py)) combines each new label with the earlier ones
(see [Tracking emotion over a conversation](#tracking-emotion-over-a-conversation-hmm)).

A passenger in a robotaxi talks rather than types. [Speech input](#speech-input) adds a spoken path:
a local speech recogniser transcribes the question for the classifier (the words), a pretrained
speech-emotion model scores how tense the voice sounds (vocal arousal), and the HMM fuses both
over the ride, each with its own sensor model.

## Folder layout

```
emotion_classifier/
  av_passenger_questions_2000.csv   dataset: 2,000 labelled passenger questions
  constants.py                      emotion <-> class-ID mapping shared by every model
  bag_of_words.ipynb                train + evaluate + save the TF-IDF model
  transformer_encoder.ipynb         train + evaluate + save the from-scratch transformer
  fine_tune_gpt.ipynb               fine-tune + evaluate + save GPT-2
  emotion_predictor.py              load any saved model and predict on new questions;
                                    save/load the confusion matrix used as the HMM sensor model
  hmm.py                            HMM that tracks the passenger's emotion over a conversation
  hmm_parameters.py                 hand-set HMM transition and starting probabilities
  saved_models/
    bag_of_words/                   model.pt, tfidf_vectorizer.joblib, predictor_config.json
    transformer_encoder/            model.pt, vocab.json, predictor_config.json
    gpt2/                           Kate's GPT-2: Hugging Face config + tokenizer, predictor_config.json,
                                    weights.sha256 (the pinned weights' hash; the weights
                                    themselves are gitignored and come in the Box data
                                    bundle, installed by the root install.py; see Notes)
    gpt2_plain/                     the system's classifier, the same files plus temperature.json
                                    and evaluation.json (weights also from the Box bundle)
    */confusion_matrix.json         every model: test-set confusion matrix (HMM sensor model)
    temperature_calibration.json    how both GPT-2 temperatures were fitted and what they change
  av_passenger_questions_plain.csv  1,924 questions without helper cues (train and test rows)
  tools/make_plain_questions.py     writes that file
  tools/train_gpt2_plain.py         trains and scores saved_models/gpt2_plain
  tools/calibrate_temperature.py    fits each GPT-2's temperature (temperature.json)
  dashboard/
    dashboard.py                    local web server for both dashboard pages
    dashboard.html                  page 1: compare the models on one question
    hmm.html                        page 2: the HMM's estimate over a long conversation (typed or spoken)

  speech input (see "Speech input"):
  requirements.txt                  packages for everything above
  requirements-speech.txt           + packages for the speech path
  speech/                           speech front end: Transcriber, ProsodyEstimator, SpeechTurn,
                                    EmotionEstimator, style policy, CLI, open-corpora voice measurement
                                    (open_corpora.py), optional recording kit and sensor builder
  tools/asr_roundtrip.py            TTS -> speech recogniser -> classifier evaluation
  tools/train_asr_robust.py         retrains bag of words and transformer for transcripts
  asr_transcripts/                  the round trip's transcripts (text only), used for retraining
  saved_models/
    bag_of_words_asr/               ASR-robust retrained models (new folders; the originals are untouched)
    transformer_encoder_asr/
    */confusion_matrix_asr.json     text sensor model measured on speech-recogniser transcripts
    prosody_arousal/                voice channel: config + sensor models per mode and backend (calm and
                                    anxious rows measured on open acted corpora; curious, confused assumed)
  tests/                            pytest suite (python -m pytest tests)
  corpora/                          RAVDESS, CREMA-D, JL-Corpus downloads and scores (gitignored)
  recordings/                       optional team voice recordings (gitignored, never committed)
```

## Data

`av_passenger_questions_2000.csv` has two columns, `question` and `emotion`, with 500 questions per
emotion (balanced). Example rows:

| question | emotion |
|---|---|
| My heart is racing. Why did you change lanes near the construction cones? Are we okay? | anxious |
| Could you let me know how many pedestrians you can see around us? No rush. | calm |
| What made you decide to go around that parked truck on the on-ramp? I'd love to know how you figured that out. | curious |
| Why does the car think the road ends here? It keeps going. | confused |

Every notebook and the dashboard split the data the same way: an 80/20 train/test split with
`df.sample(frac=0.8, random_state=42)`, so the 400 test questions are identical across models and
none of them are seen during training.

Class IDs are fixed in [constants.py](constants.py): `anxious=0, calm=1, curious=2, confused=3`.

## The models

**Bag of words.** Questions are lowercased, tokenized with NLTK, and stripped of punctuation and
English stopwords, then turned into TF-IDF vectors (980-word vocabulary from the training set).
A small MLP (980 → 128 → 128 → 4) is trained full-batch for 100 iterations with Adam. Fast and tiny,
but it ignores word order and drops words like "why" and "not", which limits it.

**Transformer encoder.** A transformer encoder written from scratch in PyTorch (6 layers,
`d_model=300`, 4 heads, feed-forward size 50), with a word-level vocabulary built from the training
questions and mean pooling over non-padding tokens before a linear classifier. Trained for 15
epochs. The vocabulary and tokenizer are plain-Python replacements for torchtext, which no longer
installs on current PyTorch/Python versions.

**Fine-tuned GPT-2.** The pretrained `gpt2` checkpoint with a sequence-classification head,
fine-tuned with the Hugging Face `Trainer` for 3 epochs (learning rate 5e-5, batch size 8). Best
accuracy, and the only one that starts from pretrained language knowledge, but by far the largest
and slowest.

Per-class results (F1 on the test set):

| | anxious | calm | curious | confused |
|---|---|---|---|---|
| Bag of words | 0.75 | 0.71 | 0.75 | 0.75 |
| Transformer encoder | 0.84 | 0.80 | 0.89 | 0.90 |
| GPT-2 | 0.90 | 0.87 | 0.93 | 0.92 |

Calm is the hardest class for every model, and all three over-predict confused (recall for confused
is 0.79–1.00, but some anxious and calm questions land there too). Each notebook prints the full classification report and confusion matrix.

## The system's classifier: GPT-2 retrained without helper cues

The dataset is built from templates, and most questions carry a stock cue sentence that gives the
answer away ("My heart is racing.", "No rush.", "I'd love to know how you figured that out."). Real
passengers rarely say those, and Kate's GPT-2 leans on them: on questions without them its accuracy
falls from 90.8% to 49.5%.

So the system uses a retrained model, `saved_models/gpt2_plain`:

- **Extra data.** [tools/make_plain_questions.py](tools/make_plain_questions.py) writes
  `av_passenger_questions_plain.csv`, 1,924 questions with no cue sentences, built from question
  frames per emotion with shared slot fillers, so no word gives the emotion away. Whole frames are
  held out as the test rows (438 questions from 34 frames), so the test wording is never seen in
  training.
- **Training.** [tools/train_gpt2_plain.py](tools/train_gpt2_plain.py): Kate's recipe (pretrained
  `gpt2`, 3 epochs, learning rate 5e-5, batch 8, seed 42) on Kate's training split plus the plain
  training rows, made robust to punctuation the way the
  ASR-robust retraining ([The text channel](#the-text-channel)) does it: every question is normalised
  (`normalize_spoken`: lower case, punctuation dropped) in training and at prediction time
  (`"text_normalization": "spoken"`), and the training set also has the `base.en` transcripts of
  Kate's training questions and every question with contractions toggled (4,266 examples). Without
  this, both datasets tie punctuation to labels (every "!" and "??" in Kate's set is anxious; every
  plain question ends in one "?"), and dropping the final "?" changed 29% of the plain test labels.
  Scores are in `saved_models/gpt2_plain/evaluation.json`.
- **Calibration.** [tools/calibrate_temperature.py](tools/calibrate_temperature.py) fits
  T = 3.82 (`temperature.json`), which the HMM uses for typed questions (see
  [Typed questions: calibrated probabilities](#typed-questions-calibrated-probabilities)).
- **Spoken questions.** `confusion_matrix_asr.json`, measured like Kate's on the same 1,200
  speech-recogniser transcripts of her test questions (`asr_transcripts/tts_roundtrip.jsonl`): 91.0%,
  against 90.3% for her model.

| | With cues (Kate's 400 test questions) | Without cues (438 plain test questions) | Plain test, punctuation changed: labels moved |
|---|---|---|---|
| Kate's GPT-2 | 90.8% | 49.5% | 6-36% |
| **GPT-2 retrained** | **91.3%** | **66.9%** (anxious 53%, calm 82%, curious 75%, confused 54%) | **0%** |

(Punctuation changes: final "?" dropped, "?" → ".", "?!" or "??", lower case without punctuation.)

Both are about 98% sure when wrong before temperature scaling and about 60–67% after. Scaled, the
retrained model has the lower log loss: 0.95 against 1.20 without cues, and 0.31 against 0.32 with
cues (`saved_models/temperature_calibration.json`; T is cross-fitted, so these are measured on
questions that did not choose it).

Limits: every number above comes from generated questions, so they likely overstate how it does on
real ones. Anxious and confused without cues are its weakest classes. Real questions from people
would be the honest test.

## Setup

For the whole system (this folder included), follow the root [SETUP.md](../SETUP.md): Python
3.11-3.13, a conda env or venv, then `python install.py`. That covers the dashboard, the HMM and the
speech path, and puts both GPT-2 models' weights in place. To train with the notebooks, also install this
folder's requirements:

```
pip install torch pandas scikit-learn nltk joblib transformers evaluate tqdm jupyter shap
```

or `pip install -r requirements.txt` (the same list; it keeps scikit-learn at 1.7, the version the
saved TF-IDF vectorizers were pickled with). The speech path needs `pip install -r requirements-speech.txt`.

- `nltk` downloads its `stopwords` and `punkt_tab` data on first use (the bag-of-words notebook and
  predictor do this automatically).
- `transformers` and `evaluate` are needed only for GPT-2. Fine-tuning runs on CPU (about 7 minutes
  for 3 epochs on the machine it was developed on) and uses a GPU automatically if one is available.
- The notebooks were run in a conda environment named `cpai`.

**Run everything from inside `emotion_classifier/`.** The notebooks open the CSV and write to
`saved_models/` using relative paths, and they import `constants.py` and `emotion_predictor.py` from
this folder.

## Training a model

Open a notebook and run it top to bottom. Each one:

1. reads and splits the dataset,
2. trains the model with a fixed seed (42) so results are reproducible,
3. prints test accuracy, a classification report, and a confusion matrix,
4. in its **Save model** section, writes the model and its test-set confusion matrix
   (`confusion_matrix.json`, see [Sensor model](#sensor-model-the-confusion-matrix)) to
   `saved_models/<name>/`, reloads it through
   `emotion_predictor.py`, and checks that the reloaded model gives the same predictions on all 400
   test questions.

Step 4 is the guard against drift: the model classes in `emotion_predictor.py` must match the ones
in the notebooks layer for layer, because the saved weights are loaded into them. If you change a
model's architecture in its notebook, make the same change in `emotion_predictor.py`; the reload
check will fail until they agree.

## Using a saved model

```python
from emotion_predictor import load_predictor

predictor = load_predictor("saved_models/transformer_encoder")   # or bag_of_words, gpt2

predictor.predict("Why did we just stop in the middle of the road?")
# -> "confused"

predictor.predict_proba("Why did we just stop in the middle of the road?")
# -> {"anxious": 0.0001, "calm": 0.0001, "curious": 0.0000, "confused": 0.9998}

predictor.predict(["Are we okay?", "How far is the next stop?"])   # lists work too
```

`load_predictor` reads `predictor_config.json` in the folder to decide which model class to build,
so calling code does not need to know which model it is using. Each predictor takes raw question
text and applies its own preprocessing. Pass `device="cuda"` to run on a GPU.

## Tracking emotion over a conversation (HMM)

The HMM treats the passenger's true emotion at each question as a hidden state and the classifier's
label for that question (or, for typed questions, its calibrated probabilities: see below) as a noisy
observation of it. After every question it updates a probability
for each of the four emotions, using three ingredients:

| Ingredient | Meaning | Where it comes from |
|---|---|---|
| Sensor (emission) model | P(classifier says *j* \| passenger feels *i*) | the classifier's test-set confusion matrix |
| Transitions | P(emotion at the next question \| emotion at this one) | set by hand in [hmm_parameters.py](hmm_parameters.py) |
| Starting probabilities | P(emotion at the first question) | set by hand in [hmm_parameters.py](hmm_parameters.py) |

Each classifier gets its own sensor model, so the HMM trusts a label from GPT-2 more than one from
bag of words.

### Sensor model: the confusion matrix

The sensor model is the row-normalized test-set confusion matrix. Each model folder has
`confusion_matrix.json`:

| Field | Content |
|---|---|
| `emotions` | Class names in class-ID order; the row and column order of both matrices |
| `counts` | `counts[i][j]`: test questions with true emotion *i* that the model labelled *j* |
| `p_pred_given_true` | Each row of `counts` divided by its total: P(predicted *j* \| true *i*) |
| `n_test`, `accuracy` | 400 test questions, and the model's accuracy on them |

```python
from emotion_predictor import load_emission_matrix

emotions, B = load_emission_matrix("saved_models/gpt2")   # B[i, j] = P(predict j | true i)
```

`load_emission_matrix` adds 1 to every count before normalizing (`smoothing=1.0`; pass 0 for the
raw matrix). Each emotion has only about 100 test questions, so several confusions never happen in
the test set (GPT-2 never labels a confused question as anything else). A 0 in the emission matrix
would let a single prediction rule out a hidden state permanently.

Confusion counts on the test set (rows: true emotion; columns: predicted, in the order anxious /
calm / curious / confused):

| | Bag of words | Transformer encoder | GPT-2 |
|---|---|---|---|
| anxious | 77 / 9 / 7 / 15 | 84 / 11 / 2 / 11 | 93 / 3 / 2 / 10 |
| calm | 4 / 77 / 8 / 14 | 6 / 86 / 5 / 6 | 5 / 86 / 6 / 6 |
| curious | 12 / 14 / 66 / 2 | 0 / 13 / 81 / 0 | 0 / 5 / 89 / 0 |
| confused | 5 / 13 / 2 / 75 | 2 / 2 / 0 / 91 | 0 / 0 / 0 / 95 |

### Transitions and starting probabilities

[hmm_parameters.py](hmm_parameters.py) holds `TRANSITIONS` (a table keyed by emotion name: row = this
question's emotion, column = the next question's) and `INITIAL`. The dataset's questions are
independent of each other, so these can't be learned from it; they are set by hand. Each row must
sum to 1. To check the file after editing it:

```
python hmm_parameters.py
```

It lists any missing value, negative value, or row that doesn't sum to 1. `hmm_parameters.load()`
returns the same numbers as numpy arrays, in the same emotion order as the sensor model.

A larger diagonal in `TRANSITIONS` makes the HMM slower to change its mind after a single surprising
label; a smaller one makes it follow the classifier more closely.

### Using the HMM

```python
from emotion_predictor import load_predictor
from hmm import HMM

predictor = load_predictor("saved_models/gpt2")
hmm = HMM("saved_models/gpt2")          # sensor model = this classifier's confusion matrix

for question in ["What's our ETA?", "Why did we just slam on the brakes?"]:
    hmm.update(predictor.predict(question))   # the label (see below for probabilities)

hmm.most_likely_emotion()        # -> "confused"
hmm.get_current_distribution()   # -> {"anxious": 0.06, "calm": 0.16, "curious": 0.01, "confused": 0.77}
hmm.history                      # the distribution after each question, oldest first
hmm.observations                 # what it has seen on the text channel
hmm.reset()                      # start a new conversation
```

- `HMM(model_dir, smoothing=1.0)` raises `ValueError` if `hmm_parameters.py` is incomplete, and
  `ModelNotAvailableError` if the model folder has no `confusion_matrix.json`.
- The first `update` combines the label with `INITIAL` directly. Every later one first applies the
  transitions, then the label.
- An observation is a label (as above) or the classifier's probabilities,
  `hmm.update({"anxious": 0.62, "calm": 0.05, "curious": 0.03, "confused": 0.30})`. With
  probabilities, each emotion's likelihood is its probability (at least `SOFT_FLOOR` = 0.01, so no
  single question rules an emotion out) and the confusion matrix is not used. Use one or the other
  for a question, never both: the matrix and the probabilities describe the same evidence.

### Typed questions: calibrated probabilities

A label counts the same whether the classifier was sure or not, so one borderline question can swing
the belief completely. The system therefore gives the HMM the classifier's *probabilities* for a typed
question. That is only Bayes' rule if the probabilities are honest, and the fine-tuned classifiers are
far too sure of themselves (Kate's GPT-2 is still about 98% sure when it is wrong). So they are
temperature-scaled first: the logits are divided by one number T, fitted by
[tools/calibrate_temperature.py](tools/calibrate_temperature.py) on questions the model was not
trained on and saved as `temperature.json` in the model's folder. Accuracy does not change; only the
confidence does. The training data has roughly equal numbers of each emotion, so the probabilities
can be used as likelihoods directly.

| | Label | Calibrated probabilities |
|---|---|---|
| Clear question ("How far is the next stop?") | calm 87% | calm 91% |
| Borderline ("Why are we braking so hard?", after "Is it going to hit us?") | confused 76%, anxious 18% | confused 50%, anxious 41%: answered in the anxious style |

(Kate's GPT-2, T = 3.78; the HMM's belief after each question of one typed conversation: "Is it going
to hit us?", "Why are we braking so hard?", "Why did it do that?", "How far is the next stop?".)

- With the system's classifier (`gpt2_plain`, T = 3.82) the same conversation reads anxious 96%,
  then anxious 95% (it reads "Why are we braking so hard?" as anxious itself). It reads "Why did it
  do that?" as confused 57%, and the belief keeps anxious at 18%, so that answer is still in the
  anxious style.
- `EmotionEstimator` (and so the emotion server, mock D and `Session`) and the dashboard's HMM page do
  this for every model that has `temperature.json`. A model without one still gives its label, with
  its confusion matrix.
- Spoken questions still give a label, with `confusion_matrix_asr.json`: that matrix measures
  speech-recognition errors, which a temperature fitted on typed text does not.
- T was fitted on Kate's test questions and the plain set's test rows, so its calibration on those is
  not an independent check: judge it on new questions.

## Dashboard

A local web server with two pages, linked at the top of each:

- **Compare models** (`/`): runs a question through all the models at once and shows each model's
  prediction, probabilities, inference time, and which words mattered (SHAP). It can also draw a
  random question from the test set (never from training data) together with its true label.
- **Emotion over time** (`/hmm`): a long conversation tracked by the HMM (see below); questions can
  be typed or spoken.

```
python dashboard/dashboard.py              # opens http://127.0.0.1:8000
python dashboard/dashboard.py --port 8080 --no-browser
python dashboard/dashboard.py --no-speech             # typed questions only; skip the speech models
python dashboard/dashboard.py --asr-model base.en --arousal-backend odyssey --raw     # raw voice cutoffs
```

It loads whichever models exist under `saved_models/` (run each notebook's Save model section
first). The compare page lists "GPT-2 + plain questions, calibrated (the system's)" with its
probabilities divided by its temperature; the other models show their probabilities as trained. A
model that can't be loaded, such as either GPT-2 before `python install.py` has put its weights in place (or with weights that
do not match `weights.sha256`), is
skipped with a message in the terminal and a note on the page; the dashboard only refuses to start
if no model loads at all. The ride dashboard (mock D, `mocks/mock-d-dashboard.html`) uses the same
classifier, HMM and voice channel through `integration/emotion_server.py` (`gpt2_plain` for the words by
default, port 8765), which `integration/live_server.py` (the root `start.py`) extends; this page is
the stand-alone tool for comparing the models. `load_predictor` raises `ModelNotAvailableError` with the fix in its
message in the same situations. The dashboard uses only Python's built-in HTTP server, listens only on `127.0.0.1`, and can be started from
either this folder or `dashboard/`. Stop it with Ctrl+C.

### Emotion over time (HMM page)

`http://127.0.0.1:8000/hmm` runs a long conversation through the HMM in [hmm.py](hmm.py). Pick a
classifier (the system's, `gpt2_plain`, by default if it loaded, otherwise the most accurate of the
others that loaded), then ask questions (typed or drawn at random from the test set) one after
another. Kate's GPT-2 and the ASR-robust models (`bag_of_words_asr`, `transformer_encoder_asr`) can
also be selected, for comparison; the speech CLI, `EmotionEstimator` and the rest of the system use
`gpt2_plain`. Typed questions reach the HMM as calibrated probabilities for a classifier with
`temperature.json` (both GPT-2s), and as labels for the others. After each question the page shows:

- the HMM's current estimate next to the classifier's label for the last question;
- a chart of the HMM's belief after every question (one stacked column per question), with rows
  comparing the classifier's label and the HMM's most likely emotion, ringed where they disagree;
- the conversation as a table, and the HMM's parameters (transitions, the classifier's confusion
  matrix as sensor model, starting probabilities).

**Spoken questions.** Under the text box, **Start talking** records from the microphone (press again
to stop and send) and **Upload audio** sends a recorded question (WAV, WebM, M4A, MP3, FLAC or OGG).
The server transcribes it, labels the transcript with the selected classifier, scores the voice's
arousal and returns the HMM's updated belief through `POST /api/speech/step`. The page then shows what
it heard, both channels, the chosen answer style and the reason; the chart gains a **Voice** row
(▁ low, ▄ mid, █ high arousal), and the parameters list the voice channel's sensor model. Typed and
spoken questions can be mixed in one conversation. The speech models load in the background when the
dashboard starts (the first run downloads about 1.1 GB into the Hugging Face cache: recogniser
~0.5 GB, voice-arousal model ~0.6 GB; the odyssey backend is larger); until then, or
without `requirements-speech.txt`, the page says why speech is unavailable and typed questions work as
before. Audio goes only to the local server, is processed in memory and is not saved.

**Reset experiment** clears the conversation; changing the classifier also resets it. The page keeps
the conversation and the server replays it through the HMM on every question, so nothing is stored
on the server. A classifier needs its `confusion_matrix.json` to appear here, and every value in
`hmm_parameters.py` must be filled in; restart the dashboard after editing that file.

## Notes and limitations

- **GPT-2 weights are not in git, and they are pinned.** Each GPT-2's `model.safetensors`
  (`saved_models/gpt2_plain/`, the system's, and `saved_models/gpt2/`, Kate's) is about 500 MB
  (475 MiB), over GitHub's 100 MB file limit, so both are listed in the repo's `.gitignore`. The
  other files in those folders are committed. Each set of weights is one specific file, from one
  training run. Both are in the team's Box data bundle `ttyw-data.zip`: `python install.py` at the repo
  root puts them in place and checks them (see [SETUP.md](../SETUP.md)). A copy from a teammate also
  works. Each folder's `weights.sha256` records the file's SHA-256, and `load_predictor` checks the
  file against it before loading (`WeightsMismatchError`, which names both hashes, otherwise). The pin
  matters because everything measured on a model (`confusion_matrix.json`,
  `confusion_matrix_asr.json`, `temperature.json`) was measured with exactly those weights. Training
  again (`tools/train_gpt2_plain.py`, or `fine_tune_gpt.ipynb` for Kate's) gives different weights.
  If you replace them on purpose:
  1. run `tools/calibrate_temperature.py`;
  2. run `tools/asr_roundtrip.py --write-asr-matrix small.en` (it can reuse the cached transcripts);
  3. update `weights.sha256`;
  4. rebuild the bundle with `python -m integration.make_bundles` and upload it to Box.

  Check a copy by hand with `shasum -a 256 saved_models/gpt2_plain/model.safetensors` (Windows:
  `certutil -hashfile saved_models\gpt2_plain\model.safetensors SHA256`).
- The classifier sees only the text of a question. Tone of voice enters only on the speech path,
  as a separate HMM channel (vocal arousal; see [Speech input](#speech-input)); what the car is doing
  is not an input. Earlier questions reach the estimate only through the HMM: typed ones as their
  calibrated probabilities, spoken ones as their labels.
- All results come from one dataset and one split; questions phrased very differently from the
  dataset may be classified less accurately than the test numbers suggest.
- The HMM's transition and starting probabilities are guesses, not measurements: the dataset has no
  real conversations to learn them from. The sensor model rests on about 100 test questions per
  emotion, written to show one clear emotion each, so real passengers are probably misclassified more
  often than the confusion matrices say.
- Random test questions are independent of each other, so a "conversation" built from them on the
  HMM page doesn't follow realistic emotion changes.

## Speech input

The passenger presses a button and asks. Two sensors read the same question, and the HMM fuses
them over the ride:

```
push-to-talk audio (16 kHz, kept in memory)
   ├─► speech recogniser: faster-whisper small.en, int8, CPU, word timestamps, Silero VAD,
   │   driving-vocabulary prompt ─► transcript ─► text classifier ─► "text" observation
   │                                                                (calm / curious / anxious / confused)
   └─► speech-emotion model ─► vocal arousal (~0..1) ─► low / mid / high ─► "audio" observation
                                                    (+ pitch, loudness, speaking rate for the reason text)
HMM.update_multi({"speech_text": label, "audio": bin})  ─► belief over the four emotions
   ─► answer style with the lowest expected cost (missing an anxious passenger costs 5x)
   ─► {state, confidence, reason, style, directive, incongruent, ...}
```

Only arousal comes from the audio. The speech-emotion models also output valence, but on speech
valence partly re-reads the words, so a valence channel would count the classifier's evidence twice.
Arousal says "tense / activated" but not "anxious vs. excited" (happy speech is *more* aroused than
fearful speech); the words separate those, which is why the two channels are fused, not swapped.
The design and its evidence are in the speech design document (CS 6378 scout report, 2026-12-01).

### Running it

```
pip install -r requirements-speech.txt
python -m speech.cli question1.wav question2.wav           # one file per question, in ride order
python -m speech.cli q.wav --asr-model base.en --arousal-backend odyssey --json turns.jsonl
python -m speech.cli q.wav --no-audio                       # transcript only, no voice channel
```

Each question prints what was heard, both channels, the belief, the style, the reason and the
latency of each stage (`--json` appends the full record). Models download on first use into the
Hugging Face cache (`HF_HOME`); about 1.1 GB with the default models (more with `--arousal-backend odyssey`). `--raw` switches the voice channel to fixed raw
cutoffs instead of the rider's own baseline. Example (default mode): three questions in macOS TTS voices.
The first is calm-worded, but the arousal model scores the voice as tense:

```
[1] calm1.wav  (3.35 s)
  heard:    'Could you tell me how far we are from the next stop? No rush.'  (logprob -0.19)
  text:     calm (sensor: asr)
  voice:    high (arousal 0.63, z +0.30, weight 0.5)
            - voice sounds tense / activated (arousal 0.63, +0.30 vs a typical voice; no baseline for this
              passenger yet, so it counts at weight 0.5)
            - pitch 180 Hz (moves 26 Hz)
            - level -14 dBFS
            - 4.5 words/s
  belief:   anxious 0.30  calm 0.44  curious 0.21  confused 0.05  -> calm
  style:    anxious  (words and voice disagree)
  reason:   words sound calm (100%); voice sounds tense / activated (...) -> most likely calm (44%); answering
            in the anxious style because a 30% chance of anxiety makes it the safer choice. Your words sound
            calm but your voice sounds tense, so I'll keep this short
...
[3] anx1.wav  (4.19 s)
  heard:    'My heart is racing. Why did you brake so hard? Are we okay?'  (logprob -0.20)
  text:     anxious (sensor: asr)
  voice:    low (arousal 0.50, z -0.05, weight 1)
            - voice sounds calm / low energy (-0.05 arousal vs your first questions)
  belief:   anxious 0.32  calm 0.53  curious 0.11  confused 0.04  -> calm
  style:    anxious  (words and voice disagree)
```

Question 3 shows the baseline's weakness. The tense-sounding first question set a high baseline
(0.63, then 0.55 with the second), so an anxious question at 0.50 reads "low". The belief leans calm,
and only the expected-cost rule keeps the answer in the anxious style.

### The text channel

The transcript goes through a classifier exactly like a typed question. Spoken questions are their
own HMM channel, `speech_text`, so they use the sensor model measured on transcripts
(`saved_models/<model>/confusion_matrix_asr.json`) rather than the typed-text one; a model without that
file falls back to its typed matrix and the result says so. The text channel abstains (and the result
asks the passenger to confirm "I heard: ...") when the transcript is empty or the recogniser is unsure
(average log-probability below -1.0 or no-speech probability above 0.6), which also guards against
Whisper hallucinating a question out of noise.

`normalize_spoken(text)` in `emotion_predictor.py` lower-cases a question and drops its punctuation
(keeping apostrophes inside words), so a typed question and its transcript look the same. Kate's
models do not use it; the ASR-robust models below do, through `"text_normalization": "spoken"` in
their `predictor_config.json`.

**Recogniser prompt.** `small.en` gets a short driving-vocabulary prompt ("braking, lane changes,
merging, ...") to fix homophones like "braking" / "breaking". With word timestamps on, `base.en` and
`tiny.en` append hallucinated words to the question when given *any* prompt ("... No rush. brush."),
so by default they run without it (`Transcriber(initial_prompt="auto")`).

**Do the classifiers survive being spoken?** `tools/asr_roundtrip.py` speaks the 400 test questions
with macOS TTS in six English accents, transcribes them clean and with brown noise at 10 dB and 0 dB
SNR, and scores the classifiers on the transcripts (accuracy; in brackets, how often the label matches
the label of the typed question):

| Input | Word error rate | bag_of_words | transformer_encoder |
|---|---|---|---|
| typed | - | 73.75% | 85.50% |
| small.en, clean | 0.79% | 73.50% (98.8%) | 82.50% (97.0%) |
| small.en, 10 dB | 0.91% | 73.75% (98.2%) | 81.25% (95.5%) |
| small.en, 0 dB | 1.15% | 73.50% (98.0%) | 81.50% (95.8%) |
| base.en, clean | 1.72% | 72.25% (96.0%) | 80.50% (93.8%) |
| base.en, 10 dB | 1.92% | 71.50% (95.5%) | 79.50% (92.5%) |
| base.en, 0 dB | 2.56% | 71.50% (94.8%) | 80.00% (91.8%) |

The recogniser is not the problem (about 1 word in 100 wrong with `small.en`); the transformer encoder
loses 3-6 points, and most of its changed labels have exactly the same words as the typed question
(43 of its 47 changed labels on `small.en`). It learned the dataset's punctuation: on the *typed*
questions with only the punctuation changed the way Whisper writes it, it drops to 77.25% (78.50% with
punctuation stripped). The bag of words ignores punctuation and barely moves. These numbers are the
`confusion_matrix_asr.json` files in Kate's model folders (`small.en`, conditions pooled), which the
estimator uses as the text sensor model for spoken questions. GPT-2 has one too, measured the same way on the same
transcripts (`asr_transcripts/`) with its pinned weights: 90.33% on `small.en` transcripts, conditions
pooled, against 90.75% typed. The system's retrained GPT-2 (`gpt2_plain`) has one measured the same
way on the same transcripts: 91.00%, against 91.25% typed (it is trained on normalised text, so
punctuation cannot move its labels). TTS speech is clear and steady, so treat
the word error rates as a floor.

**ASR-robust retraining.** `tools/train_asr_robust.py` trains the same two architectures with the
same hyperparameters, but on normalised text (`normalize_spoken`, applied at prediction time too) and
with each training question also seen as a `base.en` transcript of its TTS audio and with contractions
toggled ("i'm" / "i am"). The results go to new folders, `saved_models/bag_of_words_asr/` and
`saved_models/transformer_encoder_asr/`; Kate's models are unchanged. Same 400 test questions:

| Model | typed | small.en transcripts | base.en transcripts | same-words label changes (small.en / base.en) |
|---|---|---|---|---|
| transformer_encoder (Kate's) | 85.50% | 81.75% | 80.00% | 43 / 56 |
| transformer_encoder_asr | 82.00% | 82.33% | 82.75% | 0 / 0 |
| bag_of_words (Kate's) | 73.75% | 73.58% | 71.75% | 0 / 0 |
| bag_of_words_asr | 74.00% | 73.75% | 73.08% | 0 / 0 |

Across training seeds (transformer, 3 seeds each), the original recipe scores 83.5-86.5% typed but
78.4-81.8% on `small.en` and 76.0-80.3% on `base.en` transcripts; the retrained recipe scores 81.5-82.0%
typed, 81.5-82.4% on `small.en` and 81.7-82.8% on `base.en`, with no same-words label changes. So for
spoken questions it is about 2 points better on `small.en` and 4 on `base.en` on average, and far
steadier; most of that comes from normalisation alone (typed questions only, normalised: 81.2% /
81.0%). It costs about 3 points on typed questions, which looks like the punctuation cue it no longer
uses, a cue speech does not carry. The speech path, like the rest of the system, now uses the
retrained GPT-2 by default (`saved_models/gpt2_plain`, with its own transcript sensor model
`confusion_matrix_asr.json`); `--text-model saved_models/transformer_encoder_asr` picks this model
instead. It can still be wrong with full confidence on phrasings unlike the
dataset's: "How does the planner decide when to change lanes on the on-ramp? I'd love to know." comes
out confused (other seeds and Kate's model say curious).

### The voice channel

`speech/prosody.py`, configured by `saved_models/prosody_arousal/predictor_config.json`.

**Default: each rider is compared with their own first questions** (`"baseline": true`). A rider in a
robotaxi has no voice sample on file, and raw arousal levels shift with the microphone, the room and
the speaker: with the same model, neutral speech scores 0.43 on RAVDESS, 0.31 on CREMA-D and 0.27 on
JL-Corpus. So the bin uses z = arousal minus that rider's own level, the mean of their first two
usable questions in this ride (questions the channel abstains on don't count). Nothing is recorded
beforehand and nothing is kept between rides; the dashboard's **Reset experiment** starts a new rider.

- **First question.** There is no baseline yet, so z is taken against a population mean (the mean
  arousal of neutral speech over the three corpora: 0.335 for audeering, 0.289 for odyssey) and the
  voice counts at weight 0.5.
- **Second question:** z against the first; **third and later:** against the mean of the first two,
  at full weight.
- **Cutoffs on z** (measured, see below): audeering low below -0.014, high from +0.152; odyssey low
  below -0.014, high from +0.111. Sensor model: `confusion_matrix_baseline.json` (audeering) or
  `confusion_matrix_baseline_odyssey.json`.
- **Weakness.** The baseline is only as calm as the rider's first questions. A rider who is already
  anxious at the first question sets a high baseline, and their later tense questions read as "mid" or
  even "low" (a rider who starts at 0.70 and stays at 0.68 reads "low" from the third question; the CLI example
  above shows it). What still catches them: the first question itself, binned against the population
  mean (a clearly tense voice reads "high", at half weight); the words, through the text channel; the
  expected-cost style, which answers in the anxious style at a modest chance of anxiety; and the
  rider's override.
  `ProsodyEstimator.calibrate` (CLI `--calibrate`) can set the baseline from neutral sentences instead,
  but a real ride has none.

**Raw mode** (`--raw` on the CLI and the dashboard, `"baseline": false`, `baseline=False`): fixed
cutoffs on the raw score (audeering low below 0.350, high from 0.493; odyssey 0.282 / 0.401), full
weight from the first question, no per-rider state, sensor model `confusion_matrix.json` /
`confusion_matrix_odyssey.json`. It is kept for comparison. Its cutoffs are corpus-specific: they
were fitted on the three acted corpora below and shift with the microphone and the room, as the
leave-one-corpus-out table below shows. That is why baseline mode is the default.

In both modes the channel abstains (no observation) when the clip has under 0.8 s of speech (Silero VAD)
or a signal-to-noise ratio under 5 dB. **Loudness fallback:** Silero VAD finds no speech at all in some
shouted or screamed clips, so when it hears nothing in a clip with 30 ms frames at -30 dBFS or louder
(adding up to at least 0.3 s), those loud stretches are used as the speech instead. Quiet clips are
unaffected. In the live pipeline a clip found this way also needs at least one recognised word, so a
horn or a slammed door is not read as a tense voice. The recogniser's own VAD is the same Silero model
and usually drops such a clip too, so when its first pass hears no words (and the clip passes the
speech-length and noise checks) the pipeline transcribes the clip again with that VAD switched off.
Without its VAD Whisper can hallucinate short text on noise ("Thank you." over a horn), so words from
a transcript the estimator would not trust (no-speech probability above 0.6 or log-probability below
-1) don't count; if there are no trusted words, the channel abstains ("loud sound but no words
recognised"). The reason text adds pitch, loudness and speaking rate (librosa; relative to the
rider's first questions in baseline mode), phrased as observations ("voice sounds tense"), never as a
diagnosis.

**Models and licences.** Weights are downloaded at runtime into the Hugging Face cache, pinned to a
revision, and never committed. Neither model's own code is run: their heads are declared in
`speech/arousal_models.py` and the weights loaded into them.

| `backend` | Model | Licence | Notes |
|---|---|---|---|
| `audeering` (default) | `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (Wagner et al. 2023, MSP-Podcast) | **CC BY-NC-SA 4.0**: research and teaching only, no commercial use | the model the design document measured |
| `odyssey` | `3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes` (Odyssey 2024 challenge baseline, WavLM-large, MSP-Podcast) | **MIT** | use it if the code or demo may be released publicly or commercially; larger, slower to load |

The speech recogniser (`Systran/faster-whisper-*`, Whisper weights) is MIT. The two arousal models
score on similar but not identical scales (RAVDESS neutral 0.43 vs 0.30, calm 0.34 vs 0.22), so each
backend has its own cutoffs and sensor models in `predictor_config.json` (`sensor_file` maps each
backend to its file); `--arousal-backend odyssey` picks up its own. The CLI warns if a matrix was made
for another backend.

### Voice settings measured on open acted corpora

The team does not record its own voices: a rider in a real robotaxi has no recording on file. The voice
channel's settings are measured instead on three openly licensed corpora of actors reading sentences in
different emotions, with the app's own audio preprocessing (Silero VAD with the loudness fallback, trim,
arousal; no speech recogniser) and both backends:

```
python -m speech.open_corpora                  # download (~1.5 GB, once), score with both backends, print the tables
python -m speech.open_corpora --write          # ... and write the cutoffs and sensor models below
python -m speech.open_corpora --report-only    # reprint from the cached scores
```

Downloads and scores go to `emotion_classifier/corpora/` (gitignored; `--cache` to put them elsewhere).
No audio is committed. Scoring takes about 10 (audeering) to 16 (odyssey) minutes on a laptop CPU.

| Corpus | Speakers, clips used | Licence | Source | Calm row | Anxious row | Report only |
|---|---|---|---|---|---|---|
| RAVDESS (Livingstone & Russo 2018) | 24 actors, 672 | CC BY-NC-SA 4.0 | Zenodo record 1188976 | calm, neutral | fearful | happy |
| CREMA-D (Cao et al. 2014) | 91 actors, 3,629 | ODbL 1.0 | GitHub `CheyneyComputerScience/CREMA-D` | neutral | fear | happy |
| JL-Corpus (James, Tian & Watson 2018) | 4 actors (New Zealand English), 1,200 | CC0 1.0 | Kaggle `tli725/jl-corpus` (public download, no sign-in; the GitHub repo has no audio) | - | anxious | excited, encouraging, happy, neutral |

Curious and confused have no good open source, so those two rows stay **assumed** (the design
document's hand-set values). Film and TV audio, emergency-call audio and StressID were left out.

**Method.**
- RAVDESS neutral counts toward the calm row alongside RAVDESS calm. In a ride, a calm rider's later
  questions sit near their own first-question baseline, which is what neutral speech measured against
  the same speaker's other neutral clips looks like; RAVDESS "calm" on its own is an unnaturally
  subdued acted style. Each clip's baseline is drawn leave-one-out (below), so a neutral clip is never
  compared with itself or another take of its sentence.
- Each speaker's baseline imitates a ride: the mean of two of their usable neutral clips, drawn with a
  fixed seed. A clip never contributes to its own baseline, and neither does another take of the same
  sentence.
- Cutoffs are the tertiles of the calm and anxious clips pooled with equal weight per state and, within
  a state, per corpus, so CREMA-D's size doesn't dominate.
- The rows are the per-corpus bin shares averaged the same way. They are stored as pseudo-counts out of
  100, like the hand-set rows; the HMM adds 1 to every count, so no cell drops below about 1%.
- AUC is P(a random clip of the first emotion scores higher than one of the second); intervals are 95%
  bootstraps over speakers.
- Clips the channel abstains on are left out, as at run time.

**All of this is acted studio speech, so every number below is an upper bound.** Actors' fear is
clearer than a nervous passenger's, and none of these microphones is a car's. The sensor models are
marked `"status": "MEASURED_ACTED"` with a per-row `row_status`; the dashboard and CLI say so instead
of "placeholder".

**Separation** (AUC, raw score | z against the speaker's baseline):

| Corpus: comparison | audeering raw | audeering z | odyssey raw | odyssey z |
|---|---|---|---|---|
| RAVDESS: fearful vs calm | 0.97 [0.93-1.00] | 0.98 [0.95-1.00] | 0.96 [0.92-0.99] | 0.97 [0.94-0.99] |
| RAVDESS: fearful vs neutral | 0.92 [0.88-0.97] | 0.94 [0.89-0.98] | 0.90 [0.84-0.95] | 0.92 [0.86-0.97] |
| CREMA-D: fear vs neutral | 0.71 [0.68-0.74] | 0.72 [0.68-0.76] | 0.64 [0.60-0.68] | 0.65 [0.61-0.70] |
| JL-Corpus: anxious vs neutral | 0.97 [0.94-1.00] | 0.99 [0.97-1.00] | 0.97 [0.96-1.00] | 0.98 [0.97-1.00] |
| **JL-Corpus: anxious vs excited** | **0.07** [0.00-0.14] | **0.09** [0.01-0.18] | **0.09** [0.00-0.17] | **0.07** [0.01-0.12] |
| JL-Corpus: anxious vs encouraging | 0.45 [0.18-0.66] | 0.46 [0.23-0.64] | 0.43 [0.13-0.70] | 0.44 [0.14-0.69] |
| JL-Corpus: anxious vs excited + encouraging | 0.26 [0.09-0.37] | 0.28 [0.12-0.40] | 0.27 [0.07-0.40] | 0.26 [0.07-0.40] |
| JL-Corpus: anxious vs happy | 0.51 [0.28-0.70] | 0.50 [0.29-0.66] | 0.48 [0.18-0.76] | 0.48 [0.20-0.75] |
| RAVDESS: fearful vs happy | 0.57 [0.49-0.65] | 0.56 [0.49-0.63] | 0.53 [0.46-0.60] | 0.52 [0.45-0.60] |
| CREMA-D: fear vs happy | 0.35 [0.32-0.38] | 0.35 [0.32-0.38] | 0.32 [0.28-0.36] | 0.31 [0.28-0.35] |

- **Anxious vs calm or neutral:** the voice separates them well in every corpus, above the design
  document's bar of 0.70 except odyssey on CREMA-D's milder acting (0.64-0.65). CREMA-D over all 12
  sentences gives 0.71 with audeering, below the 0.76 measured earlier on 2 of its sentences.
- **Anxious vs excited (the JL-Corpus check): the voice cannot tell them apart, and gets the order
  backwards.** Excited speech is more aroused than anxious speech in about 92% of pairs (AUC 0.07-0.09),
  for both backends, raw or normalised. Against happy or encouraging it is a coin flip (0.43-0.57), and
  against happy on CREMA-D it is backwards again (0.31-0.35). An excited rider's voice reads "high",
  just like an anxious one. Only the words can separate them, which is why the voice is fused with the
  text classifier rather than used alone. JL-Corpus has 4 speakers, so its intervals are wide. Its
  public audio is the raw, unannotated release (not perceptually checked). It has no "enthusiastic"
  label; "encouraging" is the closest.

**The shipped sensor rows** (P(low / mid / high | state); curious and confused unchanged and assumed):

| Mode, backend (cutoffs) | calm | anxious | was (assumed): calm / anxious |
|---|---|---|---|
| **baseline, audeering** (z: -0.014 / 0.152) | 0.57 / 0.41 / 0.02 | 0.10 / 0.25 / 0.65 | 0.50 / 0.40 / 0.10 · 0.15 / 0.35 / 0.50 |
| baseline, odyssey (z: -0.014 / 0.111) | 0.54 / 0.45 / 0.01 | 0.13 / 0.21 / 0.66 | same |
| raw, audeering (0.350 / 0.493) | 0.53 / 0.40 / 0.07 | 0.14 / 0.26 / 0.60 | same |
| raw, odyssey (0.282 / 0.401) | 0.55 / 0.41 / 0.04 | 0.12 / 0.26 / 0.62 | same |

Per corpus (baseline mode, audeering): calm reads low 67% on RAVDESS and 46% on CREMA-D; anxious reads
high 71% on RAVDESS, 39% on CREMA-D and 85% on JL-Corpus. The measured rows make a "high" reading much
stronger evidence than the placeholder did. After the HMM's add-one smoothing, a "high" reading is 22
(audeering) to 34 (odyssey) times likelier for an anxious than a calm rider (the placeholder said 5).
That is the acted-speech figure, and an excited rider reads "high" too (above).

**Do the cutoffs transfer?** Cutoffs fitted on two corpora, then used to bin the third (share of
clips; calm should read low, anxious high):

| Held-out corpus | audeering raw | audeering z | odyssey raw | odyssey z |
|---|---|---|---|---|
| RAVDESS calm: low / high | 0.26 / **0.22** | 0.75 / 0.00 | 0.74 / 0.02 | 0.77 / 0.00 |
| RAVDESS fearful: low / high | 0.02 / 0.95 | 0.06 / 0.71 | 0.07 / 0.76 | 0.08 / 0.75 |
| CREMA-D neutral: low / high | 0.84 / 0.01 | 0.43 / 0.01 | 0.22 / 0.03 | 0.32 / 0.01 |
| CREMA-D fear: low / high | **0.47** / 0.28 | 0.23 / 0.32 | 0.23 / 0.36 | 0.28 / 0.32 |
| JL-Corpus anxious: low / high | 0.01 / 0.52 | 0.00 / 0.92 | 0.00 / 0.78 | 0.00 / 0.96 |

With audeering's raw score, a corpus with a higher overall level (RAVDESS) reads 22% of its *calm* clips
as "high", and a quieter one (CREMA-D) reads 47% of its *fear* clips as "low". With z, calm almost never
reads "high" (0-1%) and fear reads "low" half as often. Odyssey's raw scale happens to sit closer across these three
corpora (neutral 0.30, 0.31, 0.27), so its raw cutoffs transfer better here. A car microphone is a new
setup, and z is what removes the offset either way: hence baseline mode is the default.

**How often the voice channel abstains**, before and after the loudness fallback (audeering; the rule
is the same for both backends). The corpus tool runs no speech recogniser, so these counts leave out
the live word check: in the app a clip found only by loudness also needs a recognised word (from a
second transcription without Whisper's VAD when the first heard nothing), so "abstained now" is a
lower bound for the app:

| Acted emotion | clips | abstained now | before the fallback |
|---|---|---|---|
| RAVDESS fearful, strong intensity | 96 | 5 (5%) | 9 (9%) |
| RAVDESS fearful, normal | 96 | 1 (1%) | 1 (1%) |
| RAVDESS happy, strong | 96 | 2 (2%) | 3 (3%) |
| RAVDESS calm (both intensities), neutral, happy normal | 384 | 0 | 0 |
| CREMA-D fear | 1,271 | 122 (10%) | 131 (10%) |
| CREMA-D happy | 1,271 | 43 (3%) | 45 (4%) |
| CREMA-D neutral | 1,087 | 25 (2%) | 25 (2%) |
| JL-Corpus anxious / excited / encouraging / happy / neutral | 240 each | 5 / 9 / 2 / 0 / 1 | the same |

The fallback recovers the screamed clips Silero misses entirely (actor 06's strong fear in RAVDESS: no
speech found even at a lower VAD threshold; now found by loudness, SNR above 30 dB). What still
abstains is mostly short or breathy fear: under 0.8 s of speech, or noisy.

**Optional: measuring on the team's own microphone.** If anyone does record (with consent, on the demo's
microphone), `python -m speech.record_kit --speaker <name> --speaker-index <n>` records acted questions with a manifest and
`python -m speech.build_arousal_sensor recordings/*/manifest.jsonl [--dry-run] [--refit-cutoffs]`
measures all four rows from them for the configured backend. `recordings/` is gitignored.

### Choosing the answer style

`speech/style.py` picks the style with the lowest expected cost under the belief instead of the most
likely emotion: answering an anxious passenger at length is worse than giving a calm one two
safety-first sentences (default cost 5 vs 1; `--anxious-miss-cost` on the CLI). The anxious style then
wins once P(anxious) is more than a fifth of the most likely other state's probability: never more than
about a 17% chance of anxiety (when one other state holds all the rest), and less when the rest is spread
out. Each style maps to the directive in
`docs/INTEGRATION.md` §2, plus a one-line voice cue when the voice sounds tense. The result also has
`incongruent: true` when the words and voice disagree (calm or curious words in a tense voice, or
anxious words said calmly), and the passenger's override (`EmotionEstimator.set_override`) wins until
cleared; overrides are logged as labels for both channels.

### Python API

```python
from speech.pipeline import SpeechPipeline
from speech.estimator import EmotionEstimator
from speech.audio import load_audio

pipeline = SpeechPipeline()                       # small.en + audeering, rider-baseline mode
estimator = EmotionEstimator("saved_models/gpt2_plain",    # the default; any model folder works
                             audio_sensor=pipeline.prosody.sensor_file)
turn = pipeline.process(load_audio("question.wav"), passenger_id="p1", t_start=12.0)
result = estimator.observe_speech(turn)           # also: observe_text("..."), set_override("anxious")
result["state"], result["confidence"], result["reason"], result["style"], result["directive"]
turn.t_onset, turn.words                          # drive-clock time of the first word, word timings
```

`HMM.update_multi(observations, weights=None)` is the fusion step: one question observed by any subset
of channels (`None` = that channel abstained; a weight below 1 trusts a channel less). `HMM(model_dir,
channels={...})` loads one sensor model per channel. `HMM.update(label)` is now
`update_multi({"text": label})` and gives exactly the numbers it gave before (tested for every saved
matrix).

### Tests

```
python -m pytest tests
```

Covers the HMM (exact reproduction of the original single-channel numbers, fusion, weights, abstaining
channels), the `emotion_predictor.py` additions, the voice channel in both modes with a fake arousal
model (baseline mode as the default, the first-question weakness, the loudness fallback), the estimator,
the style policy, the open-corpora measurement on synthetic scores, the recording kit and sensor
builder, the GPT-2 weight check (`weights.sha256`) and the recogniser's fall-back to the CPU, the ASR
round-trip and retraining tools, the CLI and dashboard mode flags, and the dashboard routes. They need no speech models, no
downloads and no microphone.

### Limitations of the speech path

- The voice channel's cutoffs and its calm and anxious rows were measured on acted studio speech (RAVDESS,
  CREMA-D, JL-Corpus): an upper bound, since acted fear is clearer than a nervous passenger and studio
  microphones are not a car cabin. Its curious and confused rows are still assumed (no open corpus has
  them).
- The rider baseline is only as calm as the rider's first questions: someone already anxious when the
  ride starts sets a high baseline, and their later tense questions read as "mid" or "low". The words,
  the half-weight first question and the rider's override are the safeguards.
- Everything was checked on synthetic (macOS TTS) speech, which is clearer than a passenger in a car:
  the recognition numbers are a floor, and TTS says nothing about the voice channel.
- The speech-emotion models are known to be uneven across speakers, and no real (not acted) anxious
  passenger has been measured; the per-passenger override stays available.
- `small.en` takes about 1.7-2.1 s per question on a laptop CPU (Apple silicon, 4 threads), and about
  0.5 s on the Apple GPU (`SpeechPipeline(asr_device="mps")`, which falls back to the CPU on its own if
  that device fails; the emotion server in `integration/` uses it); `base.en` about 0.5 s on the CPU; the voice model runs in parallel (0.4-0.5 s), and the classifier, HMM and style take
  under 20 ms. On a heavily loaded machine `small.en` took 3.5-4 s and `base.en` 0.8-1.3 s. A clip
  found only by the loudness fallback with no words on the first pass is transcribed a second time
  without Whisper's VAD, which adds about one more recogniser pass (`asr_without_vad` in the timings).

## Sources

- Bag of words: https://www.datacamp.com/tutorial/python-bag-of-words-model
- Transformer encoder: https://towardsdatascience.com/text-classification-with-transformer-encoders-1dcaa50dabae/
- GPT-2 fine-tuning: https://www.datacamp.com/tutorial/fine-tuning-large-language-models
- Parts of the code were written with Claude Code.
