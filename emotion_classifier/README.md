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
| Fine-tuned GPT-2 (124M) | [fine_tune_gpt.ipynb](fine_tune_gpt.ipynb) | 90.8% | ~480 MB |

Accuracy is on the same held-out 400 questions for all three models (see [Data](#data)).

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
    gpt2/                           Hugging Face config + tokenizer, predictor_config.json
                                    (weights are gitignored; see Notes)
    */confusion_matrix.json         every model: test-set confusion matrix (HMM sensor model)
  dashboard/
    dashboard.py                    local web server for both dashboard pages
    dashboard.html                  page 1: compare the three models on one question
    hmm.html                        page 2: the HMM's estimate over a long conversation (typed or spoken)

  speech input (see "Speech input"):
  requirements.txt                  packages for everything above
  requirements-speech.txt           + packages for the speech path
  speech/                           speech front end: Transcriber, ProsodyEstimator, SpeechTurn,
                                    EmotionEstimator, style policy, CLI, recording kit, sensor builder
  tools/asr_roundtrip.py            TTS -> speech recogniser -> classifier evaluation
  tools/train_asr_robust.py         retrains bag of words and transformer for transcripts
  asr_transcripts/                  the round trip's transcripts (text only), used for retraining
  saved_models/
    bag_of_words_asr/               ASR-robust retrained models (new folders; the originals are untouched)
    transformer_encoder_asr/
    */confusion_matrix_asr.json     text sensor model measured on speech-recogniser transcripts
    prosody_arousal/                voice channel: config + sensor model (ASSUMED placeholder until the
                                    team's recordings are measured)
  tests/                            pytest suite (python -m pytest tests)
  recordings/                       the team's voice recordings (gitignored, never committed)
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

## Setup

Python 3 with:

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
label for that question as a noisy observation of it. After every question it updates a probability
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
    hmm.update(predictor.predict(question))

hmm.most_likely_emotion()        # -> "confused"
hmm.get_current_distribution()   # -> {"anxious": 0.06, "calm": 0.16, "curious": 0.01, "confused": 0.77}
hmm.history                      # the distribution after each question, oldest first
hmm.observations                 # the classifier labels it has seen
hmm.reset()                      # start a new conversation
```

- `HMM(model_dir, smoothing=1.0)` raises `ValueError` if `hmm_parameters.py` is incomplete, and
  `ModelNotAvailableError` if the model folder has no `confusion_matrix.json`.
- The first `update` combines the label with `INITIAL` directly. Every later one first applies the
  transitions, then the label.
- The observation is the classifier's single most likely label (`predict`), not its probabilities
  (`predict_proba`). The confusion matrix measures how often that label is right, and the classifiers
  are often overconfident, so adding their probabilities would count the same evidence twice.

## Dashboard

A local web server with two pages, linked at the top of each:

- **Compare models** (`/`): runs a question through all three models at once and shows each model's
  prediction, probabilities, inference time, and which words mattered (SHAP). It can also draw a
  random question from the test set (never from training data) together with its true label.
- **Emotion over time** (`/hmm`): a long conversation tracked by the HMM (see below); questions can
  be typed or spoken.

```
python dashboard/dashboard.py              # opens http://127.0.0.1:8000
python dashboard/dashboard.py --port 8080 --no-browser
python dashboard/dashboard.py --no-speech             # typed questions only; skip the speech models
python dashboard/dashboard.py --asr-model base.en --arousal-backend odyssey --baseline
```

It loads whichever models exist under `saved_models/` (run each notebook's Save model section
first). A model that can't be loaded, such as GPT-2 on a fresh clone without its weights, is
skipped with a message in the terminal and a note on the page; the dashboard only refuses to start
if no model loads at all. `load_predictor` raises `ModelNotAvailableError` with the fix in its
message in the same situations. The dashboard uses only Python's built-in HTTP server, listens only on `127.0.0.1`, and can be started from
either this folder or `dashboard/`. Stop it with Ctrl+C.

### Emotion over time (HMM page)

`http://127.0.0.1:8000/hmm` runs a long conversation through the HMM in [hmm.py](hmm.py). Pick a
classifier (GPT-2 by default, if it loaded), then ask questions
(typed or drawn at random from the test set) one after another. After each question the page shows:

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
dashboard starts (the first run downloads about 2 GB into the Hugging Face cache); until then, or
without `requirements-speech.txt`, the page says why speech is unavailable and typed questions work as
before. Audio goes only to the local server, is processed in memory and is not saved.

**Reset experiment** clears the conversation; changing the classifier also resets it. The page keeps
the conversation and the server replays it through the HMM on every question, so nothing is stored
on the server. A classifier needs its `confusion_matrix.json` to appear here, and every value in
`hmm_parameters.py` must be filled in; restart the dashboard after editing that file.

## Notes and limitations

- **GPT-2 weights are not in git.** `saved_models/gpt2/model.safetensors` is about 480 MB, over
  GitHub's 100 MB file limit, so it is listed in the repo's `.gitignore`. The other files in
  `saved_models/gpt2/` are committed. After cloning, run `fine_tune_gpt.ipynb` once to regenerate
  the weights (about 7 minutes on CPU) before loading the GPT-2 model or starting the dashboard.
- The classifier sees only the text of a question. Tone of voice enters only on the speech path,
  as a separate HMM channel (vocal arousal; see [Speech input](#speech-input)); what the car is doing
  is not an input. Earlier questions reach the estimate only through the HMM, and only as their labels.
- All results come from one dataset and one split; questions phrased very differently from the
  dataset may be classified less accurately than the test numbers suggest.
- The HMM's transition and starting probabilities are guesses, not measurements: the dataset has no
  real conversations to learn them from. The sensor model rests on about 100 test questions per
  emotion, written to show one clear emotion each, so real passengers are probably misclassified more
  often than the confusion matrices say.
- Random test questions are independent of each other, so a "conversation" built from them on the
  HMM page doesn't follow realistic emotion changes.

## Speech input

<!-- SPEECH_SECTION -->

## Sources

- Bag of words: https://www.datacamp.com/tutorial/python-bag-of-words-model
- Transformer encoder: https://towardsdatascience.com/text-classification-with-transformer-encoders-1dcaa50dabae/
- GPT-2 fine-tuning: https://www.datacamp.com/tutorial/fine-tuning-large-language-models
- Parts of the code were written with Claude Code.
