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

## Folder layout

```
emotion_classifier/
  av_passenger_questions_2000.csv   dataset: 2,000 labelled passenger questions
  constants.py                      emotion <-> class-ID mapping shared by every model
  bag_of_words.ipynb                train + evaluate + save the TF-IDF model
  transformer_encoder.ipynb         train + evaluate + save the from-scratch transformer
  fine_tune_gpt.ipynb               fine-tune + evaluate + save GPT-2
  emotion_predictor.py              load any saved model and predict on new questions
  saved_models/
    bag_of_words/                   model.pt, tfidf_vectorizer.joblib, predictor_config.json
    transformer_encoder/            model.pt, vocab.json, predictor_config.json
    gpt2/                           Hugging Face config + tokenizer, predictor_config.json
                                    (weights are gitignored; see Notes)
  dashboard/
    dashboard.py                    local web server comparing the three models
    dashboard.html                  the page it serves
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
4. in its **Save model** section, writes the model to `saved_models/<name>/`, reloads it through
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

## Comparison dashboard

A local web page that runs a question through all three models at once and shows each model's
prediction, probabilities, and inference time. It can also draw a random question from the test
set (never from training data) together with its true label.

```
python dashboard/dashboard.py              # opens http://127.0.0.1:8000
python dashboard/dashboard.py --port 8080 --no-browser
```

It loads whichever models exist under `saved_models/` (run each notebook's Save model section
first). A model that can't be loaded, such as GPT-2 on a fresh clone without its weights, is
skipped with a message in the terminal and a note on the page; the dashboard only refuses to start
if no model loads at all. `load_predictor` raises `ModelNotAvailableError` with the fix in its
message in the same situations. The dashboard uses only Python's built-in HTTP server, listens only on `127.0.0.1`, and can be started from
either this folder or `dashboard/`. Stop it with Ctrl+C.

## Notes and limitations

- **GPT-2 weights are not in git.** `saved_models/gpt2/model.safetensors` is about 480 MB, over
  GitHub's 100 MB file limit, so it is listed in the repo's `.gitignore`. The other files in
  `saved_models/gpt2/` are committed. After cloning, run `fine_tune_gpt.ipynb` once to regenerate
  the weights (about 7 minutes on CPU) before loading the GPT-2 model or starting the dashboard.
- The classifier sees only the text of a question. Tone of voice, earlier turns in the
  conversation, and what the car is doing are not inputs.
- All results come from one dataset and one split; questions phrased very differently from the
  dataset may be classified less accurately than the test numbers suggest.

## Sources

- Bag of words: https://www.datacamp.com/tutorial/python-bag-of-words-model
- Transformer encoder: https://towardsdatascience.com/text-classification-with-transformer-encoders-1dcaa50dabae/
- GPT-2 fine-tuning: https://www.datacamp.com/tutorial/fine-tuning-large-language-models
- Parts of the code were written with Claude Code.
