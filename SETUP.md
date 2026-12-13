# Set up talk-to-your-waymo on a new computer

This works on Windows, macOS and Linux. You need:
- **Python 3.11, 3.12 or 3.13.** 3.12 is recommended; on an Intel Mac use 3.11 or 3.12.
- **git**, with access to the two GitHub repositories below.
- **One file from Box,** the data.

The setup script downloads everything else.

## What to download

| What | Size | From | Where it goes |
|---|---|---|---|
| The code | ~200 MB | `git clone --recursive https://github.com/tobasummandal/talk-to-your-waymo` | anywhere; you get a folder `talk-to-your-waymo` |
| `ttyw-data.zip` | ~1.0 GB | the team's Box folder: https://vanderbilt.box.com/s/f4xx3hg5xt6ab4rghu6wb8w5ki2k3qhj (Vanderbilt sign-in may be needed) | inside that `talk-to-your-waymo` folder, **still zipped**. Leaving it in Downloads also works. |

About the code:
- `--recursive` also fetches X-CPS (`external/xcps-shared`, from
  https://github.com/guochenghe-wilson/xcps-shared).
- If you cloned without it, run `git submodule update --init` in the folder.

`ttyw-data.zip` holds what git does not:
- the four nuPlan drives, already built, with X-CPS's planner and predictor outputs and their
  traffic lights;
- the Las Vegas road map;
- the weights of the two GPT-2 emotion classifiers, about 500 MB each: the one the system uses
  (retrained without helper cues) and Kate's original, kept for comparison on the emotion dashboard.

You do **not** need the nuPlan logs or maps. The nuPlan data is non-commercial: keep the Box folder
shared with the team only.

The setup script downloads the rest by itself (internet needed, nothing from Box):
- **The Python packages, ~2–3 GB:** PyTorch, transformers, faster-whisper and X-CPS's dependencies,
  installed into the environment you make in step 2.
- **Models fetched from Hugging Face** the first time the page starts:
  - speech recognition, ~0.5 GB;
  - voice arousal, ~0.6 GB;
  - the free local answer model, ~3 GB (Qwen2.5-1.5B-Instruct), only when there is no OpenAI key.
- `--prefetch` in step 3 fetches these models during setup instead. Then a demo needs no internet.

## Steps

### 1. Get the code and the data

```
git clone --recursive https://github.com/tobasummandal/talk-to-your-waymo
cd talk-to-your-waymo
```

Then open the [Box folder](https://vanderbilt.box.com/s/f4xx3hg5xt6ab4rghu6wb8w5ki2k3qhj) and
download `ttyw-data.zip` into this folder. Don't unzip it.

### 2. Make an environment for the project

Use either conda or Python's own venv. Run the commands in the `talk-to-your-waymo` folder.

**conda** (Anaconda or Miniconda):

```
conda create -n ttyw python=3.12 -y
conda activate ttyw
```

**venv:**

| | Make it | Activate it |
|---|---|---|
| Windows (cmd) | `py -3.12 -m venv .venv` | `.venv\Scripts\activate` |
| Windows (PowerShell) | `py -3.12 -m venv .venv` | `.venv\Scripts\Activate.ps1` |
| macOS / Linux | `python3.12 -m venv .venv` | `source .venv/bin/activate` |

Notes:
- Make a `.venv` inside the folder: git ignores it, and `start.py` finds it.
- On Debian/Ubuntu, `python3-venv` must be installed first.
- PowerShell may refuse to run the activation script. Then run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### 3. Install

With the environment active:

```
python install.py
```

It takes 5–15 minutes the first time, mostly downloading packages. It does the following:
- installs `requirements.txt` into the active environment (PyTorch's CPU build on Linux);
- checks and unpacks `ttyw-data.zip`;
- records the environment in `.ttyw-python`, so the start scripts work without activating it.

It refuses to install into conda's `base` or a Python that is not in an environment; `--force`
overrides that. Options:

| Option | What it does |
|---|---|
| `--prefetch` | also downloads the speech and answer models now |
| `--openai-key sk-...` | answers by gpt-4o instead of the free local model; the key is saved in `conversation_memory/.env`, which git ignores (never put it on Box) |
| `--skip-packages` | only puts the data in place |
| `--gpu` | Linux with an NVIDIA GPU only |

Running it again is safe: what is already in place is kept. When it says **Ready**,
`ttyw-data.zip` can be deleted.

### 4. Start

| | How |
|---|---|
| any | `python start.py` (environment active or not) |
| Windows | double-click `start.bat` |
| macOS | double-click `start.command` |
| Linux | `./start.command` |

The browser opens http://127.0.0.1:8765/. Pick a drive in the header and press **Start drive**.
Stop the system with Ctrl+C in the terminal, or by closing its window.

**macOS:** the first double-click on `start.command` may say it is from an unidentified developer.
Right-click it → Open → Open once; after that, double-clicking works.

## If something goes wrong

| Message | What to do |
|---|---|
| `Python 3.x is too old` | make the environment with Python 3.12 (step 2) |
| `This Python is not in an environment made for the project` | activate the environment from step 2, then run `python install.py` again |
| `external/xcps-shared is empty` | `git submodule update --init` |
| `Download ttyw-data.zip from Box …` | the data zip was not found: put it in the `talk-to-your-waymo` folder (still zipped) and run `python install.py --skip-packages` |
| `… is damaged (SHA-256 differs)` | the download was cut short: download `ttyw-data.zip` again |
| `No Python with the whole system installed was found` (start) | run step 3 in the environment, or activate it and run `python start.py` |
| The page says the backend is loading | wait: the first start loads the models (and downloads them if `--prefetch` was not used) |
| No microphone | allow the microphone for 127.0.0.1 in the browser; typed questions always work |

## For the maintainer: making the Box file

The data zip is made from a working copy that has the drives built. `python start.py` builds them
from the nuPlan logs and HD map.

```
python -m integration.make_bundles      # writes bundles/ttyw-data.zip (git ignores bundles/)
```

1. Upload it to the [Box folder](https://vanderbilt.box.com/s/f4xx3hg5xt6ab4rghu6wb8w5ki2k3qhj),
   replacing the old `ttyw-data.zip`. Box keeps the folder link, so nothing else changes.
2. Optionally, `install.py` can download the zip by itself when it is not on the computer. Set
   `DATA_URL` in `install.py` to the **file's** direct link (the zip's own Share → link settings →
   Direct link, ending in `.zip`). This needs a link open to "people with the link"; a folder link
   cannot be downloaded by a script. Until then, `install.py` points people to the folder.

Make it again only when a drive, its traffic lights, the map or a classifier's weights change. Code
changes go through git.
