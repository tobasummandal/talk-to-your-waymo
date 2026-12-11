# syntax=docker/dockerfile:1
# The whole system (live mock D: emotion, memory, X-CPS, answers) as one server, for Railway.
# How to deploy: docs/RAILWAY.md. Local use stays `python start.py`; nothing here changes it.

# ---- stage 1: the source and the data (a GitHub token used here never reaches the final image)
FROM python:3.12-slim AS source
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .

# X-CPS is a private submodule. `railway up` from a checkout uploads it with the rest; a build from
# GitHub gets an empty folder, and then it is cloned here at the commit the submodule pins
# (keep XCPS_COMMIT equal to `git submodule status`; integration/test_deploy.py checks it).
ARG XCPS_REPO=github.com/guochenghe-wilson/xcps-shared
ARG XCPS_COMMIT=6d4e683b93ebade4c7dfacb6bbaffd6ea043ceb3
ARG GITHUB_TOKEN=""
RUN if [ ! -f external/xcps-shared/pyproject.toml ]; then \
      if [ -z "$GITHUB_TOKEN" ]; then \
        echo "external/xcps-shared is empty: set the variable GITHUB_TOKEN (read access to $XCPS_REPO)," \
             "or deploy with 'railway up' from a checkout that has the submodule"; exit 1; fi; \
      rm -rf external/xcps-shared \
      && git clone -q "https://x-access-token:${GITHUB_TOKEN}@${XCPS_REPO}" external/xcps-shared \
      && git -C external/xcps-shared checkout -q "$XCPS_COMMIT" \
      && rm -rf external/xcps-shared/.git; \
    fi

# The data bundle (drives, X-CPS outputs, map): already unpacked in the upload (.railwayignore lets
# those git-ignored files through), or ttyw-data.zip in the upload, or downloaded from DATA_URL (the
# zip's direct link). install.py's own checks (sizes, SHA-256) apply; the zip is deleted once unpacked.
# The GPT-2 weights (~1 GB) are not in the image: Railway refuses uploads that large, so they live on
# the service's volume and integration/railway_start.py links them in at start (docs/RAILWAY.md).
ENV TTYW_WEIGHTS_ON_VOLUME=1
ARG DATA_URL=""
RUN python -c "import sys, install; install.place_data(sys.argv[1] or None)" "$DATA_URL" \
    && rm -f ttyw-data.zip ttyw-data*.part

# ---- stage 2: the server
FROM python:3.12-slim
# OpenCV (through X-CPS's detector) needs libGL and glib; PyTorch's CPU build needs libgomp
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf TTYW_WEIGHTS_ON_VOLUME=1
WORKDIR /app
COPY --from=source /app /app

# torch and torchvision together from the CPU index: a torchvision from PyPI (ultralytics, through
# X-CPS, asks for one) is built for a different torch, fails to import, and takes transformers' GPT-2
# with it ("Could not import module 'GPT2ForSequenceClassification'"). The last line fails the build,
# not the server, if that ever happens again.
RUN pip install --upgrade pip \
    && pip install "torch>=2.2" torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt \
    && python -c "import torchvision; from transformers import GPT2ForSequenceClassification; print('torch stack ok')"
# speech recogniser and voice-arousal model now, not on the first question (no 3 GB local LLM:
# answers come from OpenAI, key in the variable OPENAI_API_KEY)
RUN python install.py --skip-packages --force --prefetch --no-local-model

# Railway sets PORT. TTYW_PASSWORD is required (the server refuses to start without it).
# Threads: the container may report the host's cores, so a fixed number (TTYW_THREADS).
# railway_start links the GPT-2 weights from the volume (waiting, with /healthz up, until they are
# copied there) and then runs integration.live_server with these arguments.
CMD ["sh", "-c", "exec python -m integration.railway_start --host 0.0.0.0 --port ${PORT:-8765} --no-browser --model ${TTYW_MODEL:-gpt-4o} --threads ${TTYW_THREADS:-4}"]
