# Running the live system on Railway

The whole system (live mock D: emotion, conversation memory, X-CPS, answers) as one server on
Railway, so the study laptop only needs a browser. Local use is unchanged: `python start.py`.

What Railway runs: `Dockerfile` (built with `railway.json`'s settings), which starts
`integration/live_server.py` on `0.0.0.0:$PORT` behind a password (`integration/web_auth.py`).
Answers come from OpenAI (gpt-4o); the free local model is not installed.

## What you need

- A Railway account and the CLI: `brew install railway`, then `railway login`.
- The data bundle `ttyw-data.zip` (team Box folder), unpacked in your checkout:
  `python install.py --skip-packages`. `railway up` uploads its small files (drives, X-CPS outputs,
  map; `.railwayignore` lets them through). The two GPT-2 weight files (~500 MB each) are too large
  for Railway's upload (it refuses about 1 GB), so the system's one is copied onto the volume after
  the first deploy (step 6). No public link to the data is needed.
- An SSH key registered with Railway, for that copy: `ssh-keygen -t ed25519` (if you have none), then
  `railway ssh keys add`.
- An OpenAI key, and a password for the page.
- Memory: plan on about 4 GB for the service (GPT-2, the speech models, the planner); check the
  first deploy's metrics and adjust. CPU: 4 or more vCPUs make fresh attribution faster.

## Steps

1. **Make the project and the service** (in the `talk-to-your-waymo` folder):
   ```
   railway init            # new project, e.g. "ttyw"
   ```
2. **Set the variables** (Railway dashboard > the service > Variables, or `railway variables --set`):

   | Variable | Value | Needed |
   |---|---|---|
   | `OPENAI_API_KEY` | your key | yes |
   | `TTYW_PASSWORD` | the page's password (share it only with participants' sessions) | yes; the server refuses to start without it |
   | `DATA_URL` | a direct link to the zip | no: only if you would rather not upload the unpacked data |
   | `TTYW_THREADS` | PyTorch threads, default 4 | no |
   | `GITHUB_TOKEN` | a token that can read `guochenghe-wilson/xcps-shared` | only when building from GitHub (step 4b) |

   Variables are passed to the Docker build too, which is how `DATA_URL` and `GITHUB_TOKEN` reach
   it. The token is used only in the first build stage; the final image has no copy of it.
3. **Add a volume** at **`/app/conversation_memory/cache`** (dashboard > the service > Settings >
   Volumes, or `railway volume add --mount-path /app/conversation_memory/cache`). It holds the GPT-2
   weights (`weights/`) and the attribution cache, so both survive redeploys.
4. **Deploy**, one of:
   - a. **From your checkout** (recommended: the X-CPS submodule is uploaded with the code, no
     GitHub token needed): `railway up`
   - b. **From GitHub** (redeploys on every push): connect the repo in the dashboard and set
     `GITHUB_TOKEN`, since Railway does not fetch the private submodule. X-CPS's repo belongs to
     another account, so a *classic* token with the `repo` scope is needed, and it can read all
     your private repos: prefer 4a.

   The first build takes 10–20 minutes (PyTorch, the packages, the data, the speech models).
5. **Give it a domain**: dashboard > the service > Settings > Networking > Generate Domain.
   HTTPS comes with the domain, which the microphone needs.
6. **Copy the GPT-2 weights onto the volume** (once; they stay there across redeploys). Until they
   are there the service runs a placeholder (`integration/railway_start.py`): `/healthz` says ok,
   the page says what is missing, and the deploy log shows
   `[railway_start] Starting up: the emotion classifier's weights are not on the volume yet`.
   From your checkout:
   ```
   railway ssh config --alias ttyw        # an ~/.ssh/config entry for the service (once)
   scp emotion_classifier/saved_models/gpt2_plain/model.safetensors \
       ttyw:/app/conversation_memory/cache/weights/gpt2_plain/model.safetensors
   ```
   (or `railway volume files upload <that file> /weights/gpt2_plain/model.safetensors`). The
   placeholder checks the copy against `saved_models/gpt2_plain/weights.sha256` and starts the real
   server by itself (log: `weights in place; starting the live server`); a copy cut short is
   refused, so copy it again. Kate's `gpt2` may go to `weights/gpt2/` the same way; the live server
   does not load it, so it is optional.
7. **Open it**: the domain's URL, any user name and the password. The header says when the models
   are ready (about a minute after each start).
8. **Precompute the drives** (optional but recommended: answers in ~3–6 s instead of ~25 s at
   moments not seen before). In a shell on the running service:
   ```
   railway ssh
   for d in nu_01 nu_02 nu_03 nu_04; do python -m integration.precompute --scene $d --step 5 --workers 1 --threads 4; done
   ```
   The scores go to the volume. It runs beside the server (about 1–2 GB more memory while it
   runs) and can be stopped and resumed: moments already scored are skipped.

## Good to know

- **One replica only** (`railway.json`): conversation memory lives in the server's memory.
  A redeploy or restart forgets ongoing conversations (download the transcript first).
- **Cost**: OpenAI about $0.003–0.02 per answer; Railway bills the service's memory and CPU while
  it runs. Stop the service between study sessions if it should not run all day.
- **Health check**: `/healthz` answers "ok" without the password; everything else needs it.
- **The data stays private**: nuPlan's terms are non-commercial; keep the URL and the password to
  the team and the participants.
- **When X-CPS's submodule moves**, update `XCPS_COMMIT` in the Dockerfile
  (`integration/test_deploy.py` fails until it matches).
- **Not tried yet on Railway** (written 5 Dec 2026, weights on the volume 10 Dec): the first deploy
  may need a fix or two (a missing system library, the memory size). The build log says what failed.
  If the build stops with "Download ttyw-data.zip from the team's Box folder", the unpacked data was
  not in the upload: run `python install.py --skip-packages` and deploy again.
